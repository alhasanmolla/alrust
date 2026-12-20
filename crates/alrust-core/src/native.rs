// SPDX-License-Identifier: MIT OR Apache-2.0
//! AVX2+FMA `f32` engine for the packed `tanh` RNN.
//!
//! A general GEMM re-packs the weight matrix and forks threads on every timestep. Here the
//! weights are packed once per call and each thread runs its share of the batch through the whole
//! sequence, so a sequence costs one fork/join and the weights stay in that core's L2 cache.
//! (Same idea as GEMM "pack and compute" APIs and weight-centric RNN inference.)
//!
//! Everything here is `f32` on x86_64 with AVX2 and FMA; callers check [`available`] first and
//! otherwise use the portable kernels in [`crate::rnn`].

use crate::activations::bias_tanh_f32;
use std::arch::x86_64::*;

/// Panel width: two 8-lane vectors.
const NR: usize = 16;
/// Rows per micro-kernel call: 12 accumulators + 2 panel vectors + 1 broadcast = 15 registers.
const MR: usize = 6;
/// Depth of one cache block: a `KC x NR` panel is 16 KiB and stays in L1.
const KC: usize = 256;
/// Rows of `A` handled per pass over the panels; `MC x KC` is 72 KiB and stays in L2.
const MC: usize = 12 * MR;
/// Up to this many tokens, packing the weights costs more than it saves; use plain dot products.
/// Packing costs about as much per weight as multiplying nine rows by dot products saves.
pub(crate) const DIRECT_MAX_TOKENS: usize = 8;
/// Multiply-adds that justify one more thread: about 50 microseconds of work on a Ryzen 5800X.
///
/// Each of the two parallel phases (input projection, recurrence) is counted on its own. Doubling
/// this value made `B=16 T=32 H=128` slower on that CPU (0.30 ms instead of 0.19 ms on 4 threads),
/// because each phase then got only two threads.
const WORK_PER_THREAD: usize = 1 << 21;

/// True if the CPU supports this engine.
#[inline]
pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// True if an RNN call of this size may use more than one thread.
pub fn may_parallelize(total_tokens: usize, input_size: usize, hidden_size: usize) -> bool {
    work_of(total_tokens, input_size, hidden_size) >= 2 * WORK_PER_THREAD
}

fn work_of(total_tokens: usize, input_size: usize, hidden_size: usize) -> usize {
    total_tokens
        .saturating_mul(hidden_size)
        .saturating_mul(input_size.saturating_add(hidden_size))
}

pub(crate) fn threads_for(work: usize) -> usize {
    #[cfg(feature = "rayon")]
    {
        if work < 2 * WORK_PER_THREAD {
            return 1;
        }
        (work / WORK_PER_THREAD).min(rayon::current_num_threads())
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = work;
        1
    }
}

/// Run `f` on every item, in parallel if there is more than one.
pub(crate) fn for_each_task<I: Send>(items: Vec<I>, f: impl Fn(I) + Sync + Send) {
    #[cfg(feature = "rayon")]
    if items.len() > 1 {
        use rayon::prelude::*;
        items.into_par_iter().with_max_len(1).for_each(f);
        return;
    }
    items.into_iter().for_each(f);
}

// ---------------------------------------------------------------------------------------------
// Packed matrix and micro-kernels
// ---------------------------------------------------------------------------------------------

/// Right-hand matrix `B` (`[k, n]`) stored in `KC`-deep blocks of `NR`-wide panels.
pub(crate) struct PackedB {
    k: usize,
    n: usize,
    data: Vec<f32>,
}

impl PackedB {
    /// Pack a row-major `[k, n]` matrix whose row `p` is `row(p)`.
    pub(crate) fn from_rows<'a>(k: usize, n: usize, row: impl Fn(usize) -> &'a [f32]) -> Self {
        let mut packed = Self {
            k,
            n,
            data: Vec::new(),
        };
        packed.repack_rows(k, row);
        packed
    }

    fn repack_rows<'a>(&mut self, k: usize, row: impl Fn(usize) -> &'a [f32]) {
        self.k = k;
        let panels = self.n.div_ceil(NR);
        self.data.resize(k * panels * NR, 0.0);
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            let block = &mut self.data[pc * panels * NR..][..kc * panels * NR];
            for p in 0..kc {
                let src = row(pc + p);
                pack_row::<NR>(src, block, p, kc);
            }
        }
    }

    /// Pack the transpose of a row-major `[n, k]` matrix.
    pub(crate) fn from_transposed(k: usize, n: usize, src: &[f32]) -> Self {
        let panels = n.div_ceil(NR);
        let mut data = vec![0.0f32; k * panels * NR];
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            let block = &mut data[pc * panels * NR..][..kc * panels * NR];
            for (j, panel) in block.chunks_exact_mut(kc * NR).enumerate() {
                let cols = NR.min(n - j * NR);
                let src = &src[j * NR * k + pc..];
                assert!(available() && src.len() >= (cols - 1) * k + kc);
                let mut done = 0;
                // SAFETY: CPU support is asserted. Each call reads rows `c..c + 8 <= cols` and
                // columns `p..p + 8 <= kc` of `src`, and writes rows `p..p + 8` of the panel.
                unsafe {
                    while done + 8 <= cols {
                        for p in (0..kc - kc % 8).step_by(8) {
                            let from = src.as_ptr().add(done * k + p);
                            let to = panel.as_mut_ptr().add(p * NR + done);
                            transpose_8x8(from, k, to, NR);
                        }
                        done += 8;
                    }
                }
                for c in 0..cols {
                    // Columns past the last full 8x8 block, and all of any column `>= done`.
                    let first = if c < done { kc - kc % 8 } else { 0 };
                    for p in first..kc {
                        panel[p * NR + c] = src[c * k + p];
                    }
                }
            }
        }
        Self { k, n, data }
    }
}

/// Write the transpose of the 8x8 block at `src` (row stride `rs`) to `dst` (row stride `ds`).
///
/// # Safety
/// AVX2 must be available; both blocks must be valid for 8 rows of 8 values.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn transpose_8x8(src: *const f32, rs: usize, dst: *mut f32, ds: usize) {
    // SAFETY: the caller guarantees both blocks are valid.
    unsafe {
        // Pair row r with row r + 4 in the two 128-bit halves.
        let load = |r: usize, at: usize| {
            let lo = _mm256_castps128_ps256(_mm_loadu_ps(src.add(r * rs + at)));
            _mm256_insertf128_ps::<1>(lo, _mm_loadu_ps(src.add((r + 4) * rs + at)))
        };
        for half in 0..2 {
            let at = half * 4;
            let (r0, r1, r2, r3) = (load(0, at), load(1, at), load(2, at), load(3, at));
            let (a, b) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpackhi_ps(r0, r1));
            let (c, d) = (_mm256_unpacklo_ps(r2, r3), _mm256_unpackhi_ps(r2, r3));
            let out = [
                _mm256_shuffle_ps::<0b01_00_01_00>(a, c),
                _mm256_shuffle_ps::<0b11_10_11_10>(a, c),
                _mm256_shuffle_ps::<0b01_00_01_00>(b, d),
                _mm256_shuffle_ps::<0b11_10_11_10>(b, d),
            ];
            for (i, v) in out.into_iter().enumerate() {
                _mm256_storeu_ps(dst.add((at + i) * ds), v);
            }
        }
    }
}

/// `C[M, width] (+)= A[M, kc] * panel[kc, NR]`, with `A[i, p] = a[i * rs + p * cs]` and rows of the
/// panel `stride` apart (`NR` if packed).
///
/// # Safety
/// AVX2+FMA must be available. `a` must be readable at every index above, `panel` for `kc` rows
/// of `NR` values, and `c` writable for `M` rows of `width <= NR` values with row stride `ldc`.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel<const M: usize>(
    kc: usize,
    a: *const f32,
    rs: usize,
    cs: usize,
    panel: *const f32,
    stride: usize,
    c: *mut f32,
    ldc: usize,
    width: usize,
    accumulate: bool,
) {
    let mut acc = [[_mm256_setzero_ps(); 2]; M];
    // SAFETY: all offsets are within the ranges promised by the caller.
    unsafe {
        for p in 0..kc {
            let b0 = _mm256_loadu_ps(panel.add(p * stride));
            let b1 = _mm256_loadu_ps(panel.add(p * stride + 8));
            let ap = a.add(p * cs);
            for (i, row) in acc.iter_mut().enumerate() {
                let v = _mm256_broadcast_ss(&*ap.add(i * rs));
                row[0] = _mm256_fmadd_ps(v, b0, row[0]);
                row[1] = _mm256_fmadd_ps(v, b1, row[1]);
            }
        }
        for (i, row) in acc.iter().enumerate() {
            let dst = c.add(i * ldc);
            if width == NR {
                let (mut lo, mut hi) = (row[0], row[1]);
                if accumulate {
                    lo = _mm256_add_ps(lo, _mm256_loadu_ps(dst));
                    hi = _mm256_add_ps(hi, _mm256_loadu_ps(dst.add(8)));
                }
                _mm256_storeu_ps(dst, lo);
                _mm256_storeu_ps(dst.add(8), hi);
            } else {
                let mut tmp = [0.0f32; NR];
                _mm256_storeu_ps(tmp.as_mut_ptr(), row[0]);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), row[1]);
                for (j, &v) in tmp[..width].iter().enumerate() {
                    let d = dst.add(j);
                    *d = if accumulate { *d + v } else { v };
                }
            }
        }
    }
}

/// `M` rows times `P` neighbouring full panels, for the few rows left over by [`kernel`]. The FMA
/// units need at least eight independent sums to stay busy, which `M < 4` rows of one panel lack.
///
/// Panel `q` is at `panels + q * next` and its rows are `stride` apart.
///
/// # Safety
/// As [`kernel`] with `cs = 1`, for `P` consecutive full panels.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_wide<const M: usize, const P: usize>(
    kc: usize,
    a: *const f32,
    rs: usize,
    panels: *const f32,
    stride: usize,
    next: usize,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    let mut acc = [[[_mm256_setzero_ps(); 2]; P]; M];
    // SAFETY: all offsets are within the ranges promised by the caller.
    unsafe {
        for p in 0..kc {
            for (i, row) in acc.iter_mut().enumerate() {
                let v = _mm256_broadcast_ss(&*a.add(i * rs + p));
                for (q, sum) in row.iter_mut().enumerate() {
                    let b = panels.add(q * next + p * stride);
                    sum[0] = _mm256_fmadd_ps(v, _mm256_loadu_ps(b), sum[0]);
                    sum[1] = _mm256_fmadd_ps(v, _mm256_loadu_ps(b.add(8)), sum[1]);
                }
            }
        }
        for (i, row) in acc.iter().enumerate() {
            for (q, sum) in row.iter().enumerate() {
                for (half, &v) in sum.iter().enumerate() {
                    let dst = c.add(i * ldc + q * NR + half * 8);
                    let v = if accumulate {
                        _mm256_add_ps(v, _mm256_loadu_ps(dst))
                    } else {
                        v
                    };
                    _mm256_storeu_ps(dst, v);
                }
            }
        }
    }
}

/// `C[m, b.n] (+)= A[m, b.k] * B` for row-major `A` and `C` without gaps between rows.
pub(crate) fn mul_packed(m: usize, a: &[f32], b: &PackedB, c: &mut [f32], accumulate: bool) {
    assert!(available());
    assert!(a.len() >= m * b.k && c.len() >= m * b.n);
    for start in (0..m).step_by(MC) {
        let rows = MC.min(m - start);
        let (a, c) = (&a[start * b.k..], &mut c[start * b.n..]);
        // SAFETY: CPU support and the lengths of `a` and `c` are asserted above, so `rows` rows
        // remain in both; `b.data` covers `k * panels * NR` values by construction.
        unsafe { mul_packed_avx2(rows, a, b, c, accumulate) }
    }
}

/// # Safety
/// See [`mul_packed`].
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mul_packed_avx2(m: usize, a: &[f32], b: &PackedB, c: &mut [f32], accumulate: bool) {
    let (k, n) = (b.k, b.n);
    let panels = n.div_ceil(NR);
    let c_ptr = c.as_mut_ptr();
    for pc in (0..k).step_by(KC) {
        let kc = KC.min(k - pc);
        let acc = accumulate || pc > 0;
        // SAFETY: rows `< m`, columns `< n` and depth `< k` stay inside the asserted lengths.
        unsafe {
            let block = b.data.as_ptr().add(pc * panels * NR);
            let a_ptr = a.as_ptr().add(pc);
            let full = m - m % MR;
            for j in 0..panels {
                let panel = block.add(j * kc * NR);
                let col = j * NR;
                let width = NR.min(n - col);
                for i in (0..full).step_by(MR) {
                    let (ap, cp) = (a_ptr.add(i * k), c_ptr.add(i * n + col));
                    kernel::<MR>(kc, ap, k, 1, panel, NR, cp, n, width, acc);
                }
            }
            let (rest, a, c) = (m - full, a_ptr.add(full * k), c_ptr.add(full * n));
            let whole = n / NR;
            few_rows(rest, kc, a, k, block, NR, kc * NR, whole, c, n, acc);
            if whole < panels {
                let (panel, col) = (block.add(whole * kc * NR), whole * NR);
                let c = c.add(col);
                one_panel(rest, kc, a, k, 1, panel, NR, c, n, n - col, acc);
            }
        }
    }
}

/// [`kernel`] for `m <= MR` rows given at run time.
///
/// # Safety
/// As [`kernel`].
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn one_panel(
    m: usize,
    kc: usize,
    a: *const f32,
    rs: usize,
    cs: usize,
    panel: *const f32,
    stride: usize,
    c: *mut f32,
    ldc: usize,
    width: usize,
    acc: bool,
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        match m {
            0 => {}
            1 => kernel::<1>(kc, a, rs, cs, panel, stride, c, ldc, width, acc),
            2 => kernel::<2>(kc, a, rs, cs, panel, stride, c, ldc, width, acc),
            3 => kernel::<3>(kc, a, rs, cs, panel, stride, c, ldc, width, acc),
            4 => kernel::<4>(kc, a, rs, cs, panel, stride, c, ldc, width, acc),
            5 => kernel::<5>(kc, a, rs, cs, panel, stride, c, ldc, width, acc),
            _ => kernel::<MR>(kc, a, rs, cs, panel, stride, c, ldc, width, acc),
        }
    }
}

/// `m < MR` rows times the first `panels` panels, all of them full. See [`kernel_wide`] for
/// `stride` and `next`.
///
/// # Safety
/// As [`kernel`], for each of those panels.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn few_rows(
    m: usize,
    kc: usize,
    a: *const f32,
    k: usize,
    b: *const f32,
    stride: usize,
    next: usize,
    panels: usize,
    c: *mut f32,
    ldc: usize,
    acc: bool,
) {
    let mut j = 0;
    while j < panels {
        // SAFETY: panels `j..j + P <= panels` are complete.
        unsafe {
            let (bp, cp) = (b.add(j * next), c.add(j * NR));
            let left = panels - j;
            j += match m {
                1 if left >= 4 => {
                    kernel_wide::<1, 4>(kc, a, k, bp, stride, next, cp, ldc, acc);
                    4
                }
                2 if left >= 2 => {
                    kernel_wide::<2, 2>(kc, a, k, bp, stride, next, cp, ldc, acc);
                    2
                }
                3 if left >= 2 => {
                    kernel_wide::<3, 2>(kc, a, k, bp, stride, next, cp, ldc, acc);
                    2
                }
                _ => {
                    one_panel(m, kc, a, k, 1, bp, stride, cp, ldc, NR, acc);
                    1
                }
            };
        }
    }
}

/// `C[m, n] (+)= A[m, k] * B[k, n]` with `B` used as it is, row-major and unpacked. Worth it when
/// there are too few rows to repay packing `B`.
pub(crate) fn mul_unpacked(
    m: usize,
    a: &[f32],
    k: usize,
    b: &[f32],
    n: usize,
    c: &mut [f32],
    accumulate: bool,
) {
    assert!(available());
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let whole = n - n % NR;
    // SAFETY: CPU support and lengths are asserted above. The last, incomplete panel is copied,
    // because the kernels always read `NR` values per row of it.
    unsafe { mul_unpacked_avx2(m, a, k, b, n, whole, c, accumulate) }
}

/// # Safety
/// See [`mul_unpacked`].
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mul_unpacked_avx2(
    m: usize,
    a: &[f32],
    k: usize,
    b: &[f32],
    n: usize,
    whole: usize,
    c: &mut [f32],
    accumulate: bool,
) {
    let mut edge = [0.0f32; KC * NR];
    for pc in (0..k).step_by(KC) {
        let kc = KC.min(k - pc);
        let acc = accumulate || pc > 0;
        if whole < n {
            for (p, line) in edge.chunks_exact_mut(NR).take(kc).enumerate() {
                line[..n - whole].copy_from_slice(&b[(pc + p) * n + whole..(pc + p + 1) * n]);
            }
        }
        for i in (0..m).step_by(4) {
            let rows = 4.min(m - i);
            // SAFETY: rows `i..i + rows <= m`, depth `pc..pc + kc <= k`, columns `< n`.
            unsafe {
                let ap = a.as_ptr().add(i * k + pc);
                let cp = c.as_mut_ptr().add(i * n);
                let bp = b.as_ptr().add(pc * n);
                few_rows(rows, kc, ap, k, bp, n, NR, whole / NR, cp, n, acc);
                if whole < n {
                    let (c, e) = (cp.add(whole), edge.as_ptr());
                    one_panel(rows, kc, ap, k, 1, e, NR, c, n, n - whole, acc);
                }
            }
        }
    }
}

/// `C[m, b.n] += A^T * B` for one depth block, where `strips` holds `A` packed as `MR`-wide strips.
fn mul_strips(m: usize, strips: &[f32], b: &PackedB, c: &mut [f32]) {
    let (kc, n) = (b.k, b.n);
    assert!(available() && kc <= KC);
    assert!(strips.len() >= m.div_ceil(MR) * kc * MR && c.len() >= m * n);
    for (j, panel) in b.data.chunks_exact(kc * NR).enumerate() {
        let col = j * NR;
        let width = NR.min(n - col);
        for i in (0..m).step_by(MR) {
            let a = strips[i / MR * kc * MR..].as_ptr();
            let dst = c[i * n + col..].as_mut_ptr();
            let p = panel.as_ptr();
            // SAFETY: CPU support and lengths are asserted above. The strip holds `kc * MR`
            // values, the panel `kc * NR`, and rows `i..i + M` with `M <= m - i` are inside `c`.
            unsafe {
                let rows = MR.min(m - i);
                one_panel(rows, kc, a, 1, MR, p, NR, dst, n, width, true);
            }
        }
    }
}

/// `y[j] += dot(w[j], x)` for a row-major `w` (`[y.len(), x.len()]`).
pub(crate) fn gemv_add(w: &[f32], x: &[f32], y: &mut [f32]) {
    assert!(available() && w.len() == x.len() * y.len());
    // SAFETY: CPU support and lengths are asserted above.
    unsafe { gemv_add_avx2(w, x, y) }
}

/// # Safety
/// See [`gemv_add`].
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemv_add_avx2(w: &[f32], x: &[f32], y: &mut [f32]) {
    let k = x.len();
    let (mut rows, mut tail) = (w.chunks_exact(8 * k), y.chunks_exact_mut(8));
    for (block, out) in (&mut rows).zip(&mut tail) {
        // SAFETY: `block` holds 8 rows of `k` values and `out` 8 values.
        unsafe { dot_rows::<8>(block.as_ptr(), x, out.as_mut_ptr()) };
    }
    for (row, out) in rows.remainder().chunks_exact(k).zip(tail.into_remainder()) {
        // SAFETY: `row` holds `k` values and `out` one value.
        unsafe { dot_rows::<1>(row.as_ptr(), x, out) };
    }
}

/// `out[r] += dot(w[r], x)` for `R` rows of `x.len()` values.
///
/// # Safety
/// AVX2+FMA must be available, `w` readable for `R * x.len()` values and `out` writable for `R`.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dot_rows<const R: usize>(w: *const f32, x: &[f32], out: *mut f32) {
    let k = x.len();
    let simd = k - k % 8;
    let mut acc = [_mm256_setzero_ps(); R];
    // SAFETY: offsets stay below `R * k`, `k` and `R` respectively.
    unsafe {
        for p in (0..simd).step_by(8) {
            let v = _mm256_loadu_ps(x.as_ptr().add(p));
            for (r, a) in acc.iter_mut().enumerate() {
                *a = _mm256_fmadd_ps(v, _mm256_loadu_ps(w.add(r * k + p)), *a);
            }
        }
        for (r, &a) in acc.iter().enumerate() {
            let half = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
            let mut sum = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)));
            for (p, &v) in x.iter().enumerate().skip(simd) {
                sum += *w.add(r * k + p) * v;
            }
            *out.add(r) += sum;
        }
    }
}

/// `C[m, n] += A[m, k] * W^T` for a row-major `W` (`[n, k]`), without packing `W`.
pub(crate) fn mul_transposed_add(m: usize, a: &[f32], w: &[f32], k: usize, c: &mut [f32]) {
    mul_transposed_add_stride(m, a, w, k, c, w.len() / k);
}

/// [`mul_transposed_add`] into the first columns of a `C` with `stride` columns.
pub(crate) fn mul_transposed_add_stride(
    m: usize,
    a: &[f32],
    w: &[f32],
    k: usize,
    c: &mut [f32],
    stride: usize,
) {
    let n = w.len() / k;
    assert!(available() && w.len() == n * k && stride >= n);
    assert!(a.len() >= m * k && (m == 0 || c.len() >= (m - 1) * stride + n));
    // Keep a block of `W` in L1 or L2 while all rows of `A` pass over it.
    let block = (16 * 1024 / k).clamp(1, 16) * 8;
    for top in (0..n).step_by(block) {
        let bottom = (top + block).min(n);
        for i in (0..m).step_by(4) {
            let (ap, cp) = (a[i * k..].as_ptr(), c[i * stride..].as_mut_ptr());
            // SAFETY: CPU support and lengths are asserted above; rows `i..i + 4` are capped at
            // `m` and rows of `W` at `n`.
            unsafe {
                match m - i {
                    1 => dot_rows_by::<1, 8>(ap, k, w, top..bottom, cp, stride),
                    2 => dot_rows_by::<2, 4>(ap, k, w, top..bottom, cp, stride),
                    3 => dot_rows_by::<3, 4>(ap, k, w, top..bottom, cp, stride),
                    _ => dot_rows_by::<4, 2>(ap, k, w, top..bottom, cp, stride),
                }
            }
        }
    }
}

/// `M` rows of `A` against the given rows of `W`, `R` of them at a time.
///
/// # Safety
/// AVX2+FMA must be available, `a` readable for `M * k` values, the rows of `w` in bounds and `c`
/// writable for `M` rows with stride `n` at those columns.
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_rows_by<const M: usize, const R: usize>(
    a: *const f32,
    k: usize,
    w: &[f32],
    rows: std::ops::Range<usize>,
    c: *mut f32,
    n: usize,
) {
    let mut r = rows.start;
    // SAFETY: guaranteed by the caller; `r + R <= rows.end` in the first loop.
    unsafe {
        while r + R <= rows.end {
            dots::<M, R>(a, k, w.as_ptr().add(r * k), c.add(r), n);
            r += R;
        }
        while r < rows.end {
            dots::<M, 1>(a, k, w.as_ptr().add(r * k), c.add(r), n);
            r += 1;
        }
    }
}

/// `c[i * n + r] += dot(a[i], w[r])` for `M` by `R` rows of `k` values.
///
/// # Safety
/// See [`dot_rows_by`].
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn dots<const M: usize, const R: usize>(
    a: *const f32,
    k: usize,
    w: *const f32,
    c: *mut f32,
    n: usize,
) {
    let simd = k - k % 8;
    let mut acc = [[_mm256_setzero_ps(); R]; M];
    // SAFETY: offsets stay below `M * k`, `R * k` and the caller's bounds for `c`.
    unsafe {
        for p in (0..simd).step_by(8) {
            let av: [__m256; M] = std::array::from_fn(|i| _mm256_loadu_ps(a.add(i * k + p)));
            for r in 0..R {
                let wv = _mm256_loadu_ps(w.add(r * k + p));
                for (row, &v) in acc.iter_mut().zip(&av) {
                    row[r] = _mm256_fmadd_ps(v, wv, row[r]);
                }
            }
        }
        let mut sums = [0.0f32; 16];
        let mut lanes = [_mm256_setzero_ps(); 16];
        for (lane, &v) in lanes.iter_mut().zip(acc.iter().flatten()) {
            *lane = v;
        }
        for (group, out) in lanes.chunks_exact(8).zip(sums.chunks_exact_mut(8)) {
            _mm256_storeu_ps(out.as_mut_ptr(), sum_lanes(group));
            if M * R <= 8 {
                break;
            }
        }
        for i in 0..M {
            for r in 0..R {
                let mut sum = sums[i * R + r];
                for p in simd..k {
                    sum += *a.add(i * k + p) * *w.add(r * k + p);
                }
                *c.add(i * n + r) += sum;
            }
        }
    }
}

/// The sums of the lanes of eight vectors.
///
/// # Safety
/// AVX2 must be available. (Safe functions with `target_feature` need Rust 1.86.)
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum_lanes(v: &[__m256]) -> __m256 {
    let a = _mm256_hadd_ps(_mm256_hadd_ps(v[0], v[1]), _mm256_hadd_ps(v[2], v[3]));
    let b = _mm256_hadd_ps(_mm256_hadd_ps(v[4], v[5]), _mm256_hadd_ps(v[6], v[7]));
    _mm256_add_ps(
        _mm256_permute2f128_ps::<0x20>(a, b),
        _mm256_permute2f128_ps::<0x31>(a, b),
    )
}

// ---------------------------------------------------------------------------------------------
// Work splitting
// ---------------------------------------------------------------------------------------------

/// Split batch rows `0..batch_sizes[0]` into at most `parts` contiguous ranges holding roughly
/// the same number of tokens. Rows are sorted by length, so the first rows are the longest.
pub(crate) fn split_rows(
    batch_sizes: &[usize],
    total_tokens: usize,
    parts: usize,
) -> Vec<(usize, usize)> {
    let batch = batch_sizes[0];
    if parts <= 1 || batch == 1 {
        return vec![(0, batch)];
    }
    let target = total_tokens.div_ceil(parts);
    let mut ranges = Vec::with_capacity(parts);
    let (mut start, mut held, mut len) = (0, 0, batch_sizes.len());
    for row in 0..batch {
        while batch_sizes[len - 1] <= row {
            len -= 1;
        }
        held += len;
        let end = row + 1;
        // Cut on full micro-kernel rows where the batch is large enough for that to matter.
        let aligned = (end - start) % MR == 0 || batch < 4 * MR;
        if held >= target && aligned && ranges.len() + 1 < parts && end < batch {
            ranges.push((start, end));
            (start, held) = (end, 0);
        }
    }
    ranges.push((start, batch));
    ranges
}

/// For each row range, collect its disjoint mutable slice of every timestep that reaches it.
pub(crate) fn split_steps<'a>(
    mut data: &'a mut [f32],
    batch_sizes: &[usize],
    ranges: &[(usize, usize)],
    width: usize,
) -> Vec<Vec<&'a mut [f32]>> {
    let mut out: Vec<Vec<&'a mut [f32]>> = ranges
        .iter()
        .map(|_| Vec::with_capacity(batch_sizes.len()))
        .collect();
    for &bt in batch_sizes {
        let (mut step, rest) = data.split_at_mut(bt * width);
        data = rest;
        for (steps, &(start, end)) in out.iter_mut().zip(ranges) {
            if start >= bt {
                break;
            }
            let (head, tail) = step.split_at_mut((end.min(bt) - start) * width);
            steps.push(head);
            step = tail;
        }
    }
    out
}

/// Split the leading dimension of `a` (`[m, wa]`) and `c` (`[m, wc]`) and multiply in parallel.
pub(crate) fn par_mul_packed(m: usize, a: &[f32], b: &PackedB, c: &mut [f32]) {
    let parts = threads_for(m.saturating_mul(b.k).saturating_mul(b.n));
    let rows = m.div_ceil(parts).next_multiple_of(MR);
    let tasks: Vec<_> = a.chunks(rows * b.k).zip(c.chunks_mut(rows * b.n)).collect();
    for_each_task(tasks, |(a, c)| mul_packed(a.len() / b.k, a, b, c, false));
}

// ---------------------------------------------------------------------------------------------
// RNN
// ---------------------------------------------------------------------------------------------

/// Forward pass. Shapes are validated by the caller; `total_tokens > 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rnn_forward(
    x: &[f32],
    batch_sizes: &[usize],
    h_0: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    bias: &[f32],
    input_size: usize,
    hidden_size: usize,
    y: &mut [f32],
    h_n: &mut [f32],
) {
    let (i, h) = (input_size, hidden_size);
    let tokens = x.len() / i;
    if tokens <= DIRECT_MAX_TOKENS {
        return rnn_forward_direct(x, batch_sizes, h_0, w_ih, w_hh, bias, i, h, y, h_n);
    }

    let w_ih_t = PackedB::from_transposed(i, h, w_ih);
    par_mul_packed(tokens, x, &w_ih_t, y);

    let w_hh_t = PackedB::from_transposed(h, h, w_hh);
    let parts = threads_for(tokens.saturating_mul(h).saturating_mul(h));
    let ranges = split_rows(batch_sizes, tokens, parts);
    let steps = split_steps(y, batch_sizes, &ranges, h);
    let mut h_n_rest = h_n;
    let mut tasks = Vec::with_capacity(ranges.len());
    for (&(start, end), steps) in ranges.iter().zip(steps) {
        let (h_n_part, rest) = h_n_rest.split_at_mut((end - start) * h);
        h_n_rest = rest;
        tasks.push((&h_0[start * h..end * h], steps, h_n_part));
    }
    for_each_task(tasks, |(h_0, mut steps, h_n)| {
        let mut prev: &[f32] = h_0;
        for y_t in &mut steps {
            let rows = y_t.len() / h;
            mul_packed(rows, prev, &w_hh_t, y_t, true);
            for row in y_t.chunks_exact_mut(h) {
                bias_tanh_f32(row, bias);
            }
            prev = y_t;
        }
        // Later steps hold fewer rows, so writing them in order leaves each row's last state.
        for y_t in &steps {
            h_n[..y_t.len()].copy_from_slice(y_t);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn rnn_forward_direct(
    x: &[f32],
    batch_sizes: &[usize],
    h_0: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    bias: &[f32],
    i: usize,
    h: usize,
    y: &mut [f32],
    h_n: &mut [f32],
) {
    h_n.copy_from_slice(h_0);
    let mut offset = 0;
    for &bt in batch_sizes {
        for r in 0..bt {
            let out = &mut y[(offset + r) * h..][..h];
            let state = &mut h_n[r * h..][..h];
            out.fill(0.0);
            gemv_add(w_ih, &x[(offset + r) * i..][..i], out);
            gemv_add(w_hh, state, out);
            bias_tanh_f32(out, bias);
            state.copy_from_slice(out);
        }
        offset += bt;
    }
}

/// Gradients to compute; `None` skips the work for that output.
pub(crate) struct Grads<'a> {
    pub dx: Option<&'a mut [f32]>,
    pub dh_0: Option<&'a mut [f32]>,
    pub dw_ih: Option<&'a mut [f32]>,
    pub dw_hh: Option<&'a mut [f32]>,
    pub db: Option<&'a mut [f32]>,
}

/// Backward pass. Shapes are validated by the caller; `total_tokens > 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rnn_backward(
    grad_y: &[f32],
    grad_h_n: &[f32],
    x: &[f32],
    y: &[f32],
    batch_sizes: &[usize],
    h_0: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    input_size: usize,
    hidden_size: usize,
    grads: Grads<'_>,
) {
    let (i, h) = (input_size, hidden_size);
    let tokens = x.len() / i;
    let offsets: Vec<usize> = batch_sizes
        .iter()
        .scan(0, |acc, &bt| {
            let start = *acc;
            *acc += bt;
            Some(start)
        })
        .collect();

    // 1. Through time: dz[t] = (grad_y[t] + dz[t + 1] * W_hh) * (1 - y[t]^2)
    let mut dz = vec![0.0f32; tokens * h];
    let mut dh = grad_h_n.to_vec();
    {
        let need_dh_0 = grads.dh_0.is_some();
        // A single step without an `h_0` gradient never multiplies by `w_hh`.
        let w_hh_rows = (batch_sizes.len() > 1 || need_dh_0)
            .then(|| PackedB::from_rows(h, h, |p| &w_hh[p * h..][..h]));
        let parts = threads_for(tokens.saturating_mul(h).saturating_mul(h));
        let ranges = split_rows(batch_sizes, tokens, parts);
        let steps = split_steps(&mut dz, batch_sizes, &ranges, h);
        let mut dh_rest = dh.as_mut_slice();
        let mut tasks = Vec::with_capacity(ranges.len());
        for (&(start, end), steps) in ranges.iter().zip(steps) {
            let (part, rest) = dh_rest.split_at_mut((end - start) * h);
            dh_rest = rest;
            tasks.push((start, steps, part));
        }
        for_each_task(tasks, |(start, mut steps, dh)| {
            let mut dh_prev = vec![0.0f32; dh.len()];
            for (t, dz_t) in steps.iter_mut().enumerate().rev() {
                let len = dz_t.len();
                let at = (offsets[t] + start) * h;
                for (((d, &gy), &yv), &dhv) in dz_t
                    .iter_mut()
                    .zip(&grad_y[at..at + len])
                    .zip(&y[at..at + len])
                    .zip(&dh[..len])
                {
                    *d = (gy + dhv) * (1.0 - yv * yv);
                }
                if let (true, Some(w)) = (t > 0 || need_dh_0, &w_hh_rows) {
                    mul_packed(len / h, dz_t, w, &mut dh_prev[..len], false);
                    dh[..len].copy_from_slice(&dh_prev[..len]);
                }
            }
        });
    }
    if let Some(out) = grads.dh_0 {
        out.copy_from_slice(&dh);
    }

    // 2. Input gradient
    if let Some(out) = grads.dx {
        let w_ih_rows = PackedB::from_rows(h, i, |p| &w_ih[p * i..][..i]);
        par_mul_packed(tokens, &dz, &w_ih_rows, out);
    }

    // 3. Weight gradients
    weight_grads(
        &dz,
        h,
        x,
        i,
        y,
        h,
        h_0,
        batch_sizes,
        &offsets,
        false,
        grads.dw_ih,
        grads.dw_hh,
    );
    if let Some(out) = grads.db {
        out.fill(0.0);
        for row in dz.chunks_exact(h) {
            add_to(out, row);
        }
    }
}

/// `dW_ih = dz^T * x` (`[m, i]`) and `dW_hh = dz^T * h_prev` (`[m, h]`), sharing the packed `dz`
/// (`[tokens, m]`). `h_prev` of a token is the row of `y` one step earlier, or a row of `h_0`.
/// `by_rows` lets threads share the work by gradient rows instead of tokens, if there are enough.
#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_grads(
    dz: &[f32],
    m: usize,
    x: &[f32],
    i: usize,
    y: &[f32],
    h: usize,
    h_0: &[f32],
    batch_sizes: &[usize],
    offsets: &[usize],
    by_rows: bool,
    dw_ih: Option<&mut [f32]>,
    dw_hh: Option<&mut [f32]>,
) {
    let tokens = dz.len() / m;
    let (need_ih, need_hh) = (dw_ih.is_some(), dw_hh.is_some());
    if !need_ih && !need_hh {
        return;
    }
    let mut prev_row = vec![0usize; tokens]; // row of y holding h_prev; only for t > 0
    for t in 1..batch_sizes.len() {
        for r in 0..batch_sizes[t] {
            prev_row[offsets[t] + r] = offsets[t - 1] + r;
        }
    }
    let width = if need_ih { i } else { 0 } + if need_hh { h } else { 0 };
    let parts = threads_for(tokens.saturating_mul(m).saturating_mul(width));
    if by_rows && parts > 1 && m / parts >= 4 * MR {
        return weight_grads_by_rows(dz, m, x, i, y, h, h_0, &prev_row, parts, dw_ih, dw_hh);
    }
    let per_part = tokens.div_ceil(parts);
    // The first thread adds straight into the outputs, the others into private copies.
    let none: &mut [f32] = &mut [];
    let none_2: &mut [f32] = &mut [];
    let out_ih = dw_ih.unwrap_or(none);
    let out_hh = dw_hh.unwrap_or(none_2);
    out_ih.fill(0.0);
    out_hh.fill(0.0);
    let mut partial: Vec<(Vec<f32>, Vec<f32>)> = (1..tokens.div_ceil(per_part))
        .map(|_| (vec![0.0; out_ih.len()], vec![0.0; out_hh.len()]))
        .collect();
    let mut targets = vec![(&mut *out_ih, &mut *out_hh)];
    targets.extend(
        partial
            .iter_mut()
            .map(|(a, b)| (a.as_mut_slice(), b.as_mut_slice())),
    );
    let tasks: Vec<_> = targets.into_iter().enumerate().collect();
    for_each_task(tasks, |(part, (g_ih, g_hh))| {
        let end = ((part + 1) * per_part).min(tokens);
        let mut strips = Vec::new();
        let mut b_ih = PackedB::from_rows(0, i, |_| &[]);
        let mut b_hh = PackedB::from_rows(0, h, |_| &[]);
        for pc in (part * per_part..end).step_by(KC) {
            let kc = KC.min(end - pc);
            pack_strips(&dz[pc * m..][..kc * m], m, &mut strips);
            if need_ih {
                b_ih.repack_rows(kc, |p| &x[(pc + p) * i..][..i]);
                mul_strips(m, &strips, &b_ih, g_ih);
            }
            if need_hh {
                b_hh.repack_rows(kc, |p| {
                    let token = pc + p;
                    if token < batch_sizes[0] {
                        &h_0[token * h..][..h]
                    } else {
                        &y[prev_row[token] * h..][..h]
                    }
                });
                mul_strips(m, &strips, &b_hh, g_hh);
            }
        }
    });
    for (g_ih, g_hh) in &partial {
        add_to(out_ih, g_ih);
        add_to(out_hh, g_hh);
    }
}

/// [`weight_grads`] with every thread owning a range of gradient rows. Each thread repeats the
/// packing of `x` and `y`, but none needs a private copy of the gradients that must be added up.
#[allow(clippy::too_many_arguments)]
fn weight_grads_by_rows(
    dz: &[f32],
    m: usize,
    x: &[f32],
    i: usize,
    y: &[f32],
    h: usize,
    h_0: &[f32],
    prev_row: &[usize],
    parts: usize,
    dw_ih: Option<&mut [f32]>,
    dw_hh: Option<&mut [f32]>,
) {
    let (tokens, batch) = (dz.len() / m, h_0.len() / h);
    let rows = m.div_ceil(parts).next_multiple_of(MR);
    let mut ih = dw_ih.map(|dw| dw.chunks_mut(rows * i));
    let mut hh = dw_hh.map(|dw| dw.chunks_mut(rows * h));
    let tasks: Vec<_> = (0..m)
        .step_by(rows)
        .map(|first| {
            (
                first,
                ih.as_mut().and_then(Iterator::next),
                hh.as_mut().and_then(Iterator::next),
            )
        })
        .collect();
    for_each_task(tasks, |(first, mut ih, mut hh)| {
        let count = rows.min(m - first);
        let (mut part, mut strips) = (Vec::new(), Vec::new());
        let mut b_ih = PackedB::from_rows(0, i, |_| &[]);
        let mut b_hh = PackedB::from_rows(0, h, |_| &[]);
        for g in [&mut ih, &mut hh].into_iter().flatten() {
            g.fill(0.0);
        }
        for pc in (0..tokens).step_by(KC) {
            let kc = KC.min(tokens - pc);
            part.clear();
            for row in dz[pc * m..][..kc * m].chunks_exact(m) {
                part.extend_from_slice(&row[first..first + count]);
            }
            pack_strips(&part, count, &mut strips);
            if let Some(g) = &mut ih {
                b_ih.repack_rows(kc, |p| &x[(pc + p) * i..][..i]);
                mul_strips(count, &strips, &b_ih, g);
            }
            if let Some(g) = &mut hh {
                b_hh.repack_rows(kc, |p| {
                    let token = pc + p;
                    if token < batch {
                        &h_0[token * h..][..h]
                    } else {
                        &y[prev_row[token] * h..][..h]
                    }
                });
                mul_strips(count, &strips, &b_hh, g);
            }
        }
    });
}

pub(crate) fn add_to(out: &mut [f32], part: &[f32]) {
    for (o, &v) in out.iter_mut().zip(part) {
        *o += v;
    }
}

/// Spread one row over `W`-wide strips of depth `kc`, as line `p` of each; pads with zeros.
#[inline]
fn pack_row<const W: usize>(row: &[f32], out: &mut [f32], p: usize, kc: usize) {
    let mut cols = row.chunks_exact(W);
    let mut strips = out.chunks_exact_mut(W * kc);
    for (src, strip) in (&mut cols).zip(&mut strips) {
        // Fixed-size arrays make this a few moves instead of a `memcpy` call.
        let src: &[f32; W] = src.try_into().expect("chunk of W");
        strip[p * W..][..W].copy_from_slice(src);
    }
    let rest = cols.remainder();
    if let (false, Some(strip)) = (rest.is_empty(), strips.next()) {
        let dst = &mut strip[p * W..][..W];
        dst[..rest.len()].copy_from_slice(rest);
        dst[rest.len()..].fill(0.0);
    }
}

/// Pack the columns of row-major `a` (`[kc, m]`) into zero-padded strips of `MR` columns.
fn pack_strips(a: &[f32], m: usize, out: &mut Vec<f32>) {
    let kc = a.len() / m;
    out.resize(m.div_ceil(MR) * kc * MR, 0.0);
    for (p, row) in a.chunks_exact(m).enumerate() {
        pack_row::<MR>(row, out, p, kc);
    }
}
