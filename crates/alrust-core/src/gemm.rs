// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fast GEMM dispatch supporting both `faer` and `matrixmultiply` backends.

use crate::error::{AlRustError, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};

/// Supported pure-Rust GEMM backends for A/B benchmarking and runtime selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemmBackend {
    /// The packed AVX2 engine in `native` for `f32` RNNs where the CPU supports it, else `Faer`.
    #[default]
    Auto,
    Faer,
    MatrixMultiply,
}

/// Scalar trait implemented for `f32` and `f64` kernels in `alrust-core`.
pub trait KernelFloat:
    Copy + Send + Sync + PartialEq + Default + std::ops::AddAssign + faer::traits::RealField + 'static
{
    fn zero_val() -> Self;
    fn one_val() -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn tanh_val(self) -> Self;
    fn exp_val(self) -> Self;
    fn ln_1p_val(self) -> Self;
    fn abs_val(self) -> Self;
    fn max_val(self, other: Self) -> Self;
    fn erf_val(self) -> Self;
    /// `exp`, written so that loops over it vectorize. For `f32` a polynomial with an error of about
    /// one unit in the last place; for `f64` the standard library's `exp`, so that gradient checks
    /// in double precision stay exact.
    #[inline(always)]
    fn exp_fast(self) -> Self {
        self.exp_val()
    }
    /// `exp(self) - 1`, accurate near zero; for `f32` written so that loops over it vectorize.
    fn exp_m1_fast(self) -> Self;
    fn sqrt_val(self) -> Self;
    /// Natural logarithm (standard library).
    fn ln_val(self) -> Self;
    /// `self` to the power `e` (standard library).
    fn powf_val(self, e: Self) -> Self;
    /// Natural logarithm; for `f32` a branch-free polynomial that vectorizes (relative error below
    /// 2e-7 for normal results), for `f64` the standard library's.
    #[inline(always)]
    fn ln_fast(self) -> Self {
        self.ln_val()
    }
    /// `ln(1 + self)`, accurate near zero; for `f32` built on [`KernelFloat::ln_fast`].
    #[inline(always)]
    fn ln_1p_fast(self) -> Self {
        self.ln_1p_val()
    }
    /// `ln(1 + exp(-|self|))`, the shared part of softplus, log-sigmoid and BCE with logits; for
    /// `f32` one `exp` and `ln(1 + e) = 2 atanh(e / (2 + e))` by its odd series (`e` is at most 1,
    /// so the ratio is at most 1/3 and seven terms reach 2e-8): one division and no range
    /// reduction, branch-free so loops over it vectorize.
    #[inline(always)]
    fn ln1p_exp_neg_abs(self) -> Self {
        (-self.abs_val()).exp_fast().ln_1p_fast()
    }
    /// Sums of `x - k` and of `(x - k)^2` over a slice, in 8 lanes folded as
    /// `((l0 + l4) + (l1 + l5)) + ((l2 + l6) + (l3 + l7))`, then the tail in order. For `f32` on
    /// AVX2 an explicit 8-wide loop (same operations, same order, same result): the compiler's own
    /// vectorization of this loop changed with the build profile (8 lanes in a test build, 4 with
    /// shuffles in the wheel's thin-LTO build).
    #[inline(always)]
    fn shifted_sums(x: &[Self], k: Self) -> (Self, Self) {
        shifted_sums_lanes(x, k)
    }
    /// `(sum b, sum b * (a - k))` over two slices of equal length, in 8 lanes folded as in
    /// [`KernelFloat::shifted_sums`]; for `f32` on AVX2 an explicit 8-wide loop with the same
    /// result.
    #[inline(always)]
    fn dot_sums(a: &[Self], b: &[Self], k: Self) -> (Self, Self) {
        dot_sums_lanes(a, b, k)
    }
    /// `tanh`; for `f32` a branch-free polynomial and `exp` that vectorize (relative error below
    /// 3e-7), for `f64` the standard library's.
    #[inline(always)]
    fn tanh_fast(self) -> Self {
        self.tanh_val()
    }

    #[allow(clippy::too_many_arguments)]
    fn mm_gemm(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        rsa: isize,
        csa: isize,
        b: &[Self],
        rsb: isize,
        csb: isize,
        beta: Self,
        c: &mut [Self],
        rsc: isize,
        csc: isize,
    );
}

/// `exp` for `f32` (Cephes `expf`): range reduction by `ln 2`, a degree-6 polynomial, and `2^n`
/// built from the bits of the rounding constant. Branch-free and without float-to-int casts, so
/// loops over it vectorize. Relative error below 1e-7; NaN stays NaN; results are clamped to the
/// normal range, so `exp(-inf)` is about `1.6e-38` instead of 0.
#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    // `clamp` keeps NaN.
    let x = x.clamp(-87.0, 88.0);
    // Adding 1.5 * 2^23 rounds to an integer `n` and leaves `n` in the low bits of `t`.
    const MAGIC: f32 = 12_582_912.0;
    let t = x * std::f32::consts::LOG2_E + MAGIC;
    let n = t - MAGIC;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 0.5;
    let y = p * r * r + r + 1.0;
    // The bits of `t` are 0x4B40_0000 + n for |n| < 2^22; n in [-126, 127] after the clamp gives a
    // biased exponent in [1, 254].
    let exponent = t.to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y * f32::from_bits(exponent)
}

/// `ln` for `f32`: exponent and mantissa from the bits, the mantissa moved to
/// `[sqrt(1/2), sqrt(2))`, then `ln(1 + f) = 2 atanh(f / (2 + f))` by its odd series to the 9th
/// power (truncation below 1e-9). Subnormals are scaled by `2^23` first. Branch-free, so loops over
/// it vectorize. `ln(0) = -inf`, `ln(x < 0) = NaN`, `ln(inf) = inf`, NaN stays NaN.
#[inline(always)]
fn ln_f32(x: f32) -> f32 {
    let small = x < f32::MIN_POSITIVE;
    let xs = if small { x * 8_388_608.0 } else { x };
    let bits = xs.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 as f32 - 127.0;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let big = m > std::f32::consts::SQRT_2;
    m = if big { m * 0.5 } else { m };
    e += if big { 1.0 } else { 0.0 };
    e -= if small { 23.0 } else { 0.0 };
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let p = s * (2.0 + z * (2.0 / 3.0 + z * (0.4 + z * (2.0 / 7.0 + z * (2.0 / 9.0)))));
    let r = p + e * -2.121_944_4e-4 + e * 0.693_359_4;
    if x == 0.0 {
        f32::NEG_INFINITY
    } else if x == f32::INFINITY {
        f32::INFINITY
    } else if x > 0.0 {
        r
    } else {
        f32::NAN // negative or NaN
    }
}

/// The portable [`KernelFloat::shifted_sums`].
#[inline(always)]
fn shifted_sums_lanes<T: KernelFloat>(x: &[T], k: T) -> (T, T) {
    let mut s1 = [T::zero_val(); 8];
    let mut s2 = [T::zero_val(); 8];
    // two sweeps: in one loop the compiler pairs s1[l] with s2[l] and keeps one value per lane
    for ch in x.chunks_exact(8) {
        for (a, &v) in s1.iter_mut().zip(ch) {
            *a += v - k;
        }
    }
    for ch in x.chunks_exact(8) {
        for (b, &v) in s2.iter_mut().zip(ch) {
            *b += (v - k) * (v - k);
        }
    }
    let fold = |a: [T; 8]| ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    let (mut t1, mut t2) = (fold(s1), fold(s2));
    for &v in x.chunks_exact(8).remainder() {
        let d = v - k;
        t1 += d;
        t2 += d * d;
    }
    (t1, t2)
}

/// The portable [`KernelFloat::dot_sums`].
#[inline(always)]
fn dot_sums_lanes<T: KernelFloat>(a: &[T], b: &[T], k: T) -> (T, T) {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s1 = [T::zero_val(); 8];
    let mut s2 = [T::zero_val(); 8];
    for cb in b.chunks_exact(8) {
        for (acc, &v) in s1.iter_mut().zip(cb) {
            *acc += v;
        }
    }
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for ((acc, &u), &v) in s2.iter_mut().zip(ca).zip(cb) {
            *acc += v * (u - k);
        }
    }
    let fold = |a: [T; 8]| ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    let (mut t1, mut t2) = (fold(s1), fold(s2));
    let n8 = n / 8 * 8;
    for (&u, &v) in a[n8..].iter().zip(&b[n8..]) {
        t1 += v;
        t2 += v * (u - k);
    }
    (t1, t2)
}

/// [`KernelFloat::dot_sums`] for `f32` with AVX2: one sweep, two 8-lane accumulators, no FMA,
/// so the result equals [`dot_sums_lanes`].
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_sums_f32_avx2(a: &[f32], b: &[f32], k: f32) -> (f32, f32) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };
    let n = a.len().min(b.len());
    let n8 = n / 8 * 8;
    let (mut x1, mut x2) = ([0.0f32; 8], [0.0f32; 8]);
    // SAFETY: as in `shifted_sums_f32_avx2`.
    unsafe {
        let kv = _mm256_set1_ps(k);
        let (mut s1, mut s2) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for (ca, cb) in a[..n8].chunks_exact(8).zip(b[..n8].chunks_exact(8)) {
            let (u, v) = (_mm256_loadu_ps(ca.as_ptr()), _mm256_loadu_ps(cb.as_ptr()));
            s1 = _mm256_add_ps(s1, v);
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(v, _mm256_sub_ps(u, kv)));
        }
        _mm256_storeu_ps(x1.as_mut_ptr(), s1);
        _mm256_storeu_ps(x2.as_mut_ptr(), s2);
    }
    let fold = |a: [f32; 8]| ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    let (mut t1, mut t2) = (fold(x1), fold(x2));
    for (&u, &v) in a[n8..n].iter().zip(&b[n8..n]) {
        t1 += v;
        t2 += v * (u - k);
    }
    (t1, t2)
}

/// [`KernelFloat::shifted_sums`] for `f32` with AVX2: one sweep, two 8-lane accumulators,
/// multiply and add kept separate (no FMA) so the result equals [`shifted_sums_lanes`].
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn shifted_sums_f32_avx2(x: &[f32], k: f32) -> (f32, f32) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };
    let n8 = x.len() / 8 * 8;
    let (mut a, mut b) = ([0.0f32; 8], [0.0f32; 8]);
    // SAFETY: the caller guarantees AVX2; every load reads 8 values of a chunk of 8 and every
    // store writes an array of 8 (one block, as in `native.rs`, so that Rust 1.85 accepts it too).
    unsafe {
        let kv = _mm256_set1_ps(k);
        let (mut s1, mut s2) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for ch in x[..n8].chunks_exact(8) {
            let d = _mm256_sub_ps(_mm256_loadu_ps(ch.as_ptr()), kv);
            s1 = _mm256_add_ps(s1, d);
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(d, d));
        }
        _mm256_storeu_ps(a.as_mut_ptr(), s1);
        _mm256_storeu_ps(b.as_mut_ptr(), s2);
    }
    let fold = |a: [f32; 8]| ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    let (mut t1, mut t2) = (fold(a), fold(b));
    for &v in &x[n8..] {
        let d = v - k;
        t1 += d;
        t2 += d * d;
    }
    (t1, t2)
}

/// `ln(1 + exp(-|x|))` for `f32`; see [`KernelFloat::ln1p_exp_neg_abs`].
#[inline(always)]
fn ln1p_exp_neg_abs_f32(x: f32) -> f32 {
    let e = exp_f32(-x.abs());
    let s = e / (2.0 + e);
    let z = s * s;
    let p = 1.0
        + z * (1.0 / 3.0
            + z * (0.2 + z * (1.0 / 7.0 + z * (1.0 / 9.0 + z * (1.0 / 11.0 + z * (1.0 / 13.0))))));
    2.0 * s * p
}

/// `tanh` for `f32`: the Cephes odd polynomial below 0.625 in magnitude (keeps relative accuracy
/// near zero), `1 - 2 / (exp(2|x|) + 1)` with the sign above. NaN stays NaN.
#[inline(always)]
fn tanh_f32(x: f32) -> f32 {
    let ax = x.abs();
    let z = x * x;
    let poly = x + x
        * z
        * ((((-5.704_988_7e-3 * z + 2.063_909e-2) * z - 5.373_971_6e-2) * z + 1.333_144_2e-1) * z
            - 3.333_328e-1);
    let big = 1.0 - 2.0 / (exp_f32(2.0 * ax) + 1.0);
    if ax < 0.625 { poly } else { big.copysign(x) }
}

impl KernelFloat for f32 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }
    #[inline(always)]
    fn one_val() -> Self {
        1.0
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn tanh_val(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn exp_val(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn ln_1p_val(self) -> Self {
        self.ln_1p()
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        self.max(other)
    }
    #[inline(always)]
    fn erf_val(self) -> Self {
        libm::erff(self)
    }
    #[inline(always)]
    fn exp_fast(self) -> Self {
        exp_f32(self)
    }
    #[inline(always)]
    fn exp_m1_fast(self) -> Self {
        // Taylor series to the 7th power: relative error below 2e-7 for |x| < 0.5. Both branches
        // are computed and one is selected.
        let x = self;
        let series = x + x
            * x
            * (0.5
                + x * (1.0 / 6.0
                    + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0 + x / 5040.0)))));
        let direct = exp_f32(x) - 1.0;
        if x.abs() < 0.5 { series } else { direct }
    }
    #[inline(always)]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn ln_val(self) -> Self {
        self.ln()
    }
    #[inline(always)]
    fn powf_val(self, e: Self) -> Self {
        self.powf(e)
    }
    #[inline(always)]
    fn ln_fast(self) -> Self {
        ln_f32(self)
    }
    #[inline(always)]
    fn ln1p_exp_neg_abs(self) -> Self {
        ln1p_exp_neg_abs_f32(self)
    }
    #[inline(always)]
    fn dot_sums(a: &[f32], b: &[f32], k: f32) -> (f32, f32) {
        #[cfg(target_arch = "x86_64")]
        if crate::cells::use_avx2() {
            // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
            return unsafe { dot_sums_f32_avx2(a, b, k) };
        }
        dot_sums_lanes(a, b, k)
    }
    #[inline(always)]
    fn shifted_sums(x: &[f32], k: f32) -> (f32, f32) {
        #[cfg(target_arch = "x86_64")]
        if crate::cells::use_avx2() {
            // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
            return unsafe { shifted_sums_f32_avx2(x, k) };
        }
        shifted_sums_lanes(x, k)
    }
    #[inline(always)]
    fn ln_1p_fast(self) -> Self {
        // ln(1 + u) = ln(w) * u / (w - 1) with w = 1 + u, exact where w rounds to 1
        let w = 1.0 + self;
        let d = w - 1.0;
        if d == 0.0 {
            self
        } else {
            ln_f32(w) * (self / d)
        }
    }
    #[inline(always)]
    fn tanh_fast(self) -> Self {
        tanh_f32(self)
    }

    #[inline]
    fn mm_gemm(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        rsa: isize,
        csa: isize,
        b: &[Self],
        rsb: isize,
        csb: isize,
        beta: Self,
        c: &mut [Self],
        rsc: isize,
        csc: isize,
    ) {
        // SAFETY: Caller (`gemm_rm`) validates that `a`, `b`, and `c` cover the exact
        // `[M, K]`, `[K, N]`, and `[M, N]` index ranges implied by the row/column strides.
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                alpha,
                a.as_ptr(),
                rsa,
                csa,
                b.as_ptr(),
                rsb,
                csb,
                beta,
                c.as_mut_ptr(),
                rsc,
                csc,
            );
        }
    }
}

impl KernelFloat for f64 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }
    #[inline(always)]
    fn one_val() -> Self {
        1.0
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn tanh_val(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn exp_val(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn ln_1p_val(self) -> Self {
        self.ln_1p()
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        self.max(other)
    }
    #[inline(always)]
    fn erf_val(self) -> Self {
        libm::erf(self)
    }
    #[inline(always)]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn ln_val(self) -> Self {
        self.ln()
    }
    #[inline(always)]
    fn powf_val(self, e: Self) -> Self {
        self.powf(e)
    }
    #[inline(always)]
    fn exp_m1_fast(self) -> Self {
        self.exp_m1()
    }

    #[inline]
    fn mm_gemm(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        rsa: isize,
        csa: isize,
        b: &[Self],
        rsb: isize,
        csb: isize,
        beta: Self,
        c: &mut [Self],
        rsc: isize,
        csc: isize,
    ) {
        // SAFETY: Caller (`gemm_rm`) validates that `a`, `b`, and `c` cover the exact
        // `[M, K]`, `[K, N]`, and `[M, N]` index ranges implied by the row/column strides.
        unsafe {
            matrixmultiply::dgemm(
                m,
                k,
                n,
                alpha,
                a.as_ptr(),
                rsa,
                csa,
                b.as_ptr(),
                rsb,
                csb,
                beta,
                c.as_mut_ptr(),
                rsc,
                csc,
            );
        }
    }
}

/// GEMMs with `m * k * n` below this always run on the calling thread.
pub const GEMM_PAR_THRESHOLD: usize = 524_288;

/// Select `faer` parallelism level. Uses Rayon only from [`GEMM_PAR_THRESHOLD`]
/// and the `rayon` feature is enabled.
#[inline]
pub(crate) fn select_par(m: usize, k: usize, n: usize, allow_parallel: bool) -> Par {
    if !allow_parallel {
        return Par::Seq;
    }
    #[cfg(feature = "rayon")]
    {
        if m.saturating_mul(k).saturating_mul(n) >= GEMM_PAR_THRESHOLD {
            Par::rayon(0)
        } else {
            Par::Seq
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (m, k, n);
        Par::Seq
    }
}

/// Row-major GEMM: `C = alpha * op(A) * op(B) + beta * C`.
///
/// - If `trans_a` is false, `a` is `[m, k]` row-major; if true, `a` is `[k, m]` row-major.
/// - If `trans_b` is false, `b` is `[k, n]` row-major; if true, `b` is `[n, k]` row-major.
/// - `c` is always `[m, n]` row-major.
/// - `accumulate`: false overwrites `C` (`beta = 0`), true adds to `C` (`beta = 1`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_rm<T: KernelFloat>(
    backend: GemmBackend,
    m: usize,
    k: usize,
    n: usize,
    a: &[T],
    trans_a: bool,
    b: &[T],
    trans_b: bool,
    c: &mut [T],
    accumulate: bool,
    allow_parallel: bool,
) -> Result<()> {
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| AlRustError::InvalidShape("GEMM dimensions m*k overflow".to_string()))?;
    let expected_b = k
        .checked_mul(n)
        .ok_or_else(|| AlRustError::InvalidShape("GEMM dimensions k*n overflow".to_string()))?;
    let expected_c = m
        .checked_mul(n)
        .ok_or_else(|| AlRustError::InvalidShape("GEMM dimensions m*n overflow".to_string()))?;

    if a.len() < expected_a {
        return Err(AlRustError::InvalidShape(format!(
            "GEMM lhs slice too short: expected >= {expected_a}, got {}",
            a.len()
        )));
    }
    if b.len() < expected_b {
        return Err(AlRustError::InvalidShape(format!(
            "GEMM rhs slice too short: expected >= {expected_b}, got {}",
            b.len()
        )));
    }
    if c.len() < expected_c {
        return Err(AlRustError::InvalidShape(format!(
            "GEMM dst slice too short: expected >= {expected_c}, got {}",
            c.len()
        )));
    }

    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        if !accumulate {
            c[..expected_c].fill(T::zero_val());
        }
        return Ok(());
    }

    let a_slice = &a[..expected_a];
    let b_slice = &b[..expected_b];
    let c_slice = &mut c[..expected_c];

    match backend {
        GemmBackend::Auto | GemmBackend::Faer => {
            let lhs: MatRef<'_, T> = if trans_a {
                MatRef::from_row_major_slice(a_slice, k, m).transpose()
            } else {
                MatRef::from_row_major_slice(a_slice, m, k)
            };
            let rhs: MatRef<'_, T> = if trans_b {
                MatRef::from_row_major_slice(b_slice, n, k).transpose()
            } else {
                MatRef::from_row_major_slice(b_slice, k, n)
            };
            let dst = MatMut::from_row_major_slice_mut(c_slice, m, n);
            let accum = if accumulate {
                Accum::Add
            } else {
                Accum::Replace
            };
            let par = select_par(m, k, n, allow_parallel);
            matmul(dst, accum, lhs, rhs, T::one_val(), par);
        }
        GemmBackend::MatrixMultiply => {
            let (rsa, csa) = if trans_a {
                (1isize, m as isize)
            } else {
                (k as isize, 1isize)
            };
            let (rsb, csb) = if trans_b {
                (1isize, k as isize)
            } else {
                (n as isize, 1isize)
            };
            let beta = if accumulate {
                T::one_val()
            } else {
                T::zero_val()
            };
            T::mm_gemm(
                m,
                k,
                n,
                T::one_val(),
                a_slice,
                rsa,
                csa,
                b_slice,
                rsb,
                csb,
                beta,
                c_slice,
                n as isize,
                1,
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod sums_tests {
    use super::*;

    #[test]
    fn avx2_sums_equal_the_portable_ones() {
        if !crate::cells::use_avx2() {
            return;
        }
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 2.0
        };
        for len in [0usize, 1, 7, 8, 9, 31, 64, 257, 1000] {
            let a: Vec<f32> = (0..len).map(|_| next()).collect();
            let b: Vec<f32> = (0..len).map(|_| next()).collect();
            let k = 0.37f32;
            // SAFETY: `use_avx2` returned true above.
            let (fast, dot) =
                unsafe { (shifted_sums_f32_avx2(&a, k), dot_sums_f32_avx2(&a, &b, k)) };
            let (p1, p2) = shifted_sums_lanes(&a, k);
            let (q1, q2) = dot_sums_lanes(&a, &b, k);
            assert_eq!(
                (fast.0.to_bits(), fast.1.to_bits()),
                (p1.to_bits(), p2.to_bits()),
                "{len}"
            );
            assert_eq!(
                (dot.0.to_bits(), dot.1.to_bits()),
                (q1.to_bits(), q2.to_bits()),
                "{len}"
            );
        }
    }
}
