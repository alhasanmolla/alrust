// SPDX-License-Identifier: MIT OR Apache-2.0
//! Element-wise recurrences over packed or dense sequences, forward and backward.
//!
//! * [`linear_scan_forward`]: `h_t = a_t * h_{t-1} + b_t`. minGRU, minLSTM, QRNN (fo-pooling) and
//!   the RG-LRU of Griffin and Hawk are this scan, with gates computed by PyTorch.
//! * [`complex_scan_forward`]: the same with complex numbers, stored as (real, imaginary) pairs, for
//!   the Linear Recurrent Unit (LRU).
//! * [`complex_scan_columns_forward`]: the same with one complex `a` per column, constant over
//!   time, as in the LRU, so `a` is not repeated for every step.
//!
//! Fused cells that compute their gates inside the loop are in [`crate::cells`].
//!
//! # Layout
//! Rows are time-major, as in PyTorch's `PackedSequence`: step `t` holds `batch_sizes[t]` rows, and
//! row `b` of step `t` continues row `b` of step `t - 1`. A dense `(T, B, H)` batch is the case where
//! every step holds `B` rows. Each row has `width` values, so step `t` covers the values
//! `offset_t * width .. (offset_t + batch_sizes[t]) * width`, and value `l` of that range always
//! belongs to the same sequence and column. These "lanes" are independent: threads take disjoint
//! ranges of lanes and run them through all steps, so results do not depend on the thread count.
//!
//! Final states (`h_n`, `c_n`) and initial states (`h_0`, `c_0`) are `(batch_sizes[0], width)`.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// Values per thread below which more threads do not pay off.
#[cfg(feature = "rayon")]
const WORK_PER_THREAD: usize = 1 << 16;
/// Fewest lanes per thread.
#[cfg(feature = "rayon")]
const MIN_LANES: usize = 64;

/// Steps, offsets and width of a packed or dense batch.
#[derive(Debug, Clone)]
pub struct Lanes {
    batch_sizes: Vec<usize>,
    offsets: Vec<usize>,
    width: usize,
    tokens: usize,
}

impl Lanes {
    /// Checks that `batch_sizes` is positive and does not increase.
    pub fn new(batch_sizes: &[usize], width: usize) -> Result<Self> {
        if batch_sizes.contains(&0) || batch_sizes.windows(2).any(|w| w[0] < w[1]) {
            return Err(AlRustError::InvalidArgument(
                "batch_sizes must be positive and must not increase".into(),
            ));
        }
        let mut offsets = Vec::with_capacity(batch_sizes.len());
        let mut tokens = 0usize;
        for &size in batch_sizes {
            offsets.push(tokens);
            tokens = tokens
                .checked_add(size)
                .ok_or_else(|| AlRustError::InvalidShape("too many tokens".into()))?;
        }
        tokens
            .checked_mul(width.max(1) * 3)
            .ok_or_else(|| AlRustError::InvalidShape("too many values".into()))?;
        Ok(Self {
            batch_sizes: batch_sizes.to_vec(),
            offsets,
            width,
            tokens,
        })
    }

    /// The same steps for a dense batch of `steps` x `batch` rows.
    pub fn dense(steps: usize, batch: usize, width: usize) -> Result<Self> {
        if steps > 0 && batch == 0 {
            return Err(AlRustError::InvalidArgument(
                "batch must be positive".into(),
            ));
        }
        Self::new(&vec![batch; steps], width)
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Values per row.
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn steps(&self) -> usize {
        self.batch_sizes.len()
    }

    /// First row of step `t`.
    #[inline]
    pub(crate) fn offset(&self, t: usize) -> usize {
        self.offsets[t]
    }

    /// Sequences, the rows of the first step.
    pub fn batch(&self) -> usize {
        self.batch_sizes.first().copied().unwrap_or(0)
    }

    /// Values of one row-major `(tokens, width * mult)` tensor.
    fn values(&self, mult: usize) -> usize {
        self.tokens * self.width * mult
    }

    /// Values of a state, `(batch, width)`.
    fn state(&self) -> usize {
        self.batch() * self.width
    }

    /// Active lanes at step `t`; 0 past the end.
    #[inline]
    pub(crate) fn active(&self, t: usize) -> usize {
        self.batch_sizes.get(t).map_or(0, |&b| b * self.width)
    }

    fn check(&self, name: &str, len: usize, want: usize) -> Result<()> {
        if len == want {
            Ok(())
        } else {
            Err(AlRustError::InvalidShape(format!(
                "{name} has {len} values, expected {want}"
            )))
        }
    }
}

/// True if the kernels may use more than one thread for this batch.
pub fn scan_may_parallelize(tokens: usize, width: usize) -> bool {
    #[cfg(feature = "rayon")]
    {
        tokens.saturating_mul(width) >= 2 * WORK_PER_THREAD && rayon::current_num_threads() > 1
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (tokens, width);
        false
    }
}

/// A mutable buffer that threads write to at disjoint indices.
#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(*mut T, usize);

// SAFETY: `Shared` is only built in this module, from a `&mut [T]` that outlives every use, and every
// thread writes only the indices of its own lanes (see the module documentation).
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub(crate) fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr(), slice.len())
    }

    /// # Safety
    /// No other thread may read or write index `i` while this call runs.
    #[inline(always)]
    pub(crate) unsafe fn set(&self, i: usize, v: T) {
        assert!(i < self.1, "index out of range");
        // SAFETY: in bounds (checked); exclusive by the caller's promise.
        unsafe { self.0.add(i).write(v) }
    }

    /// `len` values from `start`.
    ///
    /// # Safety
    /// No other thread may use these indices while the slice lives.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        assert!(
            start <= self.1 && len <= self.1 - start,
            "range out of bounds"
        );
        // SAFETY: in bounds (checked); exclusive by the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// Run `f(first_lane, end_lane)` on disjoint lane ranges that together cover `0..lanes`.
pub(crate) fn for_lane_ranges<F: Fn(usize, usize) + Sync>(lanes: usize, work: usize, f: F) {
    #[cfg(feature = "rayon")]
    {
        let threads = rayon::current_num_threads();
        let parts = (work / WORK_PER_THREAD).min(lanes / MIN_LANES).min(threads);
        if parts > 1 {
            // Multiples of 16 keep each range on whole cache lines for f32.
            let chunk = lanes.div_ceil(parts).next_multiple_of(16);
            (0..lanes.div_ceil(chunk)).into_par_iter().for_each(|k| {
                f(k * chunk, ((k + 1) * chunk).min(lanes));
            });
            return;
        }
    }
    let _ = work;
    f(0, lanes);
}

// ---------------------------------------------------------------------------------------------
// Linear scan
// ---------------------------------------------------------------------------------------------

/// `h_t = a_t * h_{t-1} + b_t` for every lane. `a`, `b` and `h` are `(tokens, width)`.
pub fn linear_scan_forward<T: KernelFloat>(
    lanes: &Lanes,
    a: &[T],
    b: &[T],
    h_0: &[T],
    h: &mut [T],
    h_n: &mut [T],
) -> Result<()> {
    let (n, s) = (lanes.values(1), lanes.state());
    lanes.check("a", a.len(), n)?;
    lanes.check("b", b.len(), n)?;
    lanes.check("h", h.len(), n)?;
    lanes.check("h_0", h_0.len(), s)?;
    lanes.check("h_n", h_n.len(), s)?;
    let (out, last) = (Shared::new(h), Shared::new(h_n));
    let w = lanes.width;
    for_lane_ranges(s, n, |lo, hi| {
        let mut state = h_0[lo..hi].to_vec();
        for t in 0..lanes.batch_sizes.len() {
            let end = lanes.active(t).min(hi);
            if end <= lo {
                break;
            }
            let base = lanes.offsets[t] * w;
            let (a, b) = (&a[base + lo..base + end], &b[base + lo..base + end]);
            // SAFETY: lanes `lo..end` of this step belong to this range only.
            let dst = unsafe { out.slice(base + lo, end - lo) };
            for (((v, d), &a), &b) in state.iter_mut().zip(dst).zip(a).zip(b) {
                *v = a * *v + b;
                *d = *v;
            }
            let next = lanes.active(t + 1);
            for l in next.max(lo)..end {
                // SAFETY: as above; the sequence of lane `l` ends at step `t`.
                unsafe { last.set(l, state[l - lo]) };
            }
        }
    });
    Ok(())
}

/// Gradients of [`linear_scan_forward`] from those of `h` and `h_n`.
#[allow(clippy::too_many_arguments)]
pub fn linear_scan_backward<T: KernelFloat>(
    lanes: &Lanes,
    a: &[T],
    h_0: &[T],
    h: &[T],
    grad_h: &[T],
    grad_h_n: &[T],
    grad_a: &mut [T],
    grad_b: &mut [T],
    grad_h_0: &mut [T],
) -> Result<()> {
    let (n, s) = (lanes.values(1), lanes.state());
    for (name, len, want) in [
        ("a", a.len(), n),
        ("h", h.len(), n),
        ("grad_h", grad_h.len(), n),
        ("grad_a", grad_a.len(), n),
        ("grad_b", grad_b.len(), n),
        ("h_0", h_0.len(), s),
        ("grad_h_n", grad_h_n.len(), s),
        ("grad_h_0", grad_h_0.len(), s),
    ] {
        lanes.check(name, len, want)?;
    }
    let (ga, gb, g0) = (
        Shared::new(grad_a),
        Shared::new(grad_b),
        Shared::new(grad_h_0),
    );
    let w = lanes.width;
    for_lane_ranges(s, n, |lo, hi| {
        let mut carry = vec![T::zero_val(); hi - lo];
        for t in (0..lanes.batch_sizes.len()).rev() {
            let end = lanes.active(t).min(hi);
            if end <= lo {
                continue;
            }
            let next = lanes.active(t + 1);
            let base = lanes.offsets[t] * w;
            let prev = if t == 0 {
                &h_0[lo..end]
            } else {
                let p = lanes.offsets[t - 1] * w;
                &h[p + lo..p + end]
            };
            // Lanes whose sequence ends at this step take the gradient of `h_n` instead of `carry`.
            let split = next.clamp(lo, end);
            carry[split - lo..end - lo].copy_from_slice(&grad_h_n[split..end]);
            let len = end - lo;
            // SAFETY: lanes `lo..end` of this step belong to this range only.
            let (gb, ga) = unsafe { (gb.slice(base + lo, len), ga.slice(base + lo, len)) };
            let (a, gh) = (&a[base + lo..base + end], &grad_h[base + lo..base + end]);
            for (k, c) in carry[..len].iter_mut().enumerate() {
                let g = gh[k] + *c;
                gb[k] = g;
                ga[k] = g * prev[k];
                *c = a[k] * g;
            }
        }
        for (k, &c) in carry.iter().enumerate() {
            // SAFETY: as above.
            unsafe { g0.set(lo + k, c) };
        }
    });
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Complex linear scan: lanes are (real, imaginary) pairs, `width` counts real values
// ---------------------------------------------------------------------------------------------

fn check_even(lanes: &Lanes) -> Result<()> {
    if lanes.width % 2 == 0 {
        Ok(())
    } else {
        Err(AlRustError::InvalidShape(
            "complex values need an even number of real values per row".into(),
        ))
    }
}

/// [`linear_scan_forward`] for complex `a`, `b` and `h`, stored as interleaved (re, im) pairs.
pub fn complex_scan_forward<T: KernelFloat>(
    lanes: &Lanes,
    a: &[T],
    b: &[T],
    h_0: &[T],
    h: &mut [T],
    h_n: &mut [T],
) -> Result<()> {
    check_even(lanes)?;
    let (n, s) = (lanes.values(1), lanes.state());
    for (name, len, want) in [
        ("a", a.len(), n),
        ("b", b.len(), n),
        ("h", h.len(), n),
        ("h_0", h_0.len(), s),
        ("h_n", h_n.len(), s),
    ] {
        lanes.check(name, len, want)?;
    }
    let (out, last) = (Shared::new(h), Shared::new(h_n));
    let w = lanes.width;
    for_lane_ranges(s / 2, n, |lo, hi| {
        let (lo, hi) = (2 * lo, 2 * hi);
        let mut state = h_0[lo..hi].to_vec();
        for t in 0..lanes.batch_sizes.len() {
            let end = lanes.active(t).min(hi);
            if end <= lo {
                break;
            }
            let base = lanes.offsets[t] * w;
            for p in (lo..end).step_by(2) {
                let k = p - lo;
                let (ar, ai) = (a[base + p], a[base + p + 1]);
                let (hr, hi_) = (state[k], state[k + 1]);
                let re = ar * hr - ai * hi_ + b[base + p];
                let im = ar * hi_ + ai * hr + b[base + p + 1];
                state[k] = re;
                state[k + 1] = im;
                // SAFETY: values `p` and `p + 1` belong to this range only.
                unsafe {
                    out.set(base + p, re);
                    out.set(base + p + 1, im);
                }
            }
            for l in lanes.active(t + 1).max(lo)..end {
                // SAFETY: as above.
                unsafe { last.set(l, state[l - lo]) };
            }
        }
    });
    Ok(())
}

/// Gradients of [`complex_scan_forward`]. For a real loss these are the gradients with respect to
/// the real and imaginary parts, which is also what PyTorch uses for complex tensors.
#[allow(clippy::too_many_arguments)]
pub fn complex_scan_backward<T: KernelFloat>(
    lanes: &Lanes,
    a: &[T],
    h_0: &[T],
    h: &[T],
    grad_h: &[T],
    grad_h_n: &[T],
    grad_a: &mut [T],
    grad_b: &mut [T],
    grad_h_0: &mut [T],
) -> Result<()> {
    check_even(lanes)?;
    let (n, s) = (lanes.values(1), lanes.state());
    for (name, len, want) in [
        ("a", a.len(), n),
        ("h", h.len(), n),
        ("grad_h", grad_h.len(), n),
        ("grad_a", grad_a.len(), n),
        ("grad_b", grad_b.len(), n),
        ("h_0", h_0.len(), s),
        ("grad_h_n", grad_h_n.len(), s),
        ("grad_h_0", grad_h_0.len(), s),
    ] {
        lanes.check(name, len, want)?;
    }
    let (ga, gb, g0) = (
        Shared::new(grad_a),
        Shared::new(grad_b),
        Shared::new(grad_h_0),
    );
    let w = lanes.width;
    for_lane_ranges(s / 2, n, |lo, hi| {
        let (lo, hi) = (2 * lo, 2 * hi);
        let mut carry = vec![T::zero_val(); hi - lo];
        for t in (0..lanes.batch_sizes.len()).rev() {
            let end = lanes.active(t).min(hi);
            if end <= lo {
                continue;
            }
            let next = lanes.active(t + 1);
            let base = lanes.offsets[t] * w;
            let prev = if t == 0 {
                &h_0[lo..end]
            } else {
                let q = lanes.offsets[t - 1] * w;
                &h[q + lo..q + end]
            };
            for p in (lo..end).step_by(2) {
                let k = p - lo;
                let (cr, ci) = if p >= next {
                    (grad_h_n[p], grad_h_n[p + 1])
                } else {
                    (carry[k], carry[k + 1])
                };
                let (gr, gi) = (grad_h[base + p] + cr, grad_h[base + p + 1] + ci);
                let (pr, pi) = (prev[k], prev[k + 1]);
                let (ar, ai) = (a[base + p], a[base + p + 1]);
                // SAFETY: values `p` and `p + 1` belong to this range only.
                unsafe {
                    gb.set(base + p, gr);
                    gb.set(base + p + 1, gi);
                    // g * conj(h_{t-1})
                    ga.set(base + p, gr * pr + gi * pi);
                    ga.set(base + p + 1, gi * pr - gr * pi);
                }
                // g * conj(a_t)
                carry[k] = gr * ar + gi * ai;
                carry[k + 1] = gi * ar - gr * ai;
            }
        }
        for (k, &c) in carry.iter().enumerate() {
            // SAFETY: as above.
            unsafe { g0.set(lo + k, c) };
        }
    });
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Complex scan with one `a` per column
// ---------------------------------------------------------------------------------------------

/// [`complex_scan_forward`] with `a` given once per column (`width` real values), the same for every
/// step and sequence.
pub fn complex_scan_columns_forward<T: KernelFloat>(
    lanes: &Lanes,
    a: &[T],
    b: &[T],
    h_0: &[T],
    h: &mut [T],
    h_n: &mut [T],
) -> Result<()> {
    check_even(lanes)?;
    let (n, s, w) = (lanes.values(1), lanes.state(), lanes.width);
    for (name, len, want) in [
        ("a", a.len(), w),
        ("b", b.len(), n),
        ("h", h.len(), n),
        ("h_0", h_0.len(), s),
        ("h_n", h_n.len(), s),
    ] {
        lanes.check(name, len, want)?;
    }
    let (out, last) = (Shared::new(h), Shared::new(h_n));
    for_lane_ranges(s / 2, n, |lo, hi| {
        let (lo, hi) = (2 * lo, 2 * hi);
        let mut state = h_0[lo..hi].to_vec();
        for t in 0..lanes.batch_sizes.len() {
            let end = lanes.active(t).min(hi);
            if end <= lo {
                break;
            }
            let base = lanes.offsets[t] * w;
            for p in (lo..end).step_by(2) {
                let (k, j) = (p - lo, p % w);
                let (ar, ai) = (a[j], a[j + 1]);
                let (hr, hi_) = (state[k], state[k + 1]);
                let re = ar * hr - ai * hi_ + b[base + p];
                let im = ar * hi_ + ai * hr + b[base + p + 1];
                state[k] = re;
                state[k + 1] = im;
                // SAFETY: values `p` and `p + 1` belong to this range only.
                unsafe {
                    out.set(base + p, re);
                    out.set(base + p + 1, im);
                }
            }
            for l in lanes.active(t + 1).max(lo)..end {
                // SAFETY: as above.
                unsafe { last.set(l, state[l - lo]) };
            }
        }
    });
    Ok(())
}

/// Gradients of [`complex_scan_columns_forward`]. `grad_a` gets one value per lane of a state,
/// summed over the steps; the caller adds the rows of all sequences. `grad_b` is the gradient of
/// every `h`, so the caller can use `grad_h` itself if it does not need a copy: here it is written.
#[allow(clippy::too_many_arguments)]
pub fn complex_scan_columns_backward<T: KernelFloat>(
    lanes: &Lanes,
    a: &[T],
    h_0: &[T],
    h: &[T],
    grad_h: &[T],
    grad_h_n: &[T],
    grad_a: &mut [T],
    grad_b: &mut [T],
    grad_h_0: &mut [T],
) -> Result<()> {
    check_even(lanes)?;
    let (n, s, w) = (lanes.values(1), lanes.state(), lanes.width);
    for (name, len, want) in [
        ("a", a.len(), w),
        ("h", h.len(), n),
        ("grad_h", grad_h.len(), n),
        ("grad_b", grad_b.len(), n),
        ("h_0", h_0.len(), s),
        ("grad_h_n", grad_h_n.len(), s),
        ("grad_a", grad_a.len(), s),
        ("grad_h_0", grad_h_0.len(), s),
    ] {
        lanes.check(name, len, want)?;
    }
    let (ga, gb, g0) = (
        Shared::new(grad_a),
        Shared::new(grad_b),
        Shared::new(grad_h_0),
    );
    for_lane_ranges(s / 2, n, |lo, hi| {
        let (lo, hi) = (2 * lo, 2 * hi);
        let mut carry = vec![T::zero_val(); hi - lo];
        let mut acc = vec![T::zero_val(); hi - lo];
        for t in (0..lanes.batch_sizes.len()).rev() {
            let end = lanes.active(t).min(hi);
            if end <= lo {
                continue;
            }
            let next = lanes.active(t + 1);
            let base = lanes.offsets[t] * w;
            let prev = if t == 0 {
                &h_0[lo..end]
            } else {
                let q = lanes.offsets[t - 1] * w;
                &h[q + lo..q + end]
            };
            for p in (lo..end).step_by(2) {
                let (k, j) = (p - lo, p % w);
                let (cr, ci) = if p >= next {
                    (grad_h_n[p], grad_h_n[p + 1])
                } else {
                    (carry[k], carry[k + 1])
                };
                let (gr, gi) = (grad_h[base + p] + cr, grad_h[base + p + 1] + ci);
                let (pr, pi) = (prev[k], prev[k + 1]);
                let (ar, ai) = (a[j], a[j + 1]);
                // SAFETY: values `p` and `p + 1` belong to this range only.
                unsafe {
                    gb.set(base + p, gr);
                    gb.set(base + p + 1, gi);
                }
                acc[k] += gr * pr + gi * pi;
                acc[k + 1] += gi * pr - gr * pi;
                carry[k] = gr * ar + gi * ai;
                carry[k + 1] = gi * ar - gr * ai;
            }
        }
        for k in 0..hi - lo {
            // SAFETY: as above.
            unsafe {
                g0.set(lo + k, carry[k]);
                ga.set(lo + k, acc[k]);
            }
        }
    });
    Ok(())
}
