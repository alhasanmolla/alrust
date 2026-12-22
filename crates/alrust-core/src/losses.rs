// SPDX-License-Identifier: MIT OR Apache-2.0
//! Losses of section 2.13 (B2 backfill): the loss and its gradient, each in one pass.
//!
//! Four families:
//! * point-wise losses of two or three tensors of the same shape, summed and divided by a divisor
//!   that the caller chooses (`numel` for `mean`, the row count for KL's `batchmean`, 1 for `sum`);
//! * class losses over rows of logits with an integer target per row (cross-entropy with label
//!   smoothing, focal, NLL, multi-class margin);
//! * overlap losses per row (Tversky, with Dice and Jaccard as special cases);
//! * pair losses per row (cosine embedding, triplet margin with p = 2).
//!
//! Each formula, including ties at a kink (`clamp_min` passes the gradient at the threshold,
//! `maximum` splits it in two), follows PyTorch's definition, so results agree up to rounding.
//! Sums are taken in `f64` over chunks that depend on the shape only, so that the result does not
//! depend on the number of threads.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[cfg(feature = "rayon")]
use crate::cells::worth_threads;
use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

const CHUNK: usize = 1 << 13;
/// Rough operations per value of the class losses (an `exp` each), for [`worth_threads`].
#[cfg(feature = "rayon")]
const CLASS_COST: usize = 8;
const BCE_EPS: f64 = 1e-12;
const COS_EPS: f64 = 1e-12;
const LN_2PI: f64 = 1.837_877_066_409_345_5;

fn bad(msg: String) -> AlRustError {
    AlRustError::InvalidShape(msg)
}

/// Point-wise loss kinds. `p0` and `p1` are the parameters named in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointKind {
    /// `(a - b)^2`.
    Mse,
    /// `|a - b|`.
    L1,
    /// Smooth L1 with `beta = p0`.
    SmoothL1,
    /// Huber with `delta = p0`.
    Huber,
    /// Binary cross-entropy of probabilities `a` and targets `b`, logs clamped at -100.
    Bce,
    /// Binary cross-entropy of logits `a` (also the multi-label soft margin loss).
    BceLogits,
    /// Pinball loss with quantile `q = p0` of prediction `a` and target `b`.
    Quantile,
    /// KL divergence `b (log b - a)` of log-probabilities `a`; `p0 = 1` if `b` holds log-probabilities.
    Kl,
    /// Poisson NLL; `p0 = 1` for log input, `p1` = eps for the other case. Stirling term not included.
    PoissonNll,
    /// Hinge embedding loss of `a` with labels `b` (1 or -1), margin `p0`.
    HingeEmbedding,
    /// Margin ranking loss of `a`, `b` with labels `c`, margin `p0`.
    MarginRanking,
    /// Gaussian NLL of `a`, target `b`, variance `c` clamped at `p1`; `p0 = 1` adds `log(2 pi) / 2`.
    GaussianNll,
    /// Sigmoid focal loss of logits `a` and targets `b`, `alpha = p0` (none if negative), `gamma = p1`.
    SigmoidFocal,
}

impl PointKind {
    /// Parses the names used by the Python layer.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "mse" => Self::Mse,
            "l1" => Self::L1,
            "smooth_l1" => Self::SmoothL1,
            "huber" => Self::Huber,
            "bce" => Self::Bce,
            "bce_logits" => Self::BceLogits,
            "quantile" => Self::Quantile,
            "kl" => Self::Kl,
            "poisson_nll" => Self::PoissonNll,
            "hinge_embedding" => Self::HingeEmbedding,
            "margin_ranking" => Self::MarginRanking,
            "gaussian_nll" => Self::GaussianNll,
            "sigmoid_focal" => Self::SigmoidFocal,
            _ => return None,
        })
    }

    /// Number of tensors the loss takes.
    /// Rough operations per value, for [`worth_threads`]: 1 for the polynomial kinds, 8 for
    /// those built on `exp`, `ln` or a division.
    pub fn cost(self) -> usize {
        match self {
            Self::Mse
            | Self::L1
            | Self::SmoothL1
            | Self::Huber
            | Self::Quantile
            | Self::HingeEmbedding
            | Self::MarginRanking => 1,
            _ => 8,
        }
    }

    pub fn inputs(self) -> usize {
        match self {
            Self::MarginRanking | Self::GaussianNll => 3,
            _ => 2,
        }
    }
}

/// Every element's value in the input's own float type, so that the loops vectorize (`f32` uses
/// the polynomial `exp` and `ln`; `f64` the standard library's).
#[inline(always)]
fn sel<T: KernelFloat>(c: bool, a: T, b: T) -> T {
    if c { a } else { b }
}

#[inline(always)]
fn sign_t<T: KernelFloat>(v: T) -> T {
    let z = T::zero_val();
    // 0 at 0, NaN stays NaN
    sel(v > z, T::one_val(), sel(v < z, -T::one_val(), v * z))
}

#[inline(always)]
fn sigmoid_t<T: KernelFloat>(x: T) -> T {
    // exp of a non-positive number only: no overflow
    let e = (-x.abs_val()).exp_fast();
    let r = T::one_val() / (T::one_val() + e);
    sel(x >= T::zero_val(), r, e * r)
}

/// `max(x, 0) - x y + ln(1 + exp(-|x|))`, PyTorch's stable form.
#[inline(always)]
fn bce_logits_t<T: KernelFloat>(x: T, y: T) -> T {
    let z = T::zero_val();
    sel(x > z, x, z) - x * y + x.ln1p_exp_neg_abs()
}

/// `p^e` with the common exponents done by multiplication (vectorizes).
#[inline(always)]
fn pow_t<T: KernelFloat>(p: T, e: T) -> T {
    if e == T::from_f64(2.0) {
        p * p
    } else if e == T::one_val() {
        p
    } else if e == T::zero_val() {
        T::one_val()
    } else {
        p.powf_val(e)
    }
}

/// Loss value of one element.
#[inline(always)]
fn point<T: KernelFloat>(kind: PointKind, p0: T, p1: T, a: T, b: T, c: T) -> T {
    let z = T::zero_val();
    let one = T::one_val();
    let half = T::from_f64(0.5);
    match kind {
        PointKind::Mse => (a - b) * (a - b),
        PointKind::L1 => (a - b).abs_val(),
        PointKind::SmoothL1 => {
            let d = (a - b).abs_val();
            sel(d < p0, half * d * d / p0, d - half * p0)
        }
        PointKind::Huber => {
            let d = (a - b).abs_val();
            sel(d < p0, half * d * d, p0 * (d - half * p0))
        }
        PointKind::Bce => {
            let lo = T::from_f64(-100.0);
            let la = a.ln_fast();
            let lb = (one - a).ln_fast();
            // PyTorch clamps each log at -100 (NaN stays NaN)
            let la = sel(la < lo, lo, la);
            let lb = sel(lb < lo, lo, lb);
            -(b * la + (one - b) * lb)
        }
        PointKind::BceLogits => bce_logits_t(a, b),
        PointKind::Quantile => {
            let d = b - a;
            let (u, v) = (p0 * d, (p0 - one) * d);
            sel(u > v, u, v)
        }
        PointKind::Kl => {
            if p0 != z {
                b.exp_fast() * (b - a)
            } else {
                // xlogy(b, b) - b a, with xlogy(0, 0) = 0
                sel(b == z, z, b * b.ln_fast()) - b * a
            }
        }
        PointKind::PoissonNll => {
            if p0 != z {
                a.exp_fast() - b * a
            } else {
                a - b * (a + p1).ln_fast()
            }
        }
        PointKind::HingeEmbedding => {
            let m = p0 - a;
            sel(b != one, sel(m > z, m, z), z) + sel(b != -one, a, z)
        }
        PointKind::MarginRanking => {
            let v = -c * (a - b) + p0;
            sel(v > z, v, z)
        }
        PointKind::GaussianNll => {
            let var = sel(c < p1, p1, c);
            let v = half * (var.ln_fast() + (a - b) * (a - b) / var);
            if p0 != z {
                v + T::from_f64(0.5 * LN_2PI)
            } else {
                v
            }
        }
        PointKind::SigmoidFocal => {
            let p = sigmoid_t(a);
            let ce = bce_logits_t(a, b);
            let pt = p * b + (one - p) * (one - b);
            let v = ce * pow_t(one - pt, p1);
            if p0 >= z {
                v * (p0 * b + (one - p0) * (one - b))
            } else {
                v
            }
        }
    }
}

/// Gradients of one element with respect to `a`, `b` and `c`.
#[inline(always)]
fn point_grad<T: KernelFloat>(kind: PointKind, p0: T, p1: T, a: T, b: T, c: T) -> (T, T, T) {
    let z = T::zero_val();
    let one = T::one_val();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    match kind {
        PointKind::Mse => (two * (a - b), two * (b - a), z),
        PointKind::L1 => {
            let s = sign_t(a - b);
            (s, -s, z)
        }
        PointKind::SmoothL1 => {
            let d = a - b;
            let v = sel(d < -p0, -one, sel(d > p0, one, d / p0));
            (v, -v, z)
        }
        PointKind::Huber => {
            let d = a - b;
            let v = sel(d < -p0, -p0, sel(d > p0, p0, d));
            (v, -v, z)
        }
        PointKind::Bce => {
            let den = (one - a) * a;
            let eps = T::from_f64(BCE_EPS);
            ((a - b) / sel(den < eps, eps, den), z, z)
        }
        PointKind::BceLogits => (sigmoid_t(a) - b, z, z),
        PointKind::Quantile => {
            let d = b - a;
            let (u, v) = (p0 * d, (p0 - one) * d);
            // a tie splits the gradient, as torch.maximum does
            let g = sel(u > v, -p0, sel(v > u, one - p0, half * (one - two * p0)));
            (g, -g, z)
        }
        PointKind::Kl => {
            if p0 != z {
                (-b.exp_fast(), z, z)
            } else {
                (-b, z, z)
            }
        }
        PointKind::PoissonNll => {
            if p0 != z {
                (a.exp_fast() - b, z, z)
            } else {
                (one - b / (a + p1), z, z)
            }
        }
        PointKind::HingeEmbedding => {
            let g = sel(b != one && p0 - a >= z, -one, z) + sel(b != -one, one, z);
            (g, z, z)
        }
        PointKind::MarginRanking => {
            let on = -c * (a - b) + p0 >= z;
            (sel(on, -c, z), sel(on, c, z), z)
        }
        PointKind::GaussianNll => {
            let var = sel(c < p1, p1, c);
            let d = a - b;
            (d / var, -d / var, half * (one / var - d * d / (var * var)))
        }
        PointKind::SigmoidFocal => {
            let p = sigmoid_t(a);
            let ce = bce_logits_t(a, b);
            let pt = p * b + (one - p) * (one - b);
            let q = one - pt;
            let mut g = (p - b) * pow_t(q, p1);
            if p1 != z {
                g -= ce * p1 * pow_t(q, p1 - one) * (two * b - one) * p * (one - p);
            }
            if p0 >= z {
                g *= p0 * b + (one - p0) * (one - b);
            }
            (g, z, z)
        }
    }
}

/// Calls `$body!(KIND)` with each kind as a constant, so that the branch on the kind is outside
/// the loop and each loop is compiled for one kind.
macro_rules! each_kind {
    ($kind:expr, $body:ident) => {
        match $kind {
            PointKind::Mse => $body!(PointKind::Mse),
            PointKind::L1 => $body!(PointKind::L1),
            PointKind::SmoothL1 => $body!(PointKind::SmoothL1),
            PointKind::Huber => $body!(PointKind::Huber),
            PointKind::Bce => $body!(PointKind::Bce),
            PointKind::BceLogits => $body!(PointKind::BceLogits),
            PointKind::Quantile => $body!(PointKind::Quantile),
            PointKind::Kl => $body!(PointKind::Kl),
            PointKind::PoissonNll => $body!(PointKind::PoissonNll),
            PointKind::HingeEmbedding => $body!(PointKind::HingeEmbedding),
            PointKind::MarginRanking => $body!(PointKind::MarginRanking),
            PointKind::GaussianNll => $body!(PointKind::GaussianNll),
            PointKind::SigmoidFocal => $body!(PointKind::SigmoidFocal),
        }
    };
}

/// Sum of one chunk's losses: 8 lanes in `T`. `c` is `a` for two-input kinds.
#[inline(always)]
fn chunk_sum<T: KernelFloat>(kind: PointKind, p0: T, p1: T, a: &[T], b: &[T], c: &[T]) -> f64 {
    macro_rules! body {
        ($k:expr) => {{
            let mut acc = [T::zero_val(); 8];
            let n8 = a.len() / 8 * 8;
            for ((ca, cb), cc) in a[..n8]
                .chunks_exact(8)
                .zip(b[..n8].chunks_exact(8))
                .zip(c[..n8].chunks_exact(8))
            {
                for (((s, &va), &vb), &vc) in acc.iter_mut().zip(ca).zip(cb).zip(cc) {
                    *s += point($k, p0, p1, va, vb, vc);
                }
            }
            let mut s =
                (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
            for i in n8..a.len() {
                s += point($k, p0, p1, a[i], b[i], c[i]);
            }
            s.to_f64()
        }};
    }
    each_kind!(kind, body)
}

/// One chunk's gradients times `scale`; `which` = 0, 1, 2 picks the input.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn chunk_grad<T: KernelFloat>(
    kind: PointKind,
    which: usize,
    p0: T,
    p1: T,
    scale: T,
    a: &[T],
    b: &[T],
    c: &[T],
    out: &mut [T],
) {
    macro_rules! body {
        ($k:expr) => {{
            for (((o, &va), &vb), &vc) in out.iter_mut().zip(a).zip(b).zip(c) {
                let g = point_grad($k, p0, p1, va, vb, vc);
                *o = scale
                    * if which == 0 {
                        g.0
                    } else if which == 1 {
                        g.1
                    } else {
                        g.2
                    };
            }
        }};
    }
    each_kind!(kind, body)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn chunk_sum_avx2<T: KernelFloat>(
    kind: PointKind,
    p0: T,
    p1: T,
    a: &[T],
    b: &[T],
    c: &[T],
) -> f64 {
    chunk_sum(kind, p0, p1, a, b, c)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn chunk_grad_avx2<T: KernelFloat>(
    kind: PointKind,
    which: usize,
    p0: T,
    p1: T,
    scale: T,
    a: &[T],
    b: &[T],
    c: &[T],
    out: &mut [T],
) {
    chunk_grad(kind, which, p0, p1, scale, a, b, c, out);
}

fn sum_any<T: KernelFloat>(kind: PointKind, p0: T, p1: T, a: &[T], b: &[T], c: &[T]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        return unsafe { chunk_sum_avx2(kind, p0, p1, a, b, c) };
    }
    chunk_sum(kind, p0, p1, a, b, c)
}

#[allow(clippy::too_many_arguments)]
fn grad_any<T: KernelFloat>(
    kind: PointKind,
    which: usize,
    p0: T,
    p1: T,
    scale: T,
    a: &[T],
    b: &[T],
    c: &[T],
    out: &mut [T],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { chunk_grad_avx2(kind, which, p0, p1, scale, a, b, c, out) };
        return;
    }
    chunk_grad(kind, which, p0, p1, scale, a, b, c, out);
}

fn check_point<T>(kind: PointKind, a: &[T], b: &[T], c: &[T]) -> Result<()> {
    if b.len() != a.len() || (kind.inputs() == 3 && c.len() != a.len()) {
        return Err(bad(
            "the inputs of a point-wise loss must have the same size".into(),
        ));
    }
    Ok(())
}

/// `sum over elements of loss(a, b, c) / divisor`. Chunks of `CHUNK` values are summed in `T`
/// and added in `f64` in chunk order, so the result does not depend on the number of threads.
pub fn point_loss_forward<T: KernelFloat>(
    kind: PointKind,
    p0: f64,
    p1: f64,
    a: &[T],
    b: &[T],
    c: &[T],
    divisor: f64,
) -> Result<f64> {
    check_point(kind, a, b, c)?;
    let c = if kind.inputs() == 3 { c } else { a };
    let (q0, q1) = (T::from_f64(p0), T::from_f64(p1));
    let n = a.len();
    let part = |s: usize| {
        let e = (s + CHUNK).min(n);
        sum_any(kind, q0, q1, &a[s..e], &b[s..e], &c[s..e])
    };
    let starts: Vec<usize> = (0..n).step_by(CHUNK).collect();
    #[cfg(feature = "rayon")]
    let parts: Vec<f64> = if worth_threads(n, kind.cost()) {
        starts.par_iter().map(|&s| part(s)).collect()
    } else {
        starts.iter().map(|&s| part(s)).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let parts: Vec<f64> = starts.iter().map(|&s| part(s)).collect();
    Ok(parts.iter().sum::<f64>() / divisor)
}

/// Gradients of [`point_loss_forward`] times `scale` (the output gradient over the divisor).
/// `ga`, `gb`, `gc` are written when not empty.
#[allow(clippy::too_many_arguments)]
pub fn point_loss_backward<T: KernelFloat>(
    kind: PointKind,
    p0: f64,
    p1: f64,
    a: &[T],
    b: &[T],
    c: &[T],
    scale: f64,
    ga: &mut [T],
    gb: &mut [T],
    gc: &mut [T],
) -> Result<()> {
    check_point(kind, a, b, c)?;
    let n = a.len();
    for (name, len) in [("ga", ga.len()), ("gb", gb.len()), ("gc", gc.len())] {
        if len != 0 && len != n {
            return Err(bad(format!("{name} has {len} values, expected {n}")));
        }
    }
    let c = if kind.inputs() == 3 { c } else { a };
    let (q0, q1, sc) = (T::from_f64(p0), T::from_f64(p1), T::from_f64(scale));
    for (which, out) in [(0usize, ga), (1, gb), (2, gc)] {
        if out.is_empty() {
            continue;
        }
        #[cfg(feature = "rayon")]
        if worth_threads(n, kind.cost()) {
            out.par_chunks_mut(CHUNK).enumerate().for_each(|(k, o)| {
                let s = k * CHUNK;
                let e = s + o.len();
                grad_any(kind, which, q0, q1, sc, &a[s..e], &b[s..e], &c[s..e], o);
            });
            continue;
        }
        grad_any(kind, which, q0, q1, sc, a, b, c, out);
    }
    Ok(())
}

// ------------------------------------------------------------------- class losses over rows

/// Class losses over rows of logits with one integer target per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassKind {
    /// Cross-entropy with label smoothing `p0`.
    CrossEntropy,
    /// Softmax focal loss with `gamma = p0`.
    Focal,
    /// Negative log-likelihood of log-probabilities.
    Nll,
    /// Multi-class margin loss with `p = p0` (1 or 2) and margin `p1`.
    MultiMargin,
}

impl ClassKind {
    /// Parses the names used by the Python layer.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "cross_entropy" => Self::CrossEntropy,
            "focal" => Self::Focal,
            "nll" => Self::Nll,
            "multi_margin" => Self::MultiMargin,
            _ => return None,
        })
    }
}

#[inline(always)]
fn lanes_fold<T: KernelFloat>(a: [T; 8]) -> T {
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

#[inline(always)]
fn row_max_t<T: KernelFloat>(x: &[T]) -> T {
    let mut m = [T::from_f64(f64::NEG_INFINITY); 8];
    let c = x.chunks_exact(8);
    let tail = c.remainder();
    for ch in c {
        for (r, &v) in m.iter_mut().zip(ch) {
            *r = sel(v > *r, v, *r);
        }
    }
    let mut r = m[0];
    for &v in m[1..].iter().chain(tail) {
        r = sel(v > r, v, r);
    }
    r
}

/// `sum exp(x - m)` and `sum x`, 8 lanes in `T`.
#[inline(always)]
fn row_sums_t<T: KernelFloat>(x: &[T], m: T) -> (T, T) {
    let mut e = [T::zero_val(); 8];
    let mut s = [T::zero_val(); 8];
    let c = x.chunks_exact(8);
    let tail = c.remainder();
    // One loop for both sums. (Two sweeps, as in the norms, measured slower here: 54 against
    // 25 microseconds for a 64 x 256 cross-entropy gradient on the trial server.)
    for ch in c {
        for l in 0..8 {
            e[l] += (ch[l] - m).exp_fast();
            s[l] += ch[l];
        }
    }
    let (mut se, mut ss) = (lanes_fold(e), lanes_fold(s));
    for &v in tail {
        se += (v - m).exp_fast();
        ss += v;
    }
    (se, ss)
}

/// `log sum exp(x)` in `f64` from `T` sums (NaN in, NaN out).
#[inline(always)]
fn lse_and_sum<T: KernelFloat>(x: &[T]) -> (f64, f64) {
    let m = row_max_t(x);
    if m.to_f64() == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let (se, sx) = row_sums_t(x, m);
    (m.to_f64() + se.to_f64().ln(), sx.to_f64())
}

fn check_class<T>(rows: usize, width: usize, x: &[T], target: &[i64]) -> Result<()> {
    if x.len() != rows * width || target.len() != rows {
        return Err(bad(format!(
            "expected {rows} x {width} logits and {rows} targets"
        )));
    }
    if let Some(t) = target.iter().find(|&&t| t < 0 || t as usize >= width) {
        return Err(bad(format!(
            "target {t} is out of bounds for {width} classes"
        )));
    }
    Ok(())
}

/// `o = a * exp(x - l) - off` along a row.
#[inline(always)]
fn exp_row<T: KernelFloat>(o: &mut [T], x: &[T], l: T, a: T, off: T) {
    for (ov, &v) in o.iter_mut().zip(x) {
        *ov = a * (v - l).exp_fast() - off;
    }
}

/// One row's loss and, when `gx` is given, its gradient times `scale`.
#[inline(always)]
fn class_row<T: KernelFloat>(
    kind: ClassKind,
    p0: f64,
    p1: f64,
    x: &[T],
    t: usize,
    scale: f64,
    gx: Option<&mut [T]>,
) -> f64 {
    let w = x.len() as f64;
    match kind {
        ClassKind::CrossEntropy | ClassKind::Focal => {
            let (lse, sx) = lse_and_sum(x);
            let lpt = x[t].to_f64() - lse;
            let loss = if kind == ClassKind::CrossEntropy {
                (1.0 - p0) * (-lpt) + p0 * (lse - sx / w)
            } else {
                -(1.0 - lpt.exp()).powf(p0) * lpt
            };
            if let Some(gx) = gx {
                let l = T::from_f64(lse);
                if kind == ClassKind::CrossEntropy {
                    let (a, off) = (T::from_f64(scale), T::from_f64(scale * p0 / w));
                    exp_row(gx, x, l, a, off);
                    gx[t] -= T::from_f64(scale * (1.0 - p0));
                } else {
                    let p = lpt.exp();
                    let q = 1.0 - p;
                    let mut dl = -q.powf(p0);
                    if p0 != 0.0 {
                        dl += p0 * q.powf(p0 - 1.0) * p * lpt;
                    }
                    let a = T::from_f64(scale * dl);
                    exp_row(gx, x, l, -a, T::zero_val());
                    gx[t] += a;
                }
            }
            loss
        }
        ClassKind::Nll => {
            if let Some(gx) = gx {
                gx.iter_mut().for_each(|o| *o = T::zero_val());
                gx[t] = T::from_f64(-scale);
            }
            -x[t].to_f64()
        }
        ClassKind::MultiMargin => {
            let z0 = T::zero_val();
            let (xt, mg) = (x[t], T::from_f64(p1));
            let squared = p0 == 2.0;
            let mut acc = [z0; 8];
            let c = x.chunks_exact(8);
            let tail = c.remainder();
            for ch in c {
                for (a, &v) in acc.iter_mut().zip(ch) {
                    let z = mg - xt + v;
                    *a += sel(z > z0, if squared { z * z } else { z }, z0);
                }
            }
            let mut total = lanes_fold(acc);
            for &v in tail {
                let z = mg - xt + v;
                total += sel(z > z0, if squared { z * z } else { z }, z0);
            }
            // the target's own term is max(0, margin)^p: take it out
            let own = if p1 > 0.0 {
                if squared { p1 * p1 } else { p1 }
            } else {
                0.0
            };
            if let Some(gx) = gx {
                let a = T::from_f64(scale / w);
                let two = T::from_f64(2.0);
                let mut gt = 0.0f64;
                for (o, &v) in gx.iter_mut().zip(x) {
                    let z = mg - xt + v;
                    let d = sel(z > z0, if squared { two * z } else { T::one_val() }, z0);
                    *o = a * d;
                    gt += d.to_f64();
                }
                let dt = if p1 > 0.0 {
                    if squared { 2.0 * p1 } else { 1.0 }
                } else {
                    0.0
                };
                gx[t] = T::from_f64(-(scale / w) * (gt - dt));
            }
            (total.to_f64() - own) / w
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn class_rows<T: KernelFloat>(
    kind: ClassKind,
    p0: f64,
    p1: f64,
    width: usize,
    x: &[T],
    target: &[i64],
    scale: f64,
    gx: Option<&mut [T]>,
) -> f64 {
    match gx {
        None => x
            .chunks_exact(width)
            .zip(target)
            .map(|(r, &t)| class_row(kind, p0, p1, r, t as usize, 0.0, None))
            .sum(),
        Some(gx) => {
            for ((r, &t), o) in x
                .chunks_exact(width)
                .zip(target)
                .zip(gx.chunks_exact_mut(width))
            {
                class_row(kind, p0, p1, r, t as usize, scale, Some(o));
            }
            0.0
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn class_rows_avx2<T: KernelFloat>(
    kind: ClassKind,
    p0: f64,
    p1: f64,
    width: usize,
    x: &[T],
    target: &[i64],
    scale: f64,
    gx: Option<&mut [T]>,
) -> f64 {
    class_rows(kind, p0, p1, width, x, target, scale, gx)
}

#[allow(clippy::too_many_arguments)]
fn class_rows_any<T: KernelFloat>(
    kind: ClassKind,
    p0: f64,
    p1: f64,
    width: usize,
    x: &[T],
    target: &[i64],
    scale: f64,
    gx: Option<&mut [T]>,
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        return unsafe { class_rows_avx2(kind, p0, p1, width, x, target, scale, gx) };
    }
    class_rows(kind, p0, p1, width, x, target, scale, gx)
}

/// Rows per task: at least 8192 values, at most 64 tasks (depends on the shape only).
fn class_rows_per_task(rows: usize, width: usize) -> usize {
    rows.div_ceil(64)
        .max(8192usize.div_ceil(width.max(1)))
        .max(1)
}

/// Mean (or sum, `divisor = 1`) over rows of a class loss. Returns the loss.
#[allow(clippy::too_many_arguments)]
pub fn class_loss_forward<T: KernelFloat>(
    kind: ClassKind,
    p0: f64,
    p1: f64,
    rows: usize,
    width: usize,
    x: &[T],
    target: &[i64],
    divisor: f64,
) -> Result<f64> {
    check_class(rows, width, x, target)?;
    if width == 0 {
        return Err(bad("a class loss needs at least one class".into()));
    }
    let per = class_rows_per_task(rows, width);
    let part = |r0: usize| {
        let r1 = (r0 + per).min(rows);
        class_rows_any(
            kind,
            p0,
            p1,
            width,
            &x[r0 * width..r1 * width],
            &target[r0..r1],
            0.0,
            None,
        )
    };
    let starts: Vec<usize> = (0..rows).step_by(per).collect();
    #[cfg(feature = "rayon")]
    let parts: Vec<f64> = if starts.len() > 1 && worth_threads(rows * width, CLASS_COST) {
        starts.par_iter().map(|&s| part(s)).collect()
    } else {
        starts.iter().map(|&s| part(s)).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let parts: Vec<f64> = starts.iter().map(|&s| part(s)).collect();
    Ok(parts.iter().sum::<f64>() / divisor)
}

/// Gradient of [`class_loss_forward`] times `scale` (output gradient over the divisor).
#[allow(clippy::too_many_arguments)]
pub fn class_loss_backward<T: KernelFloat>(
    kind: ClassKind,
    p0: f64,
    p1: f64,
    rows: usize,
    width: usize,
    x: &[T],
    target: &[i64],
    scale: f64,
    gx: &mut [T],
) -> Result<()> {
    check_class(rows, width, x, target)?;
    if gx.len() != x.len() {
        return Err(bad("gx must have the size of x".into()));
    }
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let per = class_rows_per_task(rows, width);
    let body = |r0: usize, gxc: &mut [T]| {
        let r1 = r0 + gxc.len() / width;
        class_rows_any(
            kind,
            p0,
            p1,
            width,
            &x[r0 * width..r1 * width],
            &target[r0..r1],
            scale,
            Some(gxc),
        );
    };
    #[cfg(feature = "rayon")]
    if worth_threads(rows * width, CLASS_COST) {
        gx.par_chunks_mut(per * width)
            .enumerate()
            .for_each(|(k, c)| body(k * per, c));
        return Ok(());
    }
    for (k, c) in gx.chunks_mut(per * width).enumerate() {
        body(k * per, c);
    }
    Ok(())
}

// ------------------------------------------------------------------- overlap losses per row

/// Tversky loss of each row: `1 - (tp + eps) / (tp + alpha fp + beta fn + eps)`, soft counts.
#[allow(clippy::too_many_arguments)]
pub fn tversky_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    alpha: f64,
    beta: f64,
    eps: f64,
    p: &[T],
    t: &[T],
    loss: &mut [T],
) -> Result<()> {
    if p.len() != rows * width || t.len() != p.len() || loss.len() != rows {
        return Err(bad(format!(
            "expected {rows} x {width} values and {rows} losses"
        )));
    }
    if width == 0 {
        loss.iter_mut().for_each(|v| *v = T::zero_val());
        return Ok(());
    }
    let body = |pc: &[T], tc: &[T], lc: &mut [T]| {
        for ((pr, tr), l) in pc
            .chunks_exact(width)
            .zip(tc.chunks_exact(width))
            .zip(lc.iter_mut())
        {
            let (tp, sp, st) = sums(pr, tr);
            let den = tp + alpha * (sp - tp) + beta * (st - tp) + eps;
            *l = T::from_f64(1.0 - (tp + eps) / den);
        }
    };
    #[cfg(feature = "rayon")]
    if rows > 1 && worth_threads(p.len(), 2) {
        let per = rows.div_ceil(64).max(1);
        p.par_chunks(per * width)
            .zip(t.par_chunks(per * width))
            .zip(loss.par_chunks_mut(per))
            .for_each(|((a, b), c)| body(a, b, c));
        return Ok(());
    }
    body(p, t, loss);
    Ok(())
}

#[inline(always)]
fn sums<T: KernelFloat>(p: &[T], t: &[T]) -> (f64, f64, f64) {
    let (mut tp, mut sp, mut st) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in p.iter().zip(t) {
        let (a, b) = (a.to_f64(), b.to_f64());
        tp += a * b;
        sp += a;
        st += b;
    }
    (tp, sp, st)
}

/// Gradient of [`tversky_forward`] with respect to `p`, given the gradient `g` of each row's loss.
#[allow(clippy::too_many_arguments)]
pub fn tversky_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    alpha: f64,
    beta: f64,
    eps: f64,
    p: &[T],
    t: &[T],
    g: &[T],
    gp: &mut [T],
) -> Result<()> {
    if p.len() != rows * width || t.len() != p.len() || gp.len() != p.len() || g.len() != rows {
        return Err(bad(format!(
            "expected {rows} x {width} values and {rows} gradients"
        )));
    }
    if width == 0 {
        return Ok(());
    }
    let k = 1.0 - alpha - beta;
    let body = |pc: &[T], tc: &[T], gc: &[T], oc: &mut [T]| {
        let it = pc
            .chunks_exact(width)
            .zip(tc.chunks_exact(width))
            .zip(oc.chunks_exact_mut(width));
        for (((pr, tr), or), &gv) in it.zip(gc) {
            let (tp, sp, st) = sums(pr, tr);
            let num = tp + eps;
            let den = k * tp + alpha * sp + beta * st + eps;
            let gv = gv.to_f64();
            for (o, &tv) in or.iter_mut().zip(tr) {
                let tv = tv.to_f64();
                let d = -(tv * den - num * (k * tv + alpha)) / (den * den);
                *o = T::from_f64(gv * d);
            }
        }
    };
    #[cfg(feature = "rayon")]
    if rows > 1 && worth_threads(p.len(), 2) {
        let per = rows.div_ceil(64).max(1);
        p.par_chunks(per * width)
            .zip(t.par_chunks(per * width))
            .zip(g.par_chunks(per).zip(gp.par_chunks_mut(per * width)))
            .for_each(|((a, b), (c, d))| body(a, b, c, d));
        return Ok(());
    }
    body(p, t, g, gp);
    Ok(())
}

// ------------------------------------------------------------------- pair losses per row

/// Cosine embedding loss of each row of `x1`, `x2` with label `y` (1 or -1) and `margin`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn cosine_embedding_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    margin: f64,
    x1: &[T],
    x2: &[T],
    y: &[T],
    loss: &mut [T],
) -> Result<()> {
    check_pair(rows, width, &[x1, x2], y.len(), loss.len())?;
    for r in 0..rows {
        let (cos, ..) = cosine(
            &x1[r * width..(r + 1) * width],
            &x2[r * width..(r + 1) * width],
        );
        let yv = y[r].to_f64();
        let mut v = 0.0;
        if yv == 1.0 {
            v += 1.0 - cos;
        }
        if yv == -1.0 {
            v += (cos - margin).max(0.0);
        }
        loss[r] = T::from_f64(v);
    }
    Ok(())
}

#[inline(always)]
fn cosine<T: KernelFloat>(a: &[T], b: &[T]) -> (f64, f64, f64, f64) {
    let (mut ab, mut aa, mut bb) = (0.0f64, COS_EPS, COS_EPS);
    for (&p, &q) in a.iter().zip(b) {
        let (p, q) = (p.to_f64(), q.to_f64());
        ab += p * q;
        aa += p * p;
        bb += q * q;
    }
    let den = (aa * bb).sqrt();
    (ab / den, den, aa, bb)
}

fn check_pair<T>(rows: usize, width: usize, xs: &[&[T]], ny: usize, nl: usize) -> Result<()> {
    if xs.iter().any(|x| x.len() != rows * width) || ny != rows || nl != rows {
        return Err(bad(format!(
            "expected {rows} x {width} values and {rows} labels"
        )));
    }
    Ok(())
}

/// Gradients of [`cosine_embedding_forward`] given the gradient `g` of each row's loss.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn cosine_embedding_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    margin: f64,
    x1: &[T],
    x2: &[T],
    y: &[T],
    g: &[T],
    g1: &mut [T],
    g2: &mut [T],
) -> Result<()> {
    check_pair(rows, width, &[x1, x2], y.len(), g.len())?;
    if g1.len() != x1.len() || g2.len() != x2.len() {
        return Err(bad(
            "gradient buffers must have the size of the inputs".into()
        ));
    }
    for r in 0..rows {
        let (a, b) = (
            &x1[r * width..(r + 1) * width],
            &x2[r * width..(r + 1) * width],
        );
        let (cos, den, aa, bb) = cosine(a, b);
        let yv = y[r].to_f64();
        let mut dc = 0.0;
        if yv == 1.0 {
            dc -= 1.0;
        }
        if yv == -1.0 && cos - margin >= 0.0 {
            dc += 1.0;
        }
        let gv = g[r].to_f64() * dc;
        let (o1, o2) = (
            &mut g1[r * width..(r + 1) * width],
            &mut g2[r * width..(r + 1) * width],
        );
        for (((d1, d2), &p), &q) in o1.iter_mut().zip(o2.iter_mut()).zip(a).zip(b) {
            let (p, q) = (p.to_f64(), q.to_f64());
            *d1 = T::from_f64(gv * (q / den - cos * p / aa));
            *d2 = T::from_f64(gv * (p / den - cos * q / bb));
        }
    }
    Ok(())
}

#[inline(always)]
fn dist<T: KernelFloat>(a: &[T], b: &[T], eps: f64) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&p, &q)| {
            let d = p.to_f64() - q.to_f64() + eps;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Triplet margin loss with the Euclidean distance `||a - b + eps||` of each row; `swap` uses the
/// smaller of `d(a, n)` and `d(p, n)` as the negative distance.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn triplet_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    margin: f64,
    eps: f64,
    swap: bool,
    a: &[T],
    p: &[T],
    n: &[T],
    loss: &mut [T],
) -> Result<()> {
    check_pair(rows, width, &[a, p, n], rows, loss.len())?;
    for r in 0..rows {
        let s = r * width..(r + 1) * width;
        let dap = dist(&a[s.clone()], &p[s.clone()], eps);
        let mut dan = dist(&a[s.clone()], &n[s.clone()], eps);
        if swap {
            dan = dan.min(dist(&p[s.clone()], &n[s], eps));
        }
        loss[r] = T::from_f64((dap - dan + margin).max(0.0));
    }
    Ok(())
}

/// Gradients of [`triplet_forward`] given the gradient `g` of each row's loss.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub fn triplet_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    margin: f64,
    eps: f64,
    swap: bool,
    a: &[T],
    p: &[T],
    n: &[T],
    g: &[T],
    ga: &mut [T],
    gp: &mut [T],
    gn: &mut [T],
) -> Result<()> {
    check_pair(rows, width, &[a, p, n], rows, g.len())?;
    if ga.len() != a.len() || gp.len() != p.len() || gn.len() != n.len() {
        return Err(bad(
            "gradient buffers must have the size of the inputs".into()
        ));
    }
    for r in 0..rows {
        let s = r * width..(r + 1) * width;
        let (ar, pr, nr) = (&a[s.clone()], &p[s.clone()], &n[s.clone()]);
        let dap = dist(ar, pr, eps);
        let dan = dist(ar, nr, eps);
        let dpn = if swap {
            dist(pr, nr, eps)
        } else {
            f64::INFINITY
        };
        let neg = dan.min(dpn);
        let active = dap - neg + margin >= 0.0;
        let gv = if active { g[r].to_f64() } else { 0.0 };
        // weights of the negative distance: torch.min splits a tie in two
        let (wan, wpn) = if !swap || dan < dpn {
            (1.0, 0.0)
        } else if dpn < dan {
            (0.0, 1.0)
        } else {
            (0.5, 0.5)
        };
        let (oa, op, on) = (&mut ga[s.clone()], &mut gp[s.clone()], &mut gn[s]);
        for j in 0..width {
            let (av, pv, nv) = (ar[j].to_f64(), pr[j].to_f64(), nr[j].to_f64());
            let uap = if dap > 0.0 {
                (av - pv + eps) / dap
            } else {
                0.0
            };
            let uan = if dan > 0.0 {
                (av - nv + eps) / dan
            } else {
                0.0
            };
            let upn = if swap && dpn > 0.0 {
                (pv - nv + eps) / dpn
            } else {
                0.0
            };
            oa[j] = T::from_f64(gv * (uap - wan * uan));
            op[j] = T::from_f64(gv * (-uap - wpn * upn));
            on[j] = T::from_f64(gv * (wan * uan + wpn * upn));
        }
    }
    Ok(())
}
