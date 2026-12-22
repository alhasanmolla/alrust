// SPDX-License-Identifier: MIT OR Apache-2.0
//! Connectionist temporal classification loss (Graves et al., 2006), forward and backward in one
//! call (B2 backfill), with the conventions of PyTorch's `ctc_loss`.
//!
//! `log_probs` is `(t, n, c)` of log-probabilities, `targets` the concatenated label sequences with
//! `target_lengths`, `input_lengths` the valid steps of each sample. Each sample's negative log
//! likelihood comes from the alpha recursion in log space; its gradient with respect to
//! `log_probs` is PyTorch's: `exp(lp) - exp(log sum alpha beta + nll - lp)` over the extended label
//! positions holding each class, and zero after the sample's last step. Samples run in parallel.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

const NEG_INF: f64 = f64::NEG_INFINITY;

fn bad(msg: String) -> AlRustError {
    AlRustError::InvalidShape(msg)
}

#[inline(always)]
fn lse2(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if m == NEG_INF {
        NEG_INF
    } else {
        m + ((a - m).exp() + (b - m).exp()).ln()
    }
}

#[inline(always)]
fn lse3(a: f64, b: f64, c: f64) -> f64 {
    let m = a.max(b).max(c);
    if m == NEG_INF {
        NEG_INF
    } else {
        m + ((a - m).exp() + (b - m).exp() + (c - m).exp()).ln()
    }
}

/// Shape of a CTC problem.
#[derive(Clone, Copy, Debug)]
pub struct CtcShape {
    /// Time steps of `log_probs`.
    pub t: usize,
    /// Samples.
    pub n: usize,
    /// Classes, blank included.
    pub c: usize,
    /// Index of the blank class.
    pub blank: usize,
}

/// Negative log likelihood of every sample (`nll`, may be `inf`), and with `grad` the gradient of
/// `sum over samples of weight[i] * nll[i]` with respect to `log_probs` (zero where `zero_inf`
/// and the sample's likelihood is zero).
#[allow(clippy::too_many_arguments)]
pub fn ctc<T: KernelFloat>(
    sh: CtcShape,
    log_probs: &[T],
    targets: &[i64],
    input_lengths: &[i64],
    target_lengths: &[i64],
    nll: &mut [f64],
    weights: &[f64],
    zero_inf: bool,
    grad: Option<&mut [T]>,
) -> Result<()> {
    let CtcShape { t, n, c, blank } = sh;
    if log_probs.len() != t * n * c
        || input_lengths.len() != n
        || target_lengths.len() != n
        || nll.len() != n
    {
        return Err(bad(format!(
            "CTC expects ({t}, {n}, {c}) log-probabilities and {n} lengths"
        )));
    }
    if blank >= c {
        return Err(bad(format!("blank {blank} is not a class of {c}")));
    }
    let mut offsets = Vec::with_capacity(n);
    let mut off = 0usize;
    for (i, (&il, &tl)) in input_lengths.iter().zip(target_lengths).enumerate() {
        if il < 0 || il as usize > t || tl < 0 {
            return Err(bad(format!(
                "sample {i}: input length {il} or target length {tl} is invalid"
            )));
        }
        offsets.push(off);
        off += tl as usize;
    }
    if targets.len() < off {
        return Err(bad(format!(
            "targets hold {} labels, the lengths need {off}",
            targets.len()
        )));
    }
    if let Some(&bad_t) = targets[..off]
        .iter()
        .find(|&&v| v < 0 || v as usize >= c || v as usize == blank)
    {
        return Err(bad(format!(
            "target label {bad_t} is out of range or the blank"
        )));
    }
    let want_grad = grad.is_some();
    if want_grad && weights.len() != n {
        return Err(bad(
            "one weight per sample is needed for the gradient".into()
        ));
    }
    let lp = |tt: usize, i: usize, k: usize| log_probs[(tt * n + i) * c + k].to_f64();
    // One sample: nll and its gradient over (t, c) as a dense buffer.
    let sample = |i: usize| -> (f64, Vec<f64>) {
        let tl = input_lengths[i] as usize;
        let s = target_lengths[i] as usize;
        let lab = &targets[offsets[i]..offsets[i] + s];
        let l = 2 * s + 1;
        let ext = |j: usize| {
            if j % 2 == 0 {
                blank
            } else {
                lab[j / 2] as usize
            }
        };
        if tl == 0 {
            let v = if s == 0 { 0.0 } else { f64::INFINITY };
            return (
                v,
                if want_grad {
                    vec![0.0; t * c]
                } else {
                    Vec::new()
                },
            );
        }
        let mut alpha = vec![NEG_INF; tl * l];
        alpha[0] = lp(0, i, blank);
        if l > 1 {
            alpha[1] = lp(0, i, ext(1));
        }
        for tt in 1..tl {
            for j in 0..l {
                let k = ext(j);
                let a0 = alpha[(tt - 1) * l + j];
                let a1 = if j >= 1 {
                    alpha[(tt - 1) * l + j - 1]
                } else {
                    NEG_INF
                };
                let a2 = if j >= 2 && k != blank && ext(j - 2) != k {
                    alpha[(tt - 1) * l + j - 2]
                } else {
                    NEG_INF
                };
                alpha[tt * l + j] = lse3(a0, a1, a2) + lp(tt, i, k);
            }
        }
        let last = (tl - 1) * l;
        let ll = if l > 1 {
            lse2(alpha[last + l - 1], alpha[last + l - 2])
        } else {
            alpha[last]
        };
        let nl = -ll;
        if !want_grad {
            return (nl, Vec::new());
        }
        let mut g = vec![0.0f64; t * c];
        if nl.is_infinite() && zero_inf {
            return (nl, g);
        }
        let mut beta = vec![NEG_INF; tl * l];
        beta[last + l - 1] = lp(tl - 1, i, blank);
        if l > 1 {
            beta[last + l - 2] = lp(tl - 1, i, ext(l - 2));
        }
        for tt in (0..tl - 1).rev() {
            for j in 0..l {
                let k = ext(j);
                let b0 = beta[(tt + 1) * l + j];
                let b1 = if j + 1 < l {
                    beta[(tt + 1) * l + j + 1]
                } else {
                    NEG_INF
                };
                let b2 = if j + 2 < l && k != blank && ext(j + 2) != k {
                    beta[(tt + 1) * l + j + 2]
                } else {
                    NEG_INF
                };
                beta[tt * l + j] = lse3(b0, b1, b2) + lp(tt, i, k);
            }
        }
        let wgt = weights[i];
        let mut acc = vec![NEG_INF; c];
        for tt in 0..tl {
            acc.iter_mut().for_each(|v| *v = NEG_INF);
            for j in 0..l {
                let k = ext(j);
                acc[k] = lse2(acc[k], alpha[tt * l + j] + beta[tt * l + j]);
            }
            for k in 0..c {
                let lpv = lp(tt, i, k);
                g[tt * c + k] = wgt * (lpv.exp() - (acc[k] + nl - lpv).exp());
            }
        }
        (nl, g)
    };
    #[cfg(feature = "rayon")]
    let results: Vec<(f64, Vec<f64>)> = (0..n).into_par_iter().map(sample).collect();
    #[cfg(not(feature = "rayon"))]
    let results: Vec<(f64, Vec<f64>)> = (0..n).map(sample).collect();
    for (o, (v, _)) in nll.iter_mut().zip(&results) {
        *o = *v;
    }
    if let Some(grad) = grad {
        if grad.len() != log_probs.len() {
            return Err(bad("grad must have the size of log_probs".into()));
        }
        for (i, (_, g)) in results.iter().enumerate() {
            for tt in 0..t {
                for k in 0..c {
                    grad[(tt * n + i) * c + k] = T::from_f64(g[tt * c + k]);
                }
            }
        }
    }
    Ok(())
}
