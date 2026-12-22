// SPDX-License-Identifier: MIT OR Apache-2.0
//! Spectral normalization (Miyato et al., 2018) of a weight matrix, as
//! `torch.nn.utils.parametrizations.spectral_norm` does it (B2 backfill).
//!
//! In training, `iters` power iterations update `u` and `v` in place (`u = normalize(W v)`,
//! then `v = normalize(W^T u)`, as PyTorch's parametrization; each normalization divides by
//! `max(norm, eps)`). Then
//! `sigma = u . (W v)` and the result is `W / sigma`. `u` and `v` are constants for the gradient,
//! as in PyTorch: `dW = g / sigma - (sum(g * W) / sigma^2) u v^T`.

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

fn bad(msg: String) -> AlRustError {
    AlRustError::InvalidShape(msg)
}

fn normalize(v: &mut [f64], eps: f64) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(eps);
    v.iter_mut().for_each(|x| *x /= n);
}

fn check<T>(rows: usize, cols: usize, w: &[T], u: &[T], v: &[T]) -> Result<()> {
    if w.len() != rows * cols || u.len() != rows || v.len() != cols {
        return Err(bad(format!(
            "expected a {rows} x {cols} weight, u of {rows} and v of {cols}"
        )));
    }
    Ok(())
}

/// `W v` for row-major `W`, in f64.
fn mv<T: KernelFloat>(cols: usize, w: &[T], v: &[f64]) -> Vec<f64> {
    w.chunks_exact(cols.max(1))
        .map(|r| r.iter().zip(v).map(|(&a, &b)| a.to_f64() * b).sum())
        .collect()
}

/// Writes `out = W / sigma`, returns `sigma`; updates `u` and `v` when `iters > 0`.
#[allow(clippy::too_many_arguments)]
pub fn spectral_norm_forward<T: KernelFloat>(
    rows: usize,
    cols: usize,
    iters: usize,
    eps: f64,
    w: &[T],
    u: &mut [T],
    v: &mut [T],
    out: &mut [T],
) -> Result<f64> {
    check(rows, cols, w, u, v)?;
    if out.len() != w.len() {
        return Err(bad("out must have the size of the weight".into()));
    }
    let mut uu: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
    let mut vv: Vec<f64> = v.iter().map(|x| x.to_f64()).collect();
    for _ in 0..iters {
        // PyTorch's order: u = normalize(W v), then v = normalize(W^T u)
        uu = mv(cols, w, &vv);
        normalize(&mut uu, eps);
        let mut wt = vec![0.0f64; cols];
        for (r, &ur) in w.chunks_exact(cols.max(1)).zip(&uu) {
            for (a, &b) in wt.iter_mut().zip(r) {
                *a += b.to_f64() * ur;
            }
        }
        normalize(&mut wt, eps);
        vv = wt;
    }
    if iters > 0 {
        for (o, &x) in u.iter_mut().zip(&uu) {
            *o = T::from_f64(x);
        }
        for (o, &x) in v.iter_mut().zip(&vv) {
            *o = T::from_f64(x);
        }
    }
    // sigma from the stored (rounded) u and v, as PyTorch computes it from its buffers
    let uu: Vec<f64> = u.iter().map(|x| x.to_f64()).collect();
    let vv: Vec<f64> = v.iter().map(|x| x.to_f64()).collect();
    let wv = mv(cols, w, &vv);
    let sigma: f64 = uu.iter().zip(&wv).map(|(a, b)| a * b).sum();
    let inv = 1.0 / sigma;
    for (o, &x) in out.iter_mut().zip(w) {
        *o = T::from_f64(x.to_f64() * inv);
    }
    Ok(sigma)
}

/// Gradient of [`spectral_norm_forward`] with respect to `W`.
#[allow(clippy::too_many_arguments)]
pub fn spectral_norm_backward<T: KernelFloat>(
    rows: usize,
    cols: usize,
    sigma: f64,
    w: &[T],
    u: &[T],
    v: &[T],
    g: &[T],
    gw: &mut [T],
) -> Result<()> {
    check(rows, cols, w, u, v)?;
    if g.len() != w.len() || gw.len() != w.len() {
        return Err(bad("g and gw must have the size of the weight".into()));
    }
    let gdotw: f64 = g
        .iter()
        .zip(w)
        .map(|(&a, &b)| a.to_f64() * b.to_f64())
        .sum();
    let c = gdotw / (sigma * sigma);
    for (r, (gr, or)) in g
        .chunks_exact(cols.max(1))
        .zip(gw.chunks_exact_mut(cols.max(1)))
        .enumerate()
    {
        let ur = u[r].to_f64();
        for ((o, &gv), &vv) in or.iter_mut().zip(gr).zip(v) {
            *o = T::from_f64(gv.to_f64() / sigma - c * ur * vv.to_f64());
        }
    }
    Ok(())
}
