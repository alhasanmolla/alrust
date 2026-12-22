// SPDX-License-Identifier: MIT OR Apache-2.0
//! Self-supervised losses of section 2.13 (B2 backfill): VICReg, Barlow Twins and DINO.
//!
//! Each function returns the loss and, when asked, the gradients of the loss with respect to its
//! inputs, computed in the same call: the matrix products of the forward pass are reused, and the
//! backward pass is closed-form instead of a chain of separate operations. Matrix products use
//! [`crate::gemm::gemm_rm`]. Formulas follow the authors' code (see the Python docstrings).

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::{AlRustError, Result};
use crate::gemm::{GemmBackend, KernelFloat, gemm_rm};

fn bad(msg: String) -> AlRustError {
    AlRustError::InvalidShape(msg)
}

/// Column means of an `(n, d)` matrix, in f64.
fn col_means<T: KernelFloat>(n: usize, d: usize, z: &[T]) -> Vec<f64> {
    let mut m = vec![0.0f64; d];
    for row in z.chunks_exact(d) {
        for (a, &v) in m.iter_mut().zip(row) {
            *a += v.to_f64();
        }
    }
    m.iter_mut().for_each(|v| *v /= n as f64);
    m
}

/// `z - mean` and the column sums of squares of it.
fn center<T: KernelFloat>(n: usize, d: usize, z: &[T]) -> (Vec<T>, Vec<f64>) {
    let m = col_means(n, d, z);
    let mut out = vec![T::zero_val(); n * d];
    let mut ss = vec![0.0f64; d];
    for (orow, zrow) in out.chunks_exact_mut(d).zip(z.chunks_exact(d)) {
        for (j, (o, &v)) in orow.iter_mut().zip(zrow).enumerate() {
            let c = v.to_f64() - m[j];
            *o = T::from_f64(c);
            ss[j] += c * c;
        }
    }
    (out, ss)
}

/// `A^T A` (`d x d`) of an `(n, d)` matrix.
fn gram<T: KernelFloat>(n: usize, d: usize, a: &[T]) -> Result<Vec<T>> {
    let mut c = vec![T::zero_val(); d * d];
    gemm_rm(
        GemmBackend::Auto,
        d,
        n,
        d,
        a,
        true,
        a,
        false,
        &mut c,
        false,
        true,
    )?;
    Ok(c)
}

/// Coefficients of the VICReg loss.
#[derive(Clone, Copy, Debug)]
pub struct VicregCoeffs {
    /// Weight of the invariance (MSE) term.
    pub sim: f64,
    /// Weight of the variance term.
    pub std: f64,
    /// Weight of the covariance term.
    pub cov: f64,
    /// Target standard deviation.
    pub gamma: f64,
    /// Added to the variance before the square root.
    pub eps: f64,
}

/// VICReg loss of two `(n, d)` embeddings. With `want_grad`, `ga` and `gb` receive its gradients.
#[allow(clippy::too_many_arguments)]
pub fn vicreg<T: KernelFloat>(
    n: usize,
    d: usize,
    k: VicregCoeffs,
    za: &[T],
    zb: &[T],
    want_grad: bool,
    ga: &mut [T],
    gb: &mut [T],
) -> Result<f64> {
    if za.len() != n * d || zb.len() != n * d {
        return Err(bad(format!("expected two {n} x {d} embeddings")));
    }
    if n < 2 || d == 0 {
        return Err(bad(
            "VICReg needs at least two samples and one feature".into()
        ));
    }
    if want_grad && (ga.len() != n * d || gb.len() != n * d) {
        return Err(bad(
            "gradient buffers must have the size of the embeddings".into()
        ));
    }
    let (nf, df) = (n as f64, d as f64);
    let inv = za
        .iter()
        .zip(zb)
        .map(|(&a, &b)| (a.to_f64() - b.to_f64()).powi(2))
        .sum::<f64>()
        / (nf * df);
    let mut total = k.sim * inv;
    for (z, g, sign) in [(za, &mut *ga, 1.0f64), (zb, &mut *gb, -1.0f64)] {
        let (a, ss) = center(n, d, z);
        let std: Vec<f64> = ss
            .iter()
            .map(|&s| (s / (nf - 1.0) + k.eps).sqrt())
            .collect();
        let var_term = std.iter().map(|&s| (k.gamma - s).max(0.0)).sum::<f64>() / df / 2.0;
        let mut cov = gram(n, d, &a)?;
        let scale = T::from_f64(1.0 / (nf - 1.0));
        cov.iter_mut().for_each(|v| *v *= scale);
        let mut off = 0.0f64;
        for (i, row) in cov.chunks_exact(d).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if i != j {
                    off += v.to_f64().powi(2);
                }
            }
        }
        total += k.std * var_term + k.cov * off / df;
        if !want_grad {
            continue;
        }
        // covariance: 4 c / (d (n - 1)) * A Coff
        for i in 0..d {
            cov[i * d + i] = T::zero_val();
        }
        gemm_rm(
            GemmBackend::Auto,
            n,
            d,
            d,
            &a,
            false,
            &cov,
            false,
            g,
            false,
            true,
        )?;
        let cc = 4.0 * k.cov / (df * (nf - 1.0));
        let other = if sign > 0.0 { zb } else { za };
        for (r, ((grow, arow), (zrow, orow))) in g
            .chunks_exact_mut(d)
            .zip(a.chunks_exact(d))
            .zip(z.chunks_exact(d).zip(other.chunks_exact(d)))
            .enumerate()
        {
            let _ = r;
            for j in 0..d {
                let mut v = cc * grow[j].to_f64();
                v += k.sim * 2.0 * (zrow[j].to_f64() - orow[j].to_f64()) / (nf * df);
                if std[j] < k.gamma {
                    v -= k.std / (2.0 * df) * arow[j].to_f64() / ((nf - 1.0) * std[j]);
                }
                grow[j] = T::from_f64(v);
            }
        }
    }
    Ok(total)
}

/// Standardized columns (biased variance) and their standard deviations.
fn standardize<T: KernelFloat>(n: usize, d: usize, z: &[T], eps: f64) -> (Vec<T>, Vec<f64>) {
    let (mut a, ss) = center(n, d, z);
    let sd: Vec<f64> = ss.iter().map(|&s| (s / n as f64 + eps).sqrt()).collect();
    for row in a.chunks_exact_mut(d) {
        for (v, &s) in row.iter_mut().zip(&sd) {
            *v = T::from_f64(v.to_f64() / s);
        }
    }
    (a, sd)
}

/// Barlow Twins loss of two `(n, d)` embeddings; with `want_grad`, `ga` and `gb` get its gradients.
#[allow(clippy::too_many_arguments)]
pub fn barlow_twins<T: KernelFloat>(
    n: usize,
    d: usize,
    lambd: f64,
    eps: f64,
    za: &[T],
    zb: &[T],
    want_grad: bool,
    ga: &mut [T],
    gb: &mut [T],
) -> Result<f64> {
    if za.len() != n * d || zb.len() != n * d {
        return Err(bad(format!("expected two {n} x {d} embeddings")));
    }
    if n == 0 || d == 0 {
        return Err(bad(
            "Barlow Twins needs at least one sample and one feature".into(),
        ));
    }
    if want_grad && (ga.len() != n * d || gb.len() != n * d) {
        return Err(bad(
            "gradient buffers must have the size of the embeddings".into()
        ));
    }
    let nf = n as f64;
    let (a, sda) = standardize(n, d, za, eps);
    let (b, sdb) = standardize(n, d, zb, eps);
    let mut c = vec![T::zero_val(); d * d];
    gemm_rm(
        GemmBackend::Auto,
        d,
        n,
        d,
        &a,
        true,
        &b,
        false,
        &mut c,
        false,
        true,
    )?;
    let inv_n = T::from_f64(1.0 / nf);
    c.iter_mut().for_each(|v| *v *= inv_n);
    let mut loss = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            let v = c[i * d + j].to_f64();
            loss += if i == j {
                (v - 1.0).powi(2)
            } else {
                lambd * v * v
            };
        }
    }
    if !want_grad {
        return Ok(loss);
    }
    // G = dL/dC, then dL/dA = B G^T / n and dL/dB = A G / n
    for i in 0..d {
        for j in 0..d {
            let v = c[i * d + j].to_f64();
            c[i * d + j] = T::from_f64(
                if i == j {
                    2.0 * (v - 1.0)
                } else {
                    2.0 * lambd * v
                } / nf,
            );
        }
    }
    gemm_rm(
        GemmBackend::Auto,
        n,
        d,
        d,
        &b,
        false,
        &c,
        true,
        ga,
        false,
        true,
    )?;
    gemm_rm(
        GemmBackend::Auto,
        n,
        d,
        d,
        &a,
        false,
        &c,
        false,
        gb,
        false,
        true,
    )?;
    bn_backward(n, d, &a, &sda, ga);
    bn_backward(n, d, &b, &sdb, gb);
    Ok(loss)
}

/// In place: `dz` becomes the gradient with respect to the unstandardized input,
/// `(dz - mean(dz) - z * mean(dz * z)) / sd` per column.
fn bn_backward<T: KernelFloat>(n: usize, d: usize, z: &[T], sd: &[f64], dz: &mut [T]) {
    let mut m1 = vec![0.0f64; d];
    let mut m2 = vec![0.0f64; d];
    for (zr, gr) in z.chunks_exact(d).zip(dz.chunks_exact(d)) {
        for j in 0..d {
            m1[j] += gr[j].to_f64();
            m2[j] += gr[j].to_f64() * zr[j].to_f64();
        }
    }
    for (zr, gr) in z.chunks_exact(d).zip(dz.chunks_exact_mut(d)) {
        for j in 0..d {
            let v = (gr[j].to_f64() - m1[j] / n as f64 - zr[j].to_f64() * m2[j] / n as f64) / sd[j];
            gr[j] = T::from_f64(v);
        }
    }
}

/// Softmax of `(x - shift) / temp` into `out` (`shift` may be empty), returning `log sum exp` of
/// the scaled row so that log-probabilities are `z - lse`. 8 lanes in `T`.
#[inline(always)]
fn scaled_softmax<T: KernelFloat>(x: &[T], shift: &[T], inv_temp: T, out: &mut [T]) -> T {
    if shift.is_empty() {
        for (o, &v) in out.iter_mut().zip(x) {
            *o = v * inv_temp;
        }
    } else {
        for ((o, &v), &c) in out.iter_mut().zip(x).zip(shift) {
            *o = (v - c) * inv_temp;
        }
    }
    let mut m = [T::from_f64(f64::NEG_INFINITY); 8];
    let ch = out.chunks_exact(8);
    let tail = ch.remainder();
    for c8 in ch {
        for (r, &v) in m.iter_mut().zip(c8) {
            *r = if v > *r { v } else { *r };
        }
    }
    let mut mx = m[0];
    for &v in m[1..].iter().chain(tail) {
        mx = if v > mx { v } else { mx };
    }
    let mut acc = [T::zero_val(); 8];
    let n8 = out.len() / 8 * 8;
    for c8 in out[..n8].chunks_exact_mut(8) {
        for (a, v) in acc.iter_mut().zip(c8.iter_mut()) {
            let e = (*v - mx).exp_fast();
            *v = e;
            *a += e;
        }
    }
    let mut sum = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for o in out[n8..].iter_mut() {
        let e = (*o - mx).exp_fast();
        *o = e;
        sum += e;
    }
    let r = T::one_val() / sum;
    out.iter_mut().for_each(|o| *o *= r);
    mx + sum.ln_val()
}

#[derive(Clone, Copy)]
struct DinoShape {
    vs: usize,
    vt: usize,
    n: usize,
    k: usize,
}

/// Samples `r0..r1`: their losses summed in `f64`, and with `g` their gradient rows laid out
/// `(sample, view, k)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dino_block<T: KernelFloat>(
    sh: DinoShape,
    (ist, itt, scale): (T, T, T),
    s: &[T],
    t: &[T],
    center: &[T],
    r0: usize,
    r1: usize,
    mut g: Option<&mut [T]>,
) -> f64 {
    let DinoShape { vs, vt, n, k } = sh;
    let mut tp = vec![T::zero_val(); vt * k];
    let mut tsum = vec![T::zero_val(); k];
    let mut tj = vec![T::zero_val(); k];
    let mut sp = vec![T::zero_val(); k];
    let mut total = 0.0f64;
    for r in r0..r1 {
        tsum.iter_mut().for_each(|v| *v = T::zero_val());
        for i in 0..vt {
            let row = &mut tp[i * k..(i + 1) * k];
            scaled_softmax(&t[(i * n + r) * k..(i * n + r + 1) * k], center, itt, row);
            for (a, &b) in tsum.iter_mut().zip(row.iter()) {
                *a += b;
            }
        }
        for j in 0..vs {
            let x = &s[(j * n + r) * k..(j * n + r + 1) * k];
            let lse = scaled_softmax(x, &[], ist, &mut sp);
            // targets of view j: every teacher view but its own
            let own = j < vt;
            if own {
                for ((o, &a), &b) in tj.iter_mut().zip(&tsum).zip(&tp[j * k..(j + 1) * k]) {
                    *o = a - b;
                }
            } else {
                tj.copy_from_slice(&tsum);
            }
            let mut acc = [T::zero_val(); 8];
            let n8 = k / 8 * 8;
            for (cx, ct) in x[..n8].chunks_exact(8).zip(tj[..n8].chunks_exact(8)) {
                for ((a, &xv), &tv) in acc.iter_mut().zip(cx).zip(ct) {
                    *a += tv * (xv * ist - lse);
                }
            }
            let mut cross =
                ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
            for c in n8..k {
                cross += tj[c] * (x[c] * ist - lse);
            }
            total -= cross.to_f64();
            if let Some(g) = g.as_deref_mut() {
                let o = &mut g[((r - r0) * vs + j) * k..((r - r0) * vs + j + 1) * k];
                let mt = T::from_f64((vt - usize::from(own)) as f64);
                for ((ov, &p), &q) in o.iter_mut().zip(&sp).zip(&tj) {
                    *ov = scale * (mt * p - q);
                }
            }
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn dino_block_avx2<T: KernelFloat>(
    sh: DinoShape,
    c: (T, T, T),
    s: &[T],
    t: &[T],
    center: &[T],
    r0: usize,
    r1: usize,
    g: Option<&mut [T]>,
) -> f64 {
    dino_block(sh, c, s, t, center, r0, r1, g)
}

#[allow(clippy::too_many_arguments)]
fn dino_block_any<T: KernelFloat>(
    sh: DinoShape,
    c: (T, T, T),
    s: &[T],
    t: &[T],
    center: &[T],
    r0: usize,
    r1: usize,
    g: Option<&mut [T]>,
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        return unsafe { dino_block_avx2(sh, c, s, t, center, r0, r1, g) };
    }
    dino_block(sh, c, s, t, center, r0, r1, g)
}

/// DINO loss of student logits `(vs, n, k)` and teacher logits `(vt, n, k)` with centre `(k,)`.
/// With `want_grad`, `gs` gets the gradient with respect to the student logits. Samples run in
/// parallel; each sample's softmaxes are computed once and shared by all pairs of views.
#[allow(clippy::too_many_arguments)]
pub fn dino<T: KernelFloat>(
    vs: usize,
    vt: usize,
    n: usize,
    k: usize,
    student_temp: f64,
    teacher_temp: f64,
    s: &[T],
    t: &[T],
    center: &[T],
    want_grad: bool,
    gs: &mut [T],
) -> Result<f64> {
    if s.len() != vs * n * k || t.len() != vt * n * k || center.len() != k {
        return Err(bad(format!(
            "expected ({vs}, {n}, {k}) and ({vt}, {n}, {k}) logits"
        )));
    }
    if want_grad && gs.len() != s.len() {
        return Err(bad("gs must have the size of the student logits".into()));
    }
    let pairs: usize = (0..vt).map(|i| (0..vs).filter(|&j| j != i).count()).sum();
    if pairs == 0 || k == 0 {
        return Err(bad("DINO needs at least two views and one class".into()));
    }
    let (ist, itt) = (
        T::from_f64(1.0 / student_temp),
        T::from_f64(1.0 / teacher_temp),
    );
    let scale = T::from_f64(1.0 / (pairs as f64 * n as f64 * student_temp));
    // Samples per task, from the shape only.
    let per = n.div_ceil(64).max(4096usize.div_ceil(k * (vs + vt))).max(1);
    let shape = DinoShape { vs, vt, n, k };
    let block = |r0: usize, r1: usize, g: Option<&mut [T]>| -> f64 {
        dino_block_any(shape, (ist, itt, scale), s, t, center, r0, r1, g)
    };
    let starts: Vec<usize> = (0..n).step_by(per).collect();
    let total: f64 = if want_grad {
        let mut tmp = vec![T::zero_val(); n * vs * k];
        #[cfg(feature = "rayon")]
        let parts: Vec<f64> = tmp
            .par_chunks_mut(per * vs * k)
            .zip(starts.par_iter())
            .map(|(g, &r0)| block(r0, (r0 + per).min(n), Some(g)))
            .collect();
        #[cfg(not(feature = "rayon"))]
        let parts: Vec<f64> = tmp
            .chunks_mut(per * vs * k)
            .zip(starts.iter())
            .map(|(g, &r0)| block(r0, (r0 + per).min(n), Some(g)))
            .collect();
        // (sample, view, k) -> (view, sample, k)
        #[cfg(feature = "rayon")]
        gs.par_chunks_mut(n * k).enumerate().for_each(|(j, view)| {
            for (r, o) in view.chunks_exact_mut(k).enumerate() {
                o.copy_from_slice(&tmp[(r * vs + j) * k..(r * vs + j + 1) * k]);
            }
        });
        #[cfg(not(feature = "rayon"))]
        for (j, view) in gs.chunks_mut(n * k).enumerate() {
            for (r, o) in view.chunks_exact_mut(k).enumerate() {
                o.copy_from_slice(&tmp[(r * vs + j) * k..(r * vs + j + 1) * k]);
            }
        }
        parts.iter().sum()
    } else {
        #[cfg(feature = "rayon")]
        let parts: Vec<f64> = starts
            .par_iter()
            .map(|&r0| block(r0, (r0 + per).min(n), None))
            .collect();
        #[cfg(not(feature = "rayon"))]
        let parts: Vec<f64> = starts
            .iter()
            .map(|&r0| block(r0, (r0 + per).min(n), None))
            .collect();
        parts.iter().sum()
    };
    Ok(total / (pairs as f64 * n as f64))
}
