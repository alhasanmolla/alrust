// SPDX-License-Identifier: MIT OR Apache-2.0
//! Normalizations of section 2.13 (B2 backfill): LayerNorm, GroupNorm (and InstanceNorm, the
//! case of one group per channel), BatchNorm, LocalResponseNorm and WeightNorm, each forward and
//! backward. Formulas and edge behaviour follow PyTorch's CPU kernels; statistics use the biased
//! variance, as PyTorch's normalization does.
//!
//! Weight and bias gradients are sums over rows. They are added up per task, with tasks that depend
//! on the shape only, so the result does not depend on the number of threads.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[cfg(feature = "rayon")]
use crate::cells::worth_threads;
use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// Rough operations per value of the mean-and-variance norms, for [`worth_threads`]. With the
/// 8-lane sums a LayerNorm row costs about 0.26 ns a value on one core of the 2-core trial server.
#[cfg(feature = "rayon")]
const COST: usize = 2;
/// Rough operations per value of local response normalisation (a power each).
#[cfg(feature = "rayon")]
const LRN_COST: usize = 8;

fn bad(msg: String) -> AlRustError {
    AlRustError::InvalidShape(msg)
}

fn check_lens(n: usize, lens: &[(&str, usize)]) -> Result<()> {
    for &(name, len) in lens {
        if len != n {
            return Err(bad(format!("{name} has {len} values, expected {n}")));
        }
    }
    Ok(())
}

fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| bad("shape overflows".into()))
}

#[inline(always)]
fn fold<T: KernelFloat>(acc: [T; 8]) -> T {
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// Moments of a block in one pass, as `(k, m, var)`: the mean is `k + m`, where `k = x[0]` and
/// `m` is the mean of `x - k`; `var` is the biased variance. Sums of `x - k` and of its square run
/// in 8 lanes; the shift keeps the subtraction of the squared mean exact enough in `f32`, and
/// callers normalise with `(x - k) - m`, which keeps the digits that `k + m` would round away.
#[inline(always)]
fn moments<T: KernelFloat>(x: &[T]) -> (T, T, T) {
    let n = T::from_f64(x.len() as f64);
    let k = x[0];
    let (a, b) = T::shifted_sums(x, k);
    let m = a / n;
    let var = b / n - m * m;
    (
        k,
        m,
        if var > T::zero_val() {
            var
        } else {
            T::zero_val()
        },
    )
}

// ---------------------------------------------------------------- LayerNorm

/// Rows of LayerNorm: `w` and `b` have `width` values (ones and zeros when not given).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ln_rows_fwd<T: KernelFloat>(
    width: usize,
    eps: T,
    w: &[T],
    b: &[T],
    x: &[T],
    y: &mut [T],
    mean: &mut [T],
    rstd: &mut [T],
) {
    let it = x.chunks_exact(width).zip(y.chunks_exact_mut(width));
    for ((xr, yr), (m, r)) in it.zip(mean.iter_mut().zip(rstd.iter_mut())) {
        let (k, sm, var) = moments(xr);
        let rs = T::one_val() / (var + eps).sqrt_val();
        *m = k + sm;
        *r = rs;
        for (((o, &v), &wv), &bv) in yr.iter_mut().zip(xr).zip(w).zip(b) {
            *o = ((v - k) - sm) * rs * wv + bv;
        }
    }
}

/// Rows of the LayerNorm gradient; adds this block's sums to `pw` and `pb`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ln_rows_bwd<T: KernelFloat>(
    width: usize,
    w: &[T],
    x: &[T],
    mean: &[T],
    rstd: &[T],
    g: &[T],
    gx: &mut [T],
    pw: &mut [T],
    pb: &mut [T],
) {
    let nn = T::from_f64(width as f64);
    let rows = x
        .chunks_exact(width)
        .zip(g.chunks_exact(width))
        .zip(gx.chunks_exact_mut(width));
    for (((xr, gr), gxr), (&mu, &rs)) in rows.zip(mean.iter().zip(rstd)) {
        // gxhat = g * w; dx = rs * (gxhat - mean(gxhat) - xhat * mean(gxhat * xhat))
        let mut s1 = [T::zero_val(); 8];
        let mut s2 = [T::zero_val(); 8];
        let n8 = width / 8 * 8;
        // two sweeps of the cached row, so each sum keeps its 8 lanes (see `moments`)
        for (cg, cw) in gr[..n8].chunks_exact(8).zip(w[..n8].chunks_exact(8)) {
            for ((acc, &gv), &wv) in s1.iter_mut().zip(cg).zip(cw) {
                *acc += gv * wv;
            }
        }
        for ((cx, cg), cw) in xr[..n8]
            .chunks_exact(8)
            .zip(gr[..n8].chunks_exact(8))
            .zip(w[..n8].chunks_exact(8))
        {
            for (((acc, &xv), &gv), &wv) in s2.iter_mut().zip(cx).zip(cg).zip(cw) {
                *acc += gv * wv * (xv - mu) * rs;
            }
        }
        let (mut a1, mut a2) = (fold(s1), fold(s2));
        for j in n8..width {
            let gh = gr[j] * w[j];
            a1 += gh;
            a2 += gh * (xr[j] - mu) * rs;
        }
        let (m1, m2) = (a1 / nn, a2 / nn);
        for (((((o, &xv), &gv), &wv), pwv), pbv) in gxr
            .iter_mut()
            .zip(xr)
            .zip(gr)
            .zip(w)
            .zip(pw.iter_mut())
            .zip(pb.iter_mut())
        {
            let xh = (xv - mu) * rs;
            *o = rs * (gv * wv - m1 - xh * m2);
            *pwv += gv * xh;
            *pbv += gv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn ln_rows_fwd_avx2<T: KernelFloat>(
    width: usize,
    eps: T,
    w: &[T],
    b: &[T],
    x: &[T],
    y: &mut [T],
    mean: &mut [T],
    rstd: &mut [T],
) {
    ln_rows_fwd(width, eps, w, b, x, y, mean, rstd);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn ln_rows_bwd_avx2<T: KernelFloat>(
    width: usize,
    w: &[T],
    x: &[T],
    mean: &[T],
    rstd: &[T],
    g: &[T],
    gx: &mut [T],
    pw: &mut [T],
    pb: &mut [T],
) {
    ln_rows_bwd(width, w, x, mean, rstd, g, gx, pw, pb);
}

#[allow(clippy::too_many_arguments)]
fn ln_fwd_any<T: KernelFloat>(
    width: usize,
    eps: T,
    w: &[T],
    b: &[T],
    x: &[T],
    y: &mut [T],
    mean: &mut [T],
    rstd: &mut [T],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { ln_rows_fwd_avx2(width, eps, w, b, x, y, mean, rstd) };
        return;
    }
    ln_rows_fwd(width, eps, w, b, x, y, mean, rstd);
}

#[allow(clippy::too_many_arguments)]
fn ln_bwd_any<T: KernelFloat>(
    width: usize,
    w: &[T],
    x: &[T],
    mean: &[T],
    rstd: &[T],
    g: &[T],
    gx: &mut [T],
    pw: &mut [T],
    pb: &mut [T],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { ln_rows_bwd_avx2(width, w, x, mean, rstd, g, gx, pw, pb) };
        return;
    }
    ln_rows_bwd(width, w, x, mean, rstd, g, gx, pw, pb);
}

#[cfg(feature = "rayon")]
/// Rows per task: at least 8192 values, at most 64 tasks; from the shape only.
fn rows_per_task(rows: usize, width: usize) -> usize {
    rows.div_ceil(64)
        .max(8192usize.div_ceil(width.max(1)))
        .max(1)
}

/// LayerNorm over rows of `width`: `y = (x - mean) * rstd * w + b` (`w`, `b` may be empty).
/// Writes `mean` and `rstd` of each row for the backward pass.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    eps: T,
    w: &[T],
    b: &[T],
    x: &[T],
    y: &mut [T],
    mean: &mut [T],
    rstd: &mut [T],
) -> Result<()> {
    let n = product(&[rows, width])?;
    check_lens(n, &[("x", x.len()), ("y", y.len())])?;
    check_lens(rows, &[("mean", mean.len()), ("rstd", rstd.len())])?;
    for (name, p) in [("weight", w), ("bias", b)] {
        if !p.is_empty() && p.len() != width {
            return Err(bad(format!(
                "{name} has {} values, expected {width}",
                p.len()
            )));
        }
    }
    if width == 0 {
        return if rows == 0 {
            Ok(())
        } else {
            Err(bad("LayerNorm over zero values".into()))
        };
    }
    let ones;
    let w = if w.is_empty() {
        ones = vec![T::one_val(); width];
        &ones[..]
    } else {
        w
    };
    let zeros;
    let b = if b.is_empty() {
        zeros = vec![T::zero_val(); width];
        &zeros[..]
    } else {
        b
    };
    #[cfg(feature = "rayon")]
    if rows > 1 && worth_threads(n, COST) {
        let per = rows_per_task(rows, width);
        x.par_chunks(per * width)
            .zip(y.par_chunks_mut(per * width))
            .zip(mean.par_chunks_mut(per).zip(rstd.par_chunks_mut(per)))
            .for_each(|((xc, yc), (mc, rc))| ln_fwd_any(width, eps, w, b, xc, yc, mc, rc));
        return Ok(());
    }
    ln_fwd_any(width, eps, w, b, x, y, mean, rstd);
    Ok(())
}

/// Gradients of [`layer_norm_forward`]. `gw` and `gb` are written when not empty (their sums
/// over rows); they must be empty or have `width` values. Per-task sums are added in task order,
/// with tasks from the shape only, so they do not depend on the number of threads.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    w: &[T],
    x: &[T],
    mean: &[T],
    rstd: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
    gb: &mut [T],
) -> Result<()> {
    let n = product(&[rows, width])?;
    check_lens(n, &[("x", x.len()), ("g", g.len()), ("gx", gx.len())])?;
    check_lens(rows, &[("mean", mean.len()), ("rstd", rstd.len())])?;
    for (name, len) in [("weight", w.len()), ("gw", gw.len()), ("gb", gb.len())] {
        if len != 0 && len != width {
            return Err(bad(format!("{name} has {len} values, expected {width}")));
        }
    }
    gw.iter_mut()
        .chain(gb.iter_mut())
        .for_each(|v| *v = T::zero_val());
    if n == 0 {
        return Ok(());
    }
    let ones;
    let w = if w.is_empty() {
        ones = vec![T::one_val(); width];
        &ones[..]
    } else {
        w
    };
    // At most 16 tasks: each keeps `width` partial sums for `gw` and `gb`, so with few rows of
    // many values (256 x 4096) 64 tasks made the merge as large as the gradient itself.
    let per = rows
        .div_ceil(16)
        .max(8192usize.div_ceil(width.max(1)))
        .max(1);
    let tasks = rows.div_ceil(per);
    let mut pw = vec![T::zero_val(); tasks * width];
    let mut pb = vec![T::zero_val(); tasks * width];
    #[cfg(feature = "rayon")]
    let parallel = tasks > 1 && worth_threads(n, COST);
    #[cfg(not(feature = "rayon"))]
    let parallel = false;
    if parallel {
        #[cfg(feature = "rayon")]
        x.par_chunks(per * width)
            .zip(mean.par_chunks(per).zip(rstd.par_chunks(per)))
            .zip(
                g.par_chunks(per * width)
                    .zip(gx.par_chunks_mut(per * width)),
            )
            .zip(pw.par_chunks_mut(width).zip(pb.par_chunks_mut(width)))
            .for_each(|(((xc, (mc, rc)), (gc, oc)), (a, bb))| {
                ln_bwd_any(width, w, xc, mc, rc, gc, oc, a, bb)
            });
    } else {
        for t in 0..tasks {
            let (r0, r1) = (t * per, ((t + 1) * per).min(rows));
            let (a, bb) = (
                &mut pw[t * width..(t + 1) * width],
                &mut pb[t * width..(t + 1) * width],
            );
            ln_bwd_any(
                width,
                w,
                &x[r0 * width..r1 * width],
                &mean[r0..r1],
                &rstd[r0..r1],
                &g[r0 * width..r1 * width],
                &mut gx[r0 * width..r1 * width],
                a,
                bb,
            );
        }
    }
    // Each value adds the tasks' partial sums in task order, whether or not the column blocks run
    // in parallel, so the result does not depend on the number of threads.
    let merge = |c0: usize, out: &mut [T], parts: &[T]| {
        let len = out.len();
        for part in parts.chunks_exact(width) {
            for (o, &v) in out.iter_mut().zip(&part[c0..c0 + len]) {
                *o += v;
            }
        }
    };
    for (out, parts) in [(gw, &pw), (gb, &pb)] {
        if out.is_empty() {
            continue;
        }
        #[cfg(feature = "rayon")]
        if worth_threads(tasks * width, 1) {
            let block = width.div_ceil(64).max(256);
            out.par_chunks_mut(block)
                .enumerate()
                .for_each(|(b, o)| merge(b * block, o, parts));
            continue;
        }
        merge(0, out, parts);
    }
    Ok(())
}

// ---------------------------------------------------------------- GroupNorm / InstanceNorm

/// GroupNorm on `x` of shape `(n, c, s)` with `groups` groups; `w`, `b` (per channel) may be
/// empty. Writes `mean` and `rstd` of each `(n, group)` for the backward pass.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_forward<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    groups: usize,
    eps: T,
    w: &[T],
    b: &[T],
    x: &[T],
    y: &mut [T],
    mean: &mut [T],
    rstd: &mut [T],
) -> Result<()> {
    let total = product(&[n, c, s])?;
    check_group(c, groups, w, b)?;
    check_lens(total, &[("x", x.len()), ("y", y.len())])?;
    check_lens(n * groups, &[("mean", mean.len()), ("rstd", rstd.len())])?;
    let cg = c / groups;
    let block = cg * s;
    if total == 0 {
        return Ok(());
    }
    if block == 0 {
        return Err(bad("GroupNorm over zero values".into()));
    }
    let body = |first: usize, x: &[T], y: &mut [T], mean: &mut [T], rstd: &mut [T]| {
        let it = x.chunks_exact(block).zip(y.chunks_exact_mut(block));
        for (k, ((xb, yb), (m, r))) in it.zip(mean.iter_mut().zip(rstd.iter_mut())).enumerate() {
            let gidx = (first + k) % groups;
            let (k0, sm, var) = moments(xb);
            let rs = T::one_val() / (var + eps).sqrt_val();
            *m = k0 + sm;
            *r = rs;
            for (ci, (xc, yc)) in xb
                .chunks_exact(s.max(1))
                .zip(yb.chunks_exact_mut(s.max(1)))
                .enumerate()
            {
                let ch = gidx * cg + ci;
                let wv = if w.is_empty() { T::one_val() } else { w[ch] };
                let bv = if b.is_empty() { T::zero_val() } else { b[ch] };
                let a = rs * wv;
                let off = bv - sm * a;
                for (o, &v) in yc.iter_mut().zip(xc) {
                    *o = (v - k0) * a + off;
                }
            }
        }
    };
    let blocks = n * groups;
    #[cfg(feature = "rayon")]
    if blocks > 1 && worth_threads(total, COST) {
        let per = blocks.div_ceil(64).max(8192usize.div_ceil(block)).max(1);
        x.par_chunks(per * block)
            .zip(y.par_chunks_mut(per * block))
            .zip(mean.par_chunks_mut(per).zip(rstd.par_chunks_mut(per)))
            .enumerate()
            .for_each(|(t, ((xc, yc), (mc, rc)))| body(t * per, xc, yc, mc, rc));
        return Ok(());
    }
    let _ = blocks;
    body(0, x, y, mean, rstd);
    Ok(())
}

fn check_group<T>(c: usize, groups: usize, w: &[T], b: &[T]) -> Result<()> {
    if groups == 0 || c % groups != 0 {
        return Err(bad(format!(
            "{c} channels do not split into {groups} groups"
        )));
    }
    for (name, len) in [("weight", w.len()), ("bias", b.len())] {
        if len != 0 && len != c {
            return Err(bad(format!("{name} has {len} values, expected {c}")));
        }
    }
    Ok(())
}

/// Gradients of [`group_norm_forward`]; `gw` and `gb` (per channel) are written when not empty.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_backward<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    groups: usize,
    w: &[T],
    x: &[T],
    mean: &[T],
    rstd: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
    gb: &mut [T],
) -> Result<()> {
    let total = product(&[n, c, s])?;
    check_group(c, groups, w, gw)?;
    check_group(c, groups, w, gb)?;
    check_lens(total, &[("x", x.len()), ("g", g.len()), ("gx", gx.len())])?;
    check_lens(n * groups, &[("mean", mean.len()), ("rstd", rstd.len())])?;
    let cg = c / groups;
    let block = cg * s;
    gw.iter_mut()
        .chain(gb.iter_mut())
        .for_each(|v| *v = T::zero_val());
    if total == 0 {
        return Ok(());
    }
    let (want_w, want_b) = (!gw.is_empty(), !gb.is_empty());
    let nn = T::from_f64(block as f64);
    // Per (n, group): the per-channel sums of g and g * xhat give dw, db and dx.
    let body = |first: usize,
                x: &[T],
                mean: &[T],
                rstd: &[T],
                g: &[T],
                gx: &mut [T],
                pw: &mut [T],
                pb: &mut [T]| {
        let blocks = x
            .chunks_exact(block)
            .zip(g.chunks_exact(block))
            .zip(gx.chunks_exact_mut(block));
        for (k, (((xb, gb_), ob), (&mu, &rs))) in blocks.zip(mean.iter().zip(rstd)).enumerate() {
            let gidx = (first + k) % groups;
            let mut s1 = T::zero_val();
            let mut s2 = T::zero_val();
            for (ci, (xc, gc)) in xb
                .chunks_exact(s.max(1))
                .zip(gb_.chunks_exact(s.max(1)))
                .enumerate()
            {
                let ch = gidx * cg + ci;
                let wv = if w.is_empty() { T::one_val() } else { w[ch] };
                // 8 lanes (the loop here was one value at a time)
                let (sg, sgx) = T::dot_sums(xc, gc, mu);
                let sgx = sgx * rs;
                s1 += sg * wv;
                s2 += sgx * wv;
                if want_w {
                    pw[ch] += sgx;
                }
                if want_b {
                    pb[ch] += sg;
                }
            }
            let (m1, m2) = (s1 / nn, s2 / nn);
            let it = xb
                .chunks_exact(s.max(1))
                .zip(gb_.chunks_exact(s.max(1)))
                .zip(ob.chunks_exact_mut(s.max(1)));
            for (ci, ((xc, gc), oc)) in it.enumerate() {
                let ch = gidx * cg + ci;
                let wv = if w.is_empty() { T::one_val() } else { w[ch] };
                for ((o, &xv), &gv) in oc.iter_mut().zip(xc).zip(gc) {
                    let xh = (xv - mu) * rs;
                    *o = rs * (gv * wv - m1 - xh * m2);
                }
            }
        }
    };
    let blocks = n * groups;
    let per = blocks
        .div_ceil(64)
        .max(8192usize.div_ceil(block.max(1)))
        .max(1);
    let tasks = blocks.div_ceil(per);
    let mut pw = vec![T::zero_val(); if want_w { tasks * c } else { 0 }];
    let mut pb = vec![T::zero_val(); if want_b { tasks * c } else { 0 }];
    #[cfg(feature = "rayon")]
    let parallel = blocks > 1 && worth_threads(total, COST);
    #[cfg(not(feature = "rayon"))]
    let parallel = false;
    if parallel {
        #[cfg(feature = "rayon")]
        {
            let pwc: Vec<&mut [T]> = if want_w {
                pw.chunks_mut(c).collect()
            } else {
                (0..tasks).map(|_| &mut [][..]).collect()
            };
            let pbc: Vec<&mut [T]> = if want_b {
                pb.chunks_mut(c).collect()
            } else {
                (0..tasks).map(|_| &mut [][..]).collect()
            };
            x.par_chunks(per * block)
                .zip(mean.par_chunks(per).zip(rstd.par_chunks(per)))
                .zip(
                    g.par_chunks(per * block)
                        .zip(gx.par_chunks_mut(per * block)),
                )
                .zip(pwc.into_par_iter().zip(pbc.into_par_iter()))
                .enumerate()
                .for_each(|(t, (((xc, (mc, rc)), (gc, oc)), (a, bb)))| {
                    body(t * per, xc, mc, rc, gc, oc, a, bb)
                });
        }
    } else {
        let mut a = vec![T::zero_val(); if want_w { c } else { 0 }];
        let mut bb = vec![T::zero_val(); if want_b { c } else { 0 }];
        body(0, x, mean, rstd, g, gx, &mut a, &mut bb);
        pw = a;
        pb = bb;
    }
    for (out, parts) in [(gw, &pw), (gb, &pb)] {
        if out.is_empty() {
            continue;
        }
        for part in parts.chunks_exact(c) {
            for (o, &v) in out.iter_mut().zip(part) {
                *o += v;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- BatchNorm

/// BatchNorm in training mode on `x` of shape `(n, c, s)`: statistics per channel over `n * s`
/// values. Writes `y`, the batch `mean` and `invstd` (from the biased variance) and updates
/// `running_mean` and `running_var` (unbiased variance) with `momentum` when they are not empty.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_train_forward<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    eps: T,
    momentum: T,
    w: &[T],
    b: &[T],
    x: &[T],
    y: &mut [T],
    mean: &mut [T],
    invstd: &mut [T],
    running_mean: &mut [T],
    running_var: &mut [T],
) -> Result<()> {
    let total = product(&[n, c, s])?;
    check_lens(total, &[("x", x.len()), ("y", y.len())])?;
    check_lens(c, &[("mean", mean.len()), ("invstd", invstd.len())])?;
    for (name, len) in [
        ("weight", w.len()),
        ("bias", b.len()),
        ("running_mean", running_mean.len()),
        ("running_var", running_var.len()),
    ] {
        if len != 0 && len != c {
            return Err(bad(format!("{name} has {len} values, expected {c}")));
        }
    }
    let m = n * s;
    if m <= 1 && total > 0 {
        return Err(bad(format!(
            "expected more than 1 value per channel when training, got {m}"
        )));
    }
    // Sums of x - shift (shift: each channel's first value) per channel, in one pass.
    let shift: Vec<T> = (0..c).map(|ch| x[ch * s]).collect();
    let (sd, sq) = channel_sums(n, c, s, x, x, &shift, false);
    for ch in 0..c {
        let k = shift[ch].to_f64();
        let mu = k + sd[ch] / m as f64;
        let dev = (sq[ch] - sd[ch] * sd[ch] / m as f64).max(0.0);
        let var = dev / m as f64;
        mean[ch] = T::from_f64(mu);
        invstd[ch] = T::from_f64(1.0 / (var + eps.to_f64()).sqrt());
        if !running_mean.is_empty() {
            let mo = momentum.to_f64();
            running_mean[ch] = T::from_f64((1.0 - mo) * running_mean[ch].to_f64() + mo * mu);
        }
        if !running_var.is_empty() {
            let mo = momentum.to_f64();
            let unbiased = dev / (m as f64 - 1.0);
            running_var[ch] = T::from_f64((1.0 - mo) * running_var[ch].to_f64() + mo * unbiased);
        }
    }
    apply_affine(n, c, s, w, b, mean, invstd, x, y);
    Ok(())
}

/// Samples per task for per-channel work on `(n, c, s)`: at least 8192 values, at most 64 tasks;
/// it depends on the shape only, so sums do not depend on the number of threads.
fn samples_per_task(n: usize, plane: usize) -> usize {
    n.div_ceil(64).max(8192usize.div_ceil(plane.max(1))).max(1)
}

/// Per channel of `(n, c, s)`: `sum(a - k)` and `sum((a - k) * (b - k))` with `k = shift[ch]`
/// (`products = false`: `b` is `a`, giving the sum of squares), or with `products = true`
/// `sum(b)` and `sum(b * (a - k))`. One pass, 8 lanes in `T` per block, totals in `f64`.
#[allow(clippy::too_many_arguments)]
fn channel_sums<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    a: &[T],
    b: &[T],
    shift: &[T],
    products: bool,
) -> (Vec<f64>, Vec<f64>) {
    let plane = c * s;
    if s == 1 && c >= 64 {
        return columns_sums(n, c, a, b, shift, products);
    }
    let per = samples_per_task(n, plane);
    let task = |i0: usize| -> (Vec<f64>, Vec<f64>) {
        let mut s1 = vec![0.0f64; c];
        let mut s2 = vec![0.0f64; c];
        for i in i0..(i0 + per).min(n) {
            let pa = &a[i * plane..(i + 1) * plane];
            let pb = &b[i * plane..(i + 1) * plane];
            if s == 1 {
                for (ch, (&va, &vb)) in pa.iter().zip(pb).enumerate() {
                    let d = va - shift[ch];
                    if products {
                        s1[ch] += vb.to_f64();
                        s2[ch] += (vb * d).to_f64();
                    } else {
                        s1[ch] += d.to_f64();
                        s2[ch] += (d * d).to_f64();
                    }
                }
                continue;
            }
            for (ch, (ba, bb)) in pa.chunks_exact(s).zip(pb.chunks_exact(s)).enumerate() {
                let k = shift[ch];
                let (t1, t2) = if products {
                    T::dot_sums(ba, bb, k)
                } else {
                    T::shifted_sums(ba, k)
                };
                s1[ch] += t1.to_f64();
                s2[ch] += t2.to_f64();
            }
        }
        (s1, s2)
    };
    let starts: Vec<usize> = (0..n).step_by(per).collect();
    #[cfg(feature = "rayon")]
    let parts: Vec<(Vec<f64>, Vec<f64>)> = if starts.len() > 1 && worth_threads(n * plane, COST) {
        starts.par_iter().map(|&i| task(i)).collect()
    } else {
        starts.iter().map(|&i| task(i)).collect()
    };
    #[cfg(not(feature = "rayon"))]
    let parts: Vec<(Vec<f64>, Vec<f64>)> = starts.iter().map(|&i| task(i)).collect();
    let mut s1 = vec![0.0f64; c];
    let mut s2 = vec![0.0f64; c];
    for (p1, p2) in parts {
        for ch in 0..c {
            s1[ch] += p1[ch];
            s2[ch] += p2[ch];
        }
    }
    (s1, s2)
}

/// [`channel_sums`] of a `(n, c)` layout with many channels: tasks own blocks of whole channels
/// (columns), so no per-task partial sums need merging. Each block runs down the rows with 8 `T`
/// lanes across its channels, folding into `f64` every 256 rows; blocks and folds come from the
/// shape only.
fn columns_sums<T: KernelFloat>(
    n: usize,
    c: usize,
    a: &[T],
    b: &[T],
    shift: &[T],
    products: bool,
) -> (Vec<f64>, Vec<f64>) {
    const FOLD_ROWS: usize = 256;
    let width = c.div_ceil(64).max(64).div_ceil(8) * 8;
    let block = |c0: usize, s1: &mut [f64], s2: &mut [f64]| {
        columns_block_any(n, c, c0, FOLD_ROWS, a, b, shift, products, s1, s2);
    };
    let mut s1 = vec![0.0f64; c];
    let mut s2 = vec![0.0f64; c];
    #[cfg(feature = "rayon")]
    if c > width && worth_threads(n * c, COST) {
        s1.par_chunks_mut(width)
            .zip(s2.par_chunks_mut(width))
            .enumerate()
            .for_each(|(i, (p1, p2))| block(i * width, p1, p2));
        return (s1, s2);
    }
    for (i, (p1, p2)) in s1.chunks_mut(width).zip(s2.chunks_mut(width)).enumerate() {
        block(i * width, p1, p2);
    }
    (s1, s2)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn columns_block<T: KernelFloat>(
    n: usize,
    c: usize,
    c0: usize,
    fold_rows: usize,
    a: &[T],
    b: &[T],
    shift: &[T],
    products: bool,
    s1: &mut [f64],
    s2: &mut [f64],
) {
    let w = s1.len();
    let k = &shift[c0..c0 + w];
    let mut t1 = vec![T::zero_val(); w];
    let mut t2 = vec![T::zero_val(); w];
    let mut r0 = 0;
    while r0 < n {
        let r1 = (r0 + fold_rows).min(n);
        for i in r0..r1 {
            let ra = &a[i * c + c0..i * c + c0 + w];
            let rb = &b[i * c + c0..i * c + c0 + w];
            if products {
                for ((((u1, u2), &va), &vb), &kv) in
                    t1.iter_mut().zip(t2.iter_mut()).zip(ra).zip(rb).zip(k)
                {
                    *u1 += vb;
                    *u2 += vb * (va - kv);
                }
            } else {
                for (((u1, u2), &va), &kv) in t1.iter_mut().zip(t2.iter_mut()).zip(ra).zip(k) {
                    let d = va - kv;
                    *u1 += d;
                    *u2 += d * d;
                }
            }
        }
        for ((o1, o2), (u1, u2)) in s1
            .iter_mut()
            .zip(s2.iter_mut())
            .zip(t1.iter_mut().zip(t2.iter_mut()))
        {
            *o1 += u1.to_f64();
            *o2 += u2.to_f64();
            *u1 = T::zero_val();
            *u2 = T::zero_val();
        }
        r0 = r1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn columns_block_avx2<T: KernelFloat>(
    n: usize,
    c: usize,
    c0: usize,
    fold_rows: usize,
    a: &[T],
    b: &[T],
    shift: &[T],
    products: bool,
    s1: &mut [f64],
    s2: &mut [f64],
) {
    columns_block(n, c, c0, fold_rows, a, b, shift, products, s1, s2);
}

#[allow(clippy::too_many_arguments)]
fn columns_block_any<T: KernelFloat>(
    n: usize,
    c: usize,
    c0: usize,
    fold_rows: usize,
    a: &[T],
    b: &[T],
    shift: &[T],
    products: bool,
    s1: &mut [f64],
    s2: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cells::use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { columns_block_avx2(n, c, c0, fold_rows, a, b, shift, products, s1, s2) };
        return;
    }
    columns_block(n, c, c0, fold_rows, a, b, shift, products, s1, s2);
}

/// BatchNorm with given statistics (evaluation): `y = (x - mean) * invstd * w + b`.
#[allow(clippy::too_many_arguments)]
pub fn apply_affine<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    w: &[T],
    b: &[T],
    mean: &[T],
    invstd: &[T],
    x: &[T],
    y: &mut [T],
) {
    #[cfg(not(feature = "rayon"))]
    let _ = n;
    let plane = c * s;
    let coef: Vec<(T, T)> = (0..c)
        .map(|ch| {
            let wv = if w.is_empty() { T::one_val() } else { w[ch] };
            let bv = if b.is_empty() { T::zero_val() } else { b[ch] };
            let a = invstd[ch] * wv;
            (a, bv - mean[ch] * a)
        })
        .collect();
    let body = |xp: &[T], yp: &mut [T]| {
        if s == 1 {
            for ((o, &v), &(a, off)) in yp.iter_mut().zip(xp).zip(&coef) {
                *o = v * a + off;
            }
            return;
        }
        for ((xc, yc), &(a, off)) in xp.chunks_exact(s).zip(yp.chunks_exact_mut(s)).zip(&coef) {
            for (o, &v) in yc.iter_mut().zip(xc) {
                *o = v * a + off;
            }
        }
    };
    if plane == 0 {
        return;
    }
    #[cfg(feature = "rayon")]
    let group = samples_per_task(n, plane) * plane;
    let run = |xg: &[T], yg: &mut [T]| {
        for (xp, yp) in xg.chunks_exact(plane).zip(yg.chunks_exact_mut(plane)) {
            body(xp, yp);
        }
    };
    #[cfg(feature = "rayon")]
    if n > 1 && worth_threads(n * plane, COST) {
        x.par_chunks(group)
            .zip(y.par_chunks_mut(group))
            .for_each(|(xg, yg)| run(xg, yg));
        return;
    }
    run(x, y);
}

/// Gradients of BatchNorm. With `training`, `mean` and `invstd` are the batch statistics and the
/// input gradient includes their dependence on `x`; otherwise they are the running statistics.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_backward<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    training: bool,
    w: &[T],
    x: &[T],
    mean: &[T],
    invstd: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
    gb: &mut [T],
) -> Result<()> {
    let total = product(&[n, c, s])?;
    check_lens(total, &[("x", x.len()), ("g", g.len()), ("gx", gx.len())])?;
    check_lens(c, &[("mean", mean.len()), ("invstd", invstd.len())])?;
    for (name, len) in [("weight", w.len()), ("gw", gw.len()), ("gb", gb.len())] {
        if len != 0 && len != c {
            return Err(bad(format!("{name} has {len} values, expected {c}")));
        }
    }
    let m = (n * s) as f64;
    // Per channel: sum(g) and sum(g * xhat), in one pass.
    let (sg, sgd) = channel_sums(n, c, s, x, g, mean, true);
    let st: Vec<(f64, f64)> = (0..c)
        .map(|ch| (sg[ch], sgd[ch] * invstd[ch].to_f64()))
        .collect();
    for ch in 0..c {
        if !gw.is_empty() {
            gw[ch] = T::from_f64(st[ch].1);
        }
        if !gb.is_empty() {
            gb[ch] = T::from_f64(st[ch].0);
        }
    }
    let plane = c * s;
    if plane == 0 {
        return Ok(());
    }
    // dx = a * (g - m1 - (x - mean) * k) per channel, with a = w * invstd, m1 = sum(g) / m and
    // k = invstd * sum(g xhat) / m in training; dx = a * g otherwise.
    let coef: Vec<(T, T, T, T)> = (0..c)
        .map(|ch| {
            let wv = if w.is_empty() { T::one_val() } else { w[ch] };
            let a = wv * invstd[ch];
            if training {
                let m1 = T::from_f64(st[ch].0 / m);
                let k = invstd[ch] * T::from_f64(st[ch].1 / m);
                (a, m1, mean[ch], k)
            } else {
                (a, T::zero_val(), T::zero_val(), T::zero_val())
            }
        })
        .collect();
    let body = |xp: &[T], gp: &[T], op: &mut [T]| {
        if s == 1 {
            for (((o, &xv), &gv), &(a, m1, mu, k)) in op.iter_mut().zip(xp).zip(gp).zip(&coef) {
                *o = a * (gv - m1 - (xv - mu) * k);
            }
            return;
        }
        let it = xp
            .chunks_exact(s)
            .zip(gp.chunks_exact(s))
            .zip(op.chunks_exact_mut(s));
        for (((xc, gc), oc), &(a, m1, mu, k)) in it.zip(&coef) {
            for ((o, &xv), &gv) in oc.iter_mut().zip(xc).zip(gc) {
                *o = a * (gv - m1 - (xv - mu) * k);
            }
        }
    };
    #[cfg(feature = "rayon")]
    let group = samples_per_task(n, plane) * plane;
    let run = |xg: &[T], gg: &[T], og: &mut [T]| {
        let it = xg
            .chunks_exact(plane)
            .zip(gg.chunks_exact(plane))
            .zip(og.chunks_exact_mut(plane));
        for ((xp, gp), op) in it {
            body(xp, gp, op);
        }
    };
    #[cfg(feature = "rayon")]
    if n > 1 && worth_threads(total, COST) {
        x.par_chunks(group)
            .zip(g.par_chunks(group))
            .zip(gx.par_chunks_mut(group))
            .for_each(|((xg, gg), og)| run(xg, gg, og));
        return Ok(());
    }
    run(x, g, gx);
    Ok(())
}

// ---------------------------------------------------------------- LocalResponseNorm

/// Window of channels for output channel `ch`, as PyTorch pads (size / 2 before, (size - 1) / 2
/// after) and averages over `size` with the padding counted.
#[inline(always)]
fn window(ch: usize, c: usize, size: usize) -> (usize, usize) {
    let lo = ch.saturating_sub(size / 2);
    let hi = (ch + (size - 1) / 2).min(c - 1);
    (lo, hi)
}

/// `div[ch] = k + alpha / size * sum of x^2 over the window`, for one sample of `(c, s)`.
fn lrn_div<T: KernelFloat>(
    c: usize,
    s: usize,
    size: usize,
    alpha: T,
    k: T,
    x: &[T],
    div: &mut [T],
) {
    let a = alpha / T::from_f64(size as f64);
    for ch in 0..c {
        let (lo, hi) = window(ch, c, size);
        let d = &mut div[ch * s..(ch + 1) * s];
        d.iter_mut().for_each(|v| *v = T::zero_val());
        for cc in lo..=hi {
            for (o, &v) in d.iter_mut().zip(&x[cc * s..(cc + 1) * s]) {
                *o += v * v;
            }
        }
        d.iter_mut().for_each(|v| *v = k + a * *v);
    }
}

fn check_lrn(n: usize, c: usize, s: usize, size: usize, lens: &[(&str, usize)]) -> Result<usize> {
    if size == 0 {
        return Err(bad("LocalResponseNorm size must be positive".into()));
    }
    let total = product(&[n, c, s])?;
    check_lens(total, lens)?;
    Ok(total)
}

/// LocalResponseNorm across channels of `x` shaped `(n, c, s)`: `y = x / div^beta`.
#[allow(clippy::too_many_arguments)]
pub fn lrn_forward<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    size: usize,
    alpha: T,
    beta: T,
    k: T,
    x: &[T],
    y: &mut [T],
) -> Result<()> {
    let total = check_lrn(n, c, s, size, &[("x", x.len()), ("y", y.len())])?;
    let plane = c * s;
    if total == 0 {
        return Ok(());
    }
    let body = |xp: &[T], yp: &mut [T]| {
        lrn_div(c, s, size, alpha, k, xp, yp);
        for (o, &v) in yp.iter_mut().zip(xp) {
            *o = v / o.powf_val(beta);
        }
    };
    #[cfg(feature = "rayon")]
    if n > 1 && worth_threads(total, LRN_COST) {
        x.par_chunks(plane)
            .zip(y.par_chunks_mut(plane))
            .for_each(|(xp, yp)| body(xp, yp));
        return Ok(());
    }
    for (xp, yp) in x.chunks_exact(plane).zip(y.chunks_exact_mut(plane)) {
        body(xp, yp);
    }
    Ok(())
}

/// Gradient of [`lrn_forward`]:
/// `dx_j = g_j div_j^-beta - 2 alpha beta / size * x_j * sum over windows containing j of
/// g_c x_c div_c^(-beta - 1)`.
#[allow(clippy::too_many_arguments)]
pub fn lrn_backward<T: KernelFloat>(
    n: usize,
    c: usize,
    s: usize,
    size: usize,
    alpha: T,
    beta: T,
    k: T,
    x: &[T],
    g: &[T],
    gx: &mut [T],
) -> Result<()> {
    let total = check_lrn(
        n,
        c,
        s,
        size,
        &[("x", x.len()), ("g", g.len()), ("gx", gx.len())],
    )?;
    let plane = c * s;
    if total == 0 {
        return Ok(());
    }
    let coef = T::from_f64(2.0) * alpha * beta / T::from_f64(size as f64);
    let body = |xp: &[T], gp: &[T], op: &mut [T]| {
        let mut div = vec![T::zero_val(); plane];
        lrn_div(c, s, size, alpha, k, xp, &mut div);
        // t = g x div^(-beta-1), then dx = g div^-beta - coef x * (sum of t over c with j in W(c)).
        let mut t = vec![T::zero_val(); plane];
        for ((o, (&gv, &xv)), &d) in t.iter_mut().zip(gp.iter().zip(xp)).zip(&div) {
            *o = gv * xv * d.powf_val(-beta - T::one_val());
        }
        for j in 0..c {
            // channels c with j in W(c): c in [j - (size - 1) / 2, j + size / 2]
            let lo = j.saturating_sub((size - 1) / 2);
            let hi = (j + size / 2).min(c - 1);
            let o = &mut op[j * s..(j + 1) * s];
            for ((ov, &gv), &d) in o
                .iter_mut()
                .zip(&gp[j * s..(j + 1) * s])
                .zip(&div[j * s..(j + 1) * s])
            {
                *ov = gv / d.powf_val(beta);
            }
            for cc in lo..=hi {
                for ((ov, &tv), &xv) in o
                    .iter_mut()
                    .zip(&t[cc * s..(cc + 1) * s])
                    .zip(&xp[j * s..(j + 1) * s])
                {
                    *ov -= coef * xv * tv;
                }
            }
        }
    };
    #[cfg(feature = "rayon")]
    if n > 1 && worth_threads(total, LRN_COST) {
        x.par_chunks(plane)
            .zip(g.par_chunks(plane))
            .zip(gx.par_chunks_mut(plane))
            .for_each(|((xp, gp), op)| body(xp, gp, op));
        return Ok(());
    }
    for ((xp, gp), op) in x
        .chunks_exact(plane)
        .zip(g.chunks_exact(plane))
        .zip(gx.chunks_exact_mut(plane))
    {
        body(xp, gp, op);
    }
    Ok(())
}

// ---------------------------------------------------------------- WeightNorm

/// Weight normalization over rows (PyTorch's `dim=0`): `w_r = v_r * g_r / ||v_r||`. Writes the
/// row norms for the backward pass.
pub fn weight_norm_forward<T: KernelFloat>(
    rows: usize,
    cols: usize,
    v: &[T],
    g: &[T],
    w: &mut [T],
    norms: &mut [T],
) -> Result<()> {
    let total = product(&[rows, cols])?;
    check_lens(total, &[("v", v.len()), ("w", w.len())])?;
    check_lens(rows, &[("g", g.len()), ("norms", norms.len())])?;
    if total == 0 {
        norms.iter_mut().for_each(|v| *v = T::zero_val());
        return Ok(());
    }
    let it = v
        .chunks_exact(cols)
        .zip(w.chunks_exact_mut(cols))
        .zip(g.iter().zip(norms.iter_mut()));
    for ((vr, wr), (&gv, nr)) in it {
        let mut acc = [T::zero_val(); 8];
        let ch = vr.chunks_exact(8);
        let tail = ch.remainder();
        for c8 in ch {
            for (a, &q) in acc.iter_mut().zip(c8) {
                *a += q * q;
            }
        }
        let nv = tail.iter().fold(fold(acc), |a, &q| a + q * q).sqrt_val();
        *nr = nv;
        let sc = gv / nv;
        for (o, &q) in wr.iter_mut().zip(vr) {
            *o = q * sc;
        }
    }
    Ok(())
}

/// Gradients of [`weight_norm_forward`] from the weight gradient `gw`:
/// `dg_r = (gw_r . v_r) / ||v_r||`, `dv_r = g_r / ||v_r|| * (gw_r - v_r * dg_r / ||v_r||)`.
#[allow(clippy::too_many_arguments)]
pub fn weight_norm_backward<T: KernelFloat>(
    rows: usize,
    cols: usize,
    v: &[T],
    g: &[T],
    norms: &[T],
    gw: &[T],
    gv: &mut [T],
    gg: &mut [T],
) -> Result<()> {
    let total = product(&[rows, cols])?;
    check_lens(total, &[("v", v.len()), ("gw", gw.len()), ("gv", gv.len())])?;
    check_lens(
        rows,
        &[("g", g.len()), ("norms", norms.len()), ("gg", gg.len())],
    )?;
    if total == 0 {
        gg.iter_mut().for_each(|v| *v = T::zero_val());
        return Ok(());
    }
    let it = v
        .chunks_exact(cols)
        .zip(gw.chunks_exact(cols))
        .zip(gv.chunks_exact_mut(cols));
    for (((vr, gwr), gvr), ((&gr, &nr), ggr)) in it.zip(g.iter().zip(norms).zip(gg.iter_mut())) {
        let mut dot = T::zero_val();
        for (&a, &b) in vr.iter().zip(gwr) {
            dot += a * b;
        }
        let d = dot / nr;
        *ggr = d;
        let sc = gr / nr;
        let c2 = d / nr;
        for ((o, &a), &b) in gvr.iter_mut().zip(vr).zip(gwr) {
            *o = sc * (b - a * c2);
        }
    }
    Ok(())
}
