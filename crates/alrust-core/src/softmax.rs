// SPDX-License-Identifier: MIT OR Apache-2.0
//! Softmax and log-softmax over rows, with an input scale (B2 backfill).
//!
//! `z = scale * x`; softmax `y = exp(z - max z) / sum exp(z - max z)`, log-softmax
//! `y = z - max z - log sum exp(z - max z)`. The scale serves Gumbel-softmax (`1 / tau`). The
//! backward pass works from the output: softmax `dx = scale * y * (g - sum(g * y))`, log-softmax
//! `dx = scale * (g - exp(y) * sum(g))`. A row that holds NaN gives NaN, as in PyTorch.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::cells::use_avx2;
#[cfg(feature = "rayon")]
use crate::cells::worth_threads;
use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// Rough operations per value (an `exp` each), for [`worth_threads`].
#[cfg(feature = "rayon")]
const COST: usize = 8;
/// Fewest values in one task.
#[cfg(feature = "rayon")]
const TASK_VALUES: usize = 4096;

#[inline(always)]
fn fold<T: KernelFloat>(acc: [T; 8]) -> T {
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

#[inline(always)]
fn row_max<T: KernelFloat>(x: &[T]) -> T {
    let mut m = [T::from_f64(f64::NEG_INFINITY); 8];
    let c = x.chunks_exact(8);
    let tail = c.remainder();
    for ch in c {
        for (r, &v) in m.iter_mut().zip(ch) {
            *r = if v > *r { v } else { *r };
        }
    }
    let mut r = m[0];
    for &v in m[1..].iter().chain(tail) {
        r = if v > r { v } else { r };
    }
    r
}

#[inline(always)]
fn forward_row<T: KernelFloat>(log: bool, scale: T, x: &[T], y: &mut [T]) {
    let m = row_max(x) * scale;
    let mut acc = [T::zero_val(); 8];
    let n8 = x.len() / 8 * 8;
    for (xc, yc) in x[..n8].chunks_exact(8).zip(y[..n8].chunks_exact_mut(8)) {
        for ((a, &v), o) in acc.iter_mut().zip(xc).zip(yc.iter_mut()) {
            let e = (v * scale - m).exp_fast();
            *o = e;
            *a += e;
        }
    }
    let mut s = fold(acc);
    for (o, &v) in y[n8..].iter_mut().zip(&x[n8..]) {
        let e = (v * scale - m).exp_fast();
        *o = e;
        s += e;
    }
    // A NaN anywhere makes the sum NaN, and so the whole row, as in PyTorch.
    if log {
        let c = m + s.ln_val();
        for (o, &v) in y.iter_mut().zip(x) {
            *o = v * scale - c;
        }
    } else {
        let r = T::one_val() / s;
        for o in y.iter_mut() {
            *o *= r;
        }
    }
}

#[inline(always)]
fn backward_row<T: KernelFloat>(log: bool, scale: T, y: &[T], g: &[T], gx: &mut [T]) {
    let mut acc = [T::zero_val(); 8];
    let n8 = y.len() / 8 * 8;
    if log {
        for gc in g[..n8].chunks_exact(8) {
            for (a, &v) in acc.iter_mut().zip(gc) {
                *a += v;
            }
        }
        let s = g[n8..].iter().fold(fold(acc), |a, &v| a + v);
        for ((o, &yv), &gv) in gx.iter_mut().zip(y).zip(g) {
            *o = scale * (gv - yv.exp_fast() * s);
        }
    } else {
        for (yc, gc) in y[..n8].chunks_exact(8).zip(g[..n8].chunks_exact(8)) {
            for ((a, &p), &q) in acc.iter_mut().zip(yc).zip(gc) {
                *a += p * q;
            }
        }
        let s = y[n8..]
            .iter()
            .zip(&g[n8..])
            .fold(fold(acc), |a, (&p, &q)| a + p * q);
        for ((o, &yv), &gv) in gx.iter_mut().zip(y).zip(g) {
            *o = scale * yv * (gv - s);
        }
    }
}

#[inline(always)]
fn rows_fwd<T: KernelFloat>(width: usize, log: bool, scale: T, x: &[T], y: &mut [T]) {
    for (xr, yr) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
        forward_row(log, scale, xr, yr);
    }
}

#[inline(always)]
fn rows_bwd<T: KernelFloat>(width: usize, log: bool, scale: T, y: &[T], g: &[T], gx: &mut [T]) {
    let it = y.chunks_exact(width).zip(g.chunks_exact(width));
    for ((yr, gr), o) in it.zip(gx.chunks_exact_mut(width)) {
        backward_row(log, scale, yr, gr, o);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn rows_fwd_avx2<T: KernelFloat>(width: usize, log: bool, scale: T, x: &[T], y: &mut [T]) {
    rows_fwd(width, log, scale, x, y);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn rows_bwd_avx2<T: KernelFloat>(
    width: usize,
    log: bool,
    scale: T,
    y: &[T],
    g: &[T],
    gx: &mut [T],
) {
    rows_bwd(width, log, scale, y, g, gx);
}

fn fwd_any<T: KernelFloat>(width: usize, log: bool, scale: T, x: &[T], y: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { rows_fwd_avx2(width, log, scale, x, y) };
        return;
    }
    rows_fwd(width, log, scale, x, y);
}

fn bwd_any<T: KernelFloat>(width: usize, log: bool, scale: T, y: &[T], g: &[T], gx: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { rows_bwd_avx2(width, log, scale, y, g, gx) };
        return;
    }
    rows_bwd(width, log, scale, y, g, gx);
}

fn check(rows: usize, width: usize, lens: &[(&str, usize)]) -> Result<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| AlRustError::InvalidShape("shape overflows".into()))?;
    if width == 0 && rows > 0 {
        return Err(AlRustError::InvalidShape("softmax over zero values".into()));
    }
    for &(name, len) in lens {
        if len != n {
            return Err(AlRustError::InvalidShape(format!(
                "{name} has {len} values, expected {rows} x {width}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "rayon")]
fn rows_per_task(rows: usize, width: usize) -> usize {
    TASK_VALUES
        .div_ceil(width.max(1))
        .max(rows.div_ceil(64))
        .max(1)
}

/// Softmax (or log-softmax) of `scale * x` over each row of `width` values.
pub fn softmax_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    log: bool,
    scale: T,
    x: &[T],
    y: &mut [T],
) -> Result<()> {
    check(rows, width, &[("x", x.len()), ("y", y.len())])?;
    if rows == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if rows > 1 && worth_threads(x.len(), COST) {
        let step = rows_per_task(rows, width) * width;
        x.par_chunks(step)
            .zip(y.par_chunks_mut(step))
            .for_each(|(xc, yc)| fwd_any(width, log, scale, xc, yc));
        return Ok(());
    }
    fwd_any(width, log, scale, x, y);
    Ok(())
}

/// Gradient of [`softmax_forward`] from its output `y` and the output gradient `g`.
pub fn softmax_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    log: bool,
    scale: T,
    y: &[T],
    g: &[T],
    gx: &mut [T],
) -> Result<()> {
    check(
        rows,
        width,
        &[("y", y.len()), ("g", g.len()), ("gx", gx.len())],
    )?;
    if rows == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if rows > 1 && worth_threads(y.len(), if log { COST } else { 2 }) {
        let step = rows_per_task(rows, width) * width;
        y.par_chunks(step)
            .zip(g.par_chunks(step))
            .zip(gx.par_chunks_mut(step))
            .for_each(|((yc, gc), oc)| bwd_any(width, log, scale, yc, gc, oc));
        return Ok(());
    }
    bwd_any(width, log, scale, y, g, gx);
    Ok(())
}
