// SPDX-License-Identifier: MIT OR Apache-2.0
//! RMSNorm over the last dimension (Zhang and Sennrich, 2019), forward and backward in one pass.
//!
//! `y = x * r * w` per row, with `r = 1 / sqrt(mean(x^2) + eps)` and an optional weight `w`.
//! The forward pass returns `r` of every row for the backward pass:
//! `dx = r * (g * w - x * r^2 * mean(g * w * x))` and `dw = sum over rows of g * x * r`.
//!
//! PyTorch's CPU `rms_norm` is several separate operations (square, mean, add, rsqrt, two
//! multiplications); here each row is read once for the sum of squares and once more to write
//! the output, while it is still in cache.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::cells::use_avx2;
use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// Fewer values than this (rows times width) always run on the calling thread.
pub const RMS_NORM_PAR_THRESHOLD: usize = 1 << 18;

/// True if a call of this size may use several threads.
pub fn rms_norm_may_parallelize(rows: usize, width: usize) -> bool {
    cfg!(feature = "rayon") && rows > 1 && rows.saturating_mul(width) >= RMS_NORM_PAR_THRESHOLD
}

fn check(rows: usize, width: usize, lens: &[(&str, usize, usize)]) -> Result<()> {
    for &(name, got, want) in lens {
        if got != want {
            return Err(AlRustError::InvalidShape(format!(
                "{name} has {got} values, expected {want} for {rows} rows of {width}"
            )));
        }
    }
    Ok(())
}

/// Rows per parallel task. It depends on the shape only, not on the number of threads, so the
/// weight gradient (a sum of per-task parts) is the same on any number of threads. At most 64
/// tasks.
#[cfg(feature = "rayon")]
fn rows_per_task(rows: usize, width: usize) -> usize {
    let min_rows = (RMS_NORM_PAR_THRESHOLD / 4).div_ceil(width.max(1));
    rows.div_ceil(64).max(min_rows).max(1)
}

/// Adds the eight lanes of an accumulator in a fixed order.
#[inline(always)]
fn fold<T: KernelFloat>(acc: [T; 8]) -> T {
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// Sum of squares of a row, in eight independent lanes so that it vectorizes.
#[inline(always)]
fn sum_sq<T: KernelFloat>(x: &[T]) -> T {
    let mut acc = [T::zero_val(); 8];
    let chunks = x.chunks_exact(8);
    let tail = chunks.remainder();
    for c in chunks {
        let c: &[T; 8] = c.try_into().expect("chunks of eight");
        for l in 0..8 {
            acc[l] += c[l] * c[l];
        }
    }
    tail.iter().fold(fold(acc), |s, &v| s + v * v)
}

/// Sum of `a * b * c` over a row (`b` may be empty, meaning ones), in eight lanes.
#[inline(always)]
fn dot3<T: KernelFloat>(a: &[T], b: &[T], c: &[T]) -> T {
    let mut acc = [T::zero_val(); 8];
    let n = a.len() / 8 * 8;
    if b.is_empty() {
        for (ac, cc) in a[..n].chunks_exact(8).zip(c[..n].chunks_exact(8)) {
            let (ac, cc): (&[T; 8], &[T; 8]) = (ac.try_into().unwrap(), cc.try_into().unwrap());
            for l in 0..8 {
                acc[l] += ac[l] * cc[l];
            }
        }
        let tail = a[n..].iter().zip(&c[n..]);
        return tail.fold(fold(acc), |s, (&x, &z)| s + x * z);
    }
    let it = a[..n]
        .chunks_exact(8)
        .zip(b[..n].chunks_exact(8))
        .zip(c[..n].chunks_exact(8));
    for ((ac, bc), cc) in it {
        let ac: &[T; 8] = ac.try_into().unwrap();
        let bc: &[T; 8] = bc.try_into().unwrap();
        let cc: &[T; 8] = cc.try_into().unwrap();
        for l in 0..8 {
            acc[l] += ac[l] * bc[l] * cc[l];
        }
    }
    let tail = a[n..].iter().zip(&b[n..]).zip(&c[n..]);
    tail.fold(fold(acc), |s, ((&x, &y), &z)| s + x * y * z)
}

#[inline(always)]
fn forward_rows<T: KernelFloat>(width: usize, eps: T, w: &[T], x: &[T], y: &mut [T], r: &mut [T]) {
    let n = T::from_f64(width as f64);
    for ((xr, yr), rr) in x
        .chunks_exact(width)
        .zip(y.chunks_exact_mut(width))
        .zip(r.iter_mut())
    {
        let ss = sum_sq(xr);
        let rs = T::one_val() / (ss / n + eps).sqrt_val();
        *rr = rs;
        if w.is_empty() {
            for (o, &v) in yr.iter_mut().zip(xr) {
                *o = v * rs;
            }
        } else {
            for ((o, &v), &wv) in yr.iter_mut().zip(xr).zip(w) {
                *o = v * rs * wv;
            }
        }
    }
}

/// `gw` holds this task's partial weight gradient (empty without a weight).
#[inline(always)]
fn backward_rows<T: KernelFloat>(
    width: usize,
    w: &[T],
    x: &[T],
    r: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
) {
    let n = T::from_f64(width as f64);
    let rows = x.chunks_exact(width).zip(g.chunks_exact(width)).zip(r);
    for (((xr, gr), &rs), gxr) in rows.zip(gx.chunks_exact_mut(width)) {
        let dot = dot3(gr, w, xr);
        let c = rs * rs * dot / n;
        if w.is_empty() {
            for ((o, &gv), &xv) in gxr.iter_mut().zip(gr).zip(xr) {
                *o = rs * (gv - xv * c);
            }
        } else {
            for (((o, &gv), &xv), &wv) in gxr.iter_mut().zip(gr).zip(xr).zip(w) {
                *o = rs * (gv * wv - xv * c);
            }
            for ((acc, &gv), &xv) in gw.iter_mut().zip(gr).zip(xr) {
                *acc += gv * xv * rs;
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn forward_rows_avx2<T: KernelFloat>(
    width: usize,
    eps: T,
    w: &[T],
    x: &[T],
    y: &mut [T],
    r: &mut [T],
) {
    forward_rows(width, eps, w, x, y, r);
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn backward_rows_avx2<T: KernelFloat>(
    width: usize,
    w: &[T],
    x: &[T],
    r: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
) {
    backward_rows(width, w, x, r, g, gx, gw);
}

fn forward_task<T: KernelFloat>(width: usize, eps: T, w: &[T], x: &[T], y: &mut [T], r: &mut [T]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { forward_rows_avx2(width, eps, w, x, y, r) };
        return;
    }
    let _ = use_avx2;
    forward_rows(width, eps, w, x, y, r);
}

fn backward_task<T: KernelFloat>(
    width: usize,
    w: &[T],
    x: &[T],
    r: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { backward_rows_avx2(width, w, x, r, g, gx, gw) };
        return;
    }
    backward_rows(width, w, x, r, g, gx, gw);
}

/// RMSNorm of every row: `x` and `y` are `(rows, width)`, `w` is `(width,)` or empty, and `r`
/// (`(rows,)`) receives `1 / sqrt(mean(x^2) + eps)` of every row.
pub fn rms_norm_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    eps: T,
    w: &[T],
    x: &[T],
    y: &mut [T],
    r: &mut [T],
) -> Result<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| AlRustError::InvalidShape("too large".into()))?;
    let wl = if w.is_empty() { 0 } else { width };
    check(
        rows,
        width,
        &[
            ("x", x.len(), n),
            ("y", y.len(), n),
            ("r", r.len(), rows),
            ("w", w.len(), wl),
        ],
    )?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if rms_norm_may_parallelize(rows, width) {
        let per = rows_per_task(rows, width);
        x.par_chunks(per * width)
            .zip(y.par_chunks_mut(per * width))
            .zip(r.par_chunks_mut(per))
            .for_each(|((x, y), r)| forward_task(width, eps, w, x, y, r));
        return Ok(());
    }
    forward_task(width, eps, w, x, y, r);
    Ok(())
}

/// Gradient of [`rms_norm_forward`]: `gx` (`(rows, width)`) and, with a weight, `gw` (`(width,)`,
/// overwritten). `r` is what the forward pass returned.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    w: &[T],
    x: &[T],
    r: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
) -> Result<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| AlRustError::InvalidShape("too large".into()))?;
    let wl = if w.is_empty() { 0 } else { width };
    check(
        rows,
        width,
        &[
            ("x", x.len(), n),
            ("r", r.len(), rows),
            ("g", g.len(), n),
            ("gx", gx.len(), n),
            ("w", w.len(), wl),
            ("gw", gw.len(), wl),
        ],
    )?;
    gw.fill(T::zero_val());
    if rows == 0 || width == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if rms_norm_may_parallelize(rows, width) {
        let per = rows_per_task(rows, width);
        // Partial weight gradients per task, added in task order (see `rows_per_task`).
        let partials: Vec<Vec<T>> = x
            .par_chunks(per * width)
            .zip(r.par_chunks(per))
            .zip(g.par_chunks(per * width))
            .zip(gx.par_chunks_mut(per * width))
            .map(|(((x, r), g), gx)| {
                let mut part = vec![T::zero_val(); wl];
                backward_task(width, w, x, r, g, gx, &mut part);
                part
            })
            .collect();
        for part in &partials {
            for (acc, &v) in gw.iter_mut().zip(part) {
                *acc += v;
            }
        }
        return Ok(());
    }
    backward_task(width, w, x, r, g, gx, gw);
    Ok(())
}
