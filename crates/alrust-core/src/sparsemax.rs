// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sparsemax over the last dimension (Martins and Astudillo, 2016).
//!
//! `y = max(z - tau, 0)` per row, with `tau` chosen so that the row of `y` sums to one. Sort the
//! row in descending order `s`, find the largest `k` with `1 + k * s_k > s_1 + ... + s_k`, then
//! `tau = (s_1 + ... + s_k - 1) / k`. Sums are taken in `f64`.
//!
//! Gradient: with `S` the support (`y > 0`) and `v` the mean of the output gradient `g` over `S`,
//! `dz = g - v` on `S` and zero elsewhere.
//!
//! PyTorch has no sparsemax; written with `torch.sort` and `cumsum` it runs several passes and a
//! full sort kernel per call. A row containing NaN or `+inf` has no sparsemax; its output (and
//! gradient) is NaN.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// Fewer values than this (rows times width) always run on the calling thread.
pub const SPARSEMAX_PAR_THRESHOLD: usize = 1 << 14;

/// True if a call of this size may use several threads.
pub fn sparsemax_may_parallelize(rows: usize, width: usize) -> bool {
    cfg!(feature = "rayon") && rows > 1 && rows.saturating_mul(width) >= SPARSEMAX_PAR_THRESHOLD
}

fn check(rows: usize, width: usize, lens: &[(&str, usize)]) -> Result<()> {
    for &(name, got) in lens {
        if rows.checked_mul(width) != Some(got) {
            return Err(AlRustError::InvalidShape(format!(
                "{name} has {got} values, expected {rows} rows of {width}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "rayon")]
fn rows_per_task(rows: usize, width: usize) -> usize {
    let min_rows = (SPARSEMAX_PAR_THRESHOLD / 4).div_ceil(width.max(1));
    rows.div_ceil(rayon::current_num_threads())
        .max(min_rows)
        .max(1)
}

/// True for NaN and `+inf`, the values for which a row has no sparsemax.
#[inline]
fn bad<T: KernelFloat>(v: T) -> bool {
    let f = v.to_f64();
    f.is_nan() || f == f64::INFINITY
}

/// The threshold `tau` of one row; `sorted` is scratch of the row's length.
fn threshold<T: KernelFloat>(z: &[T], sorted: &mut [T]) -> f64 {
    sorted.copy_from_slice(z);
    // No NaN here (checked by the caller), so the comparison is total.
    sorted.sort_unstable_by(|a, b| b.partial_cmp(a).expect("no NaN in the row"));
    let (mut cum, mut k, mut cum_k) = (0.0_f64, 1_usize, sorted[0].to_f64());
    for (j, &s) in sorted.iter().enumerate() {
        let s = s.to_f64();
        cum += s;
        let n = (j + 1) as f64;
        if 1.0 + n * s > cum {
            k = j + 1;
            cum_k = cum;
        } else {
            break; // the condition holds for a prefix of the sorted row only
        }
    }
    (cum_k - 1.0) / k as f64
}

fn forward_task<T: KernelFloat>(width: usize, z: &[T], y: &mut [T]) {
    let mut sorted = vec![T::zero_val(); width];
    for (zr, yr) in z.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
        if zr.iter().any(|&v| bad(v)) {
            yr.fill(T::from_f64(f64::NAN));
            continue;
        }
        let tau = threshold(zr, &mut sorted);
        for (o, &v) in yr.iter_mut().zip(zr) {
            *o = T::from_f64((v.to_f64() - tau).max(0.0));
        }
    }
}

fn backward_task<T: KernelFloat>(width: usize, y: &[T], g: &[T], gz: &mut [T]) {
    let rows = y.chunks_exact(width).zip(g.chunks_exact(width));
    for ((yr, gr), gzr) in rows.zip(gz.chunks_exact_mut(width)) {
        if yr.iter().any(|&v| v.to_f64().is_nan()) {
            gzr.fill(T::from_f64(f64::NAN));
            continue;
        }
        let (mut sum, mut count) = (0.0_f64, 0_usize);
        for (&v, &gv) in yr.iter().zip(gr) {
            if v > T::zero_val() {
                sum += gv.to_f64();
                count += 1;
            }
        }
        let mean = if count > 0 { sum / count as f64 } else { 0.0 };
        for ((o, &v), &gv) in gzr.iter_mut().zip(yr).zip(gr) {
            *o = if v > T::zero_val() {
                T::from_f64(gv.to_f64() - mean)
            } else {
                T::zero_val()
            };
        }
    }
}

/// Sparsemax of every row: `z` and `y` are `(rows, width)`.
pub fn sparsemax_forward<T: KernelFloat>(
    rows: usize,
    width: usize,
    z: &[T],
    y: &mut [T],
) -> Result<()> {
    check(rows, width, &[("z", z.len()), ("y", y.len())])?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if sparsemax_may_parallelize(rows, width) {
        let per = rows_per_task(rows, width) * width;
        z.par_chunks(per)
            .zip(y.par_chunks_mut(per))
            .for_each(|(z, y)| forward_task(width, z, y));
        return Ok(());
    }
    forward_task(width, z, y);
    Ok(())
}

/// Gradient of [`sparsemax_forward`] from its output `y` and the output gradient `g`.
pub fn sparsemax_backward<T: KernelFloat>(
    rows: usize,
    width: usize,
    y: &[T],
    g: &[T],
    gz: &mut [T],
) -> Result<()> {
    check(
        rows,
        width,
        &[("y", y.len()), ("g", g.len()), ("gz", gz.len())],
    )?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if sparsemax_may_parallelize(rows, width) {
        let per = rows_per_task(rows, width) * width;
        y.par_chunks(per)
            .zip(g.par_chunks(per))
            .zip(gz.par_chunks_mut(per))
            .for_each(|((y, g), gz)| backward_task(width, y, g, gz));
        return Ok(());
    }
    backward_task(width, y, g, gz);
    Ok(())
}
