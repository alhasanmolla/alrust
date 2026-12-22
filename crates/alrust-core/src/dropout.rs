// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dropout with its own random numbers in the same pass as the multiplication (B2 backfill), and
//! the row scaling behind DropPath and stochastic depth.
//!
//! Random numbers come from SplitMix64, one stream per block of 4096 values seeded from `seed`
//! and the block index, so the mask depends on the seed and the shape only, not on the number of
//! threads. The Python layer draws `seed` from PyTorch's generator, so `torch.manual_seed` makes
//! a run repeatable; the masks are not the ones PyTorch's own dropout would draw.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

const BLOCK: usize = 4096;
/// Fewer values than this always run on the calling thread.
pub const DROPOUT_PAR_THRESHOLD: usize = 1 << 17;

#[inline(always)]
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Dropout: `y = x * mask / (1 - p)` with `mask` drawn as 1 with probability `1 - p`.
/// Writes the mask (0 or 1) for the backward pass.
pub fn dropout_forward<T: KernelFloat>(
    p: f64,
    seed: u64,
    x: &[T],
    y: &mut [T],
    mask: &mut [u8],
) -> Result<()> {
    if !(0.0..1.0).contains(&p) {
        return Err(AlRustError::InvalidShape(format!(
            "dropout probability {p} is not in [0, 1)"
        )));
    }
    if y.len() != x.len() || mask.len() != x.len() {
        return Err(AlRustError::InvalidShape(
            "y and mask must have the size of x".into(),
        ));
    }
    // keep if the top 53 bits, as a fraction, are below 1 - p
    let threshold = ((1.0 - p) * (1u64 << 53) as f64) as u64;
    let scale = T::from_f64(1.0 / (1.0 - p));
    let body = |k: usize, xc: &[T], yc: &mut [T], mc: &mut [u8]| {
        let mut st = seed ^ (k as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        for ((o, &v), m) in yc.iter_mut().zip(xc).zip(mc.iter_mut()) {
            let keep = (splitmix(&mut st) >> 11) < threshold;
            *m = keep as u8;
            *o = if keep { v * scale } else { T::zero_val() };
        }
    };
    #[cfg(feature = "rayon")]
    if x.len() >= DROPOUT_PAR_THRESHOLD {
        x.par_chunks(BLOCK)
            .zip(y.par_chunks_mut(BLOCK).zip(mask.par_chunks_mut(BLOCK)))
            .enumerate()
            .for_each(|(k, (xc, (yc, mc)))| body(k, xc, yc, mc));
        return Ok(());
    }
    for (k, (xc, (yc, mc))) in x
        .chunks(BLOCK)
        .zip(y.chunks_mut(BLOCK).zip(mask.chunks_mut(BLOCK)))
        .enumerate()
    {
        body(k, xc, yc, mc);
    }
    Ok(())
}

/// Backward of [`dropout_forward`]: `gx = g * mask / (1 - p)`.
pub fn dropout_backward<T: KernelFloat>(p: f64, mask: &[u8], g: &[T], gx: &mut [T]) -> Result<()> {
    if g.len() != mask.len() || gx.len() != mask.len() {
        return Err(AlRustError::InvalidShape(
            "g, gx and mask must have the same size".into(),
        ));
    }
    let scale = T::from_f64(1.0 / (1.0 - p));
    let body = |mc: &[u8], gc: &[T], oc: &mut [T]| {
        for ((o, &gv), &m) in oc.iter_mut().zip(gc).zip(mc) {
            *o = if m != 0 { gv * scale } else { T::zero_val() };
        }
    };
    #[cfg(feature = "rayon")]
    if g.len() >= DROPOUT_PAR_THRESHOLD {
        mask.par_chunks(BLOCK)
            .zip(g.par_chunks(BLOCK).zip(gx.par_chunks_mut(BLOCK)))
            .for_each(|(mc, (gc, oc))| body(mc, gc, oc));
        return Ok(());
    }
    body(mask, g, gx);
    Ok(())
}

/// `y[r] = x[r] * s[r]` for rows of `width` (DropPath, stochastic depth; also their backward).
pub fn scale_rows<T: KernelFloat>(width: usize, s: &[T], x: &[T], y: &mut [T]) -> Result<()> {
    if x.len() != s.len() * width || y.len() != x.len() {
        return Err(AlRustError::InvalidShape(format!(
            "expected {} rows of {width} values",
            s.len()
        )));
    }
    if width == 0 {
        return Ok(());
    }
    let body = |sc: &[T], xc: &[T], yc: &mut [T]| {
        for ((xr, yr), &f) in xc
            .chunks_exact(width)
            .zip(yc.chunks_exact_mut(width))
            .zip(sc)
        {
            for (o, &v) in yr.iter_mut().zip(xr) {
                *o = v * f;
            }
        }
    };
    #[cfg(feature = "rayon")]
    if s.len() > 1 && x.len() >= DROPOUT_PAR_THRESHOLD {
        let per = s.len().div_ceil(64).max(1);
        s.par_chunks(per)
            .zip(x.par_chunks(per * width).zip(y.par_chunks_mut(per * width)))
            .for_each(|(sc, (xc, yc))| body(sc, xc, yc));
        return Ok(());
    }
    body(s, x, y);
    Ok(())
}
