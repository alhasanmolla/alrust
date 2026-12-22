// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gated linear units in one pass: GLU, SwiGLU, GeGLU and ReGLU.
//!
//! The input `x` is `(rows, 2 * width)`, row-major: the first `width` values of a row are `a`, the
//! last `width` are `b`, as `torch.chunk(x, 2, -1)` splits them. The output is
//! `y = a * act(b)`, `(rows, width)`, with the activation on the second half as in
//! `torch.nn.functional.glu`; `act` is the sigmoid (GLU), SiLU (SwiGLU), GELU (GeGLU, exact or
//! tanh) or ReLU (ReGLU).
//!
//! PyTorch computes `act(b)` into a temporary and multiplies in a second pass (except `F.glu`).
//! Here each row is computed and multiplied while it is still in cache, and the backward pass
//! writes both halves of the gradient in one pass. The GELU and SiLU parts use the vectorized
//! code of [`crate::activations`].

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::activations::{ActivationKind, backward_chunk, forward_chunk};
use crate::cells::use_avx2;
use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// The activation applied to `a`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GluKind {
    /// `a * sigmoid(b)`: `torch.nn.functional.glu`.
    Sigmoid,
    /// `a * silu(b)`: SwiGLU.
    Silu,
    /// `a * gelu(b)` with the exact GELU: GeGLU.
    Gelu,
    /// `a * gelu(b)` with the tanh approximation.
    GeluTanh,
    /// `a * relu(b)`: ReGLU.
    Relu,
}

impl GluKind {
    fn activation(self) -> Option<ActivationKind> {
        match self {
            Self::Silu => Some(ActivationKind::SiLU),
            Self::Gelu => Some(ActivationKind::GeluExact),
            Self::GeluTanh => Some(ActivationKind::GeluTanh),
            Self::Sigmoid | Self::Relu => None,
        }
    }
}

/// Fewer values than this (rows times width) always run on the calling thread: below it the work
/// takes less time than waking the other threads.
pub const GLU_PAR_THRESHOLD: usize = 1 << 18;

/// True if a call of this size may use several threads.
pub fn glu_may_parallelize(rows: usize, width: usize) -> bool {
    cfg!(feature = "rayon") && rows > 1 && rows.saturating_mul(width) >= GLU_PAR_THRESHOLD
}

fn check(rows: usize, width: usize, lens: &[(&str, usize, usize)]) -> Result<()> {
    for &(name, got, factor) in lens {
        let want = rows.checked_mul(width).and_then(|n| n.checked_mul(factor));
        if want != Some(got) {
            return Err(AlRustError::InvalidShape(format!(
                "{name} has {got} values, expected {rows} rows of {} values",
                factor * width
            )));
        }
    }
    Ok(())
}

/// Rows per parallel task: an even share per thread, at least a quarter of the threshold.
#[cfg(feature = "rayon")]
fn rows_per_task(rows: usize, width: usize) -> usize {
    let min_rows = (GLU_PAR_THRESHOLD / 4).div_ceil(width.max(1));
    rows.div_ceil(rayon::current_num_threads())
        .max(min_rows)
        .max(1)
}

#[inline(always)]
fn sigmoid<T: KernelFloat>(a: T) -> T {
    T::one_val() / (T::one_val() + (T::zero_val() - a).exp_fast())
}

/// ReLU that keeps NaN, as `torch.relu` does.
#[inline(always)]
fn rectify<T: KernelFloat>(a: T) -> T {
    if a <= T::zero_val() { T::zero_val() } else { a }
}

#[inline(always)]
fn forward_rows<T: KernelFloat>(kind: GluKind, width: usize, x: &[T], y: &mut [T]) {
    for (xr, yr) in x.chunks_exact(2 * width).zip(y.chunks_exact_mut(width)) {
        let (a, b) = xr.split_at(width);
        match kind {
            GluKind::Sigmoid => {
                for ((o, &a), &b) in yr.iter_mut().zip(a).zip(b) {
                    *o = a * sigmoid(b);
                }
            }
            GluKind::Relu => {
                for ((o, &a), &b) in yr.iter_mut().zip(a).zip(b) {
                    *o = a * rectify(b);
                }
            }
            _ => {
                let act = kind.activation().expect("GELU and SiLU have an activation");
                forward_chunk(act, b, yr);
                for (o, &a) in yr.iter_mut().zip(a) {
                    *o *= a;
                }
            }
        }
    }
}

/// `scratch` holds one row of `width` values.
#[inline(always)]
fn backward_rows<T: KernelFloat>(
    kind: GluKind,
    width: usize,
    x: &[T],
    g: &[T],
    gx: &mut [T],
    scratch: &mut [T],
) {
    let rows = x.chunks_exact(2 * width).zip(g.chunks_exact(width));
    for ((xr, gr), gxr) in rows.zip(gx.chunks_exact_mut(2 * width)) {
        let (a, b) = xr.split_at(width);
        let (ga, gb) = gxr.split_at_mut(width);
        match kind {
            GluKind::Sigmoid => {
                let it = ga.iter_mut().zip(gb.iter_mut()).zip(a).zip(b).zip(gr);
                for ((((ga, gb), &a), &b), &g) in it {
                    let s = sigmoid(b);
                    *ga = g * s;
                    *gb = g * a * s * (T::one_val() - s);
                }
            }
            GluKind::Relu => {
                let it = ga.iter_mut().zip(gb.iter_mut()).zip(a).zip(b).zip(gr);
                for ((((ga, gb), &a), &b), &g) in it {
                    *ga = g * rectify(b);
                    // PyTorch's ReLU gradient: zero where b <= 0, passed on elsewhere (NaN too).
                    *gb = if b <= T::zero_val() {
                        T::zero_val()
                    } else {
                        g * a
                    };
                }
            }
            _ => {
                let act = kind.activation().expect("GELU and SiLU have an activation");
                // ga = act(b) * g; gb = act'(b) * (g * a).
                forward_chunk(act, b, ga);
                for (ga, &g) in ga.iter_mut().zip(gr) {
                    *ga *= g;
                }
                for ((s, &g), &a) in scratch.iter_mut().zip(gr).zip(a) {
                    *s = g * a;
                }
                backward_chunk(act, b, scratch, gb);
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn forward_rows_avx2<T: KernelFloat>(kind: GluKind, width: usize, x: &[T], y: &mut [T]) {
    forward_rows(kind, width, x, y);
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn backward_rows_avx2<T: KernelFloat>(
    kind: GluKind,
    width: usize,
    x: &[T],
    g: &[T],
    gx: &mut [T],
    scratch: &mut [T],
) {
    backward_rows(kind, width, x, g, gx, scratch);
}

fn forward_task<T: KernelFloat>(kind: GluKind, width: usize, x: &[T], y: &mut [T]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { forward_rows_avx2(kind, width, x, y) };
        return;
    }
    let _ = use_avx2;
    forward_rows(kind, width, x, y);
}

fn backward_task<T: KernelFloat>(kind: GluKind, width: usize, x: &[T], g: &[T], gx: &mut [T]) {
    let mut scratch = vec![T::zero_val(); width];
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { backward_rows_avx2(kind, width, x, g, gx, &mut scratch) };
        return;
    }
    backward_rows(kind, width, x, g, gx, &mut scratch);
}

/// `y = a * act(b)` for `x = [a, b]`: `x` is `(rows, 2 * width)`, `y` is `(rows, width)`.
pub fn glu_forward<T: KernelFloat>(
    kind: GluKind,
    rows: usize,
    width: usize,
    x: &[T],
    y: &mut [T],
) -> Result<()> {
    check(rows, width, &[("x", x.len(), 2), ("y", y.len(), 1)])?;
    if width == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if glu_may_parallelize(rows, width) {
        let per = rows_per_task(rows, width);
        x.par_chunks(per * 2 * width)
            .zip(y.par_chunks_mut(per * width))
            .for_each(|(x, y)| forward_task(kind, width, x, y));
        return Ok(());
    }
    forward_task(kind, width, x, y);
    Ok(())
}

/// Gradient of [`glu_forward`]: `gx` (`(rows, 2 * width)`) from `x` and the output gradient `g`.
pub fn glu_backward<T: KernelFloat>(
    kind: GluKind,
    rows: usize,
    width: usize,
    x: &[T],
    g: &[T],
    gx: &mut [T],
) -> Result<()> {
    check(
        rows,
        width,
        &[("x", x.len(), 2), ("g", g.len(), 1), ("gx", gx.len(), 2)],
    )?;
    if width == 0 {
        return Ok(());
    }
    #[cfg(feature = "rayon")]
    if glu_may_parallelize(rows, width) {
        let per = rows_per_task(rows, width);
        x.par_chunks(per * 2 * width)
            .zip(g.par_chunks(per * width))
            .zip(gx.par_chunks_mut(per * 2 * width))
            .for_each(|((x, g), gx)| backward_task(kind, width, x, g, gx));
        return Ok(());
    }
    backward_task(kind, width, x, g, gx);
    Ok(())
}
