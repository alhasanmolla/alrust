// SPDX-License-Identifier: MIT OR Apache-2.0
//! Element-wise activations of section 2.13 (B2 backfill), forward and backward.
//!
//! Each formula, including what happens at the branch points and for NaN, follows PyTorch's CPU
//! kernels (`aten/src/ATen/native/cpu/Activation.cpp`), so that results agree up to rounding:
//! the backward pass works from the input `x`, as PyTorch's does for these functions.
//! `PReLU` has a learned slope per channel and its own pair of functions.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::cells::use_avx2;
#[cfg(feature = "rayon")]
use crate::cells::worth_threads;
use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;

/// Values per task: at least 8192, at most 64 tasks (a multiple of 8).
#[cfg(feature = "rayon")]
fn chunk(n: usize) -> usize {
    n.div_ceil(64).max(8192).div_ceil(8) * 8
}

const SELU_SCALE: f64 = 1.050_700_987_355_480_5;
const SELU_ALPHA: f64 = 1.673_263_242_354_377_3;

/// Which activation; parameters are passed separately as `p0` and `p1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryKind {
    /// `max(x, 0)`.
    Relu,
    /// `x` or `p0 * x` below zero.
    LeakyRelu,
    /// `x` or `p0 * (exp(x) - 1)` at or below zero.
    Elu,
    /// SELU with its fixed constants.
    Selu,
    /// `x` or `p0 * (exp(x / p0) - 1)` at or below zero.
    Celu,
    /// `x * relu6(x + 3) / 6`.
    Hardswish,
    /// `relu6(x + 3) / 6`.
    Hardsigmoid,
    /// `log(1 + exp(p0 x)) / p0`, or `x` where `p0 x > p1`.
    Softplus,
    /// `x / (1 + |x|)`.
    Softsign,
    /// `tanh(x)`.
    Tanh,
    /// `1 / (1 + exp(-x))`.
    Sigmoid,
    /// `log(sigmoid(x))`.
    LogSigmoid,
}

impl UnaryKind {
    /// Rough operations per value, for [`worth_threads`]: 1 for the piecewise-linear kinds, 8 for
    /// those built on `exp`, `ln` or a division.
    pub fn cost(self) -> usize {
        match self {
            Self::Relu | Self::LeakyRelu | Self::Hardswish | Self::Hardsigmoid => 1,
            Self::Softsign => 2,
            _ => 8,
        }
    }

    /// Parses the names used by the Python layer.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "relu" => Self::Relu,
            "leaky_relu" => Self::LeakyRelu,
            "elu" => Self::Elu,
            "selu" => Self::Selu,
            "celu" => Self::Celu,
            "hardswish" => Self::Hardswish,
            "hardsigmoid" => Self::Hardsigmoid,
            "softplus" => Self::Softplus,
            "softsign" => Self::Softsign,
            "tanh" => Self::Tanh,
            "sigmoid" => Self::Sigmoid,
            "logsigmoid" => Self::LogSigmoid,
            _ => return None,
        })
    }
}

#[inline(always)]
fn sigmoid<T: KernelFloat>(x: T) -> T {
    T::one_val() / (T::one_val() + (-x).exp_fast())
}

#[inline(always)]
fn fwd<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: T) -> T {
    let zero = T::zero_val();
    let one = T::one_val();
    let three = T::from_f64(3.0);
    let six = T::from_f64(6.0);
    match kind {
        UnaryKind::Relu => {
            if x <= zero {
                zero
            } else {
                x
            }
        }
        UnaryKind::LeakyRelu => {
            if x > zero {
                x
            } else {
                x * p0
            }
        }
        UnaryKind::Elu => {
            if x <= zero {
                x.exp_m1_fast() * p0
            } else {
                x
            }
        }
        UnaryKind::Selu => {
            let s = T::from_f64(SELU_SCALE);
            if x <= zero {
                x.exp_m1_fast() * T::from_f64(SELU_ALPHA) * s
            } else {
                x * s
            }
        }
        UnaryKind::Celu => {
            if x <= zero {
                (x / p0).exp_m1_fast() * p0
            } else {
                x
            }
        }
        UnaryKind::Hardswish => {
            if x <= -three {
                zero
            } else if x >= three {
                x
            } else {
                x * (x + three) / six
            }
        }
        UnaryKind::Hardsigmoid => {
            if x <= -three {
                zero
            } else if x >= three {
                one
            } else {
                (x + three) / six
            }
        }
        UnaryKind::Softplus => {
            let z = x * p0;
            if z > p1 {
                x
            } else {
                // ln(1 + exp(z)) = max(z, 0) + ln(1 + exp(-|z|))
                ((if z > zero { z } else { zero }) + z.ln1p_exp_neg_abs()) / p0
            }
        }
        UnaryKind::Softsign => x / (one + x.abs_val()),
        UnaryKind::Tanh => x.tanh_fast(),
        UnaryKind::Sigmoid => sigmoid(x),
        UnaryKind::LogSigmoid => {
            let m = if x < zero { x } else { zero };
            m - x.ln1p_exp_neg_abs()
        }
    }
}

#[inline(always)]
fn bwd<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: T, g: T) -> T {
    let zero = T::zero_val();
    let one = T::one_val();
    let three = T::from_f64(3.0);
    match kind {
        UnaryKind::Relu => {
            if x <= zero {
                zero
            } else {
                g
            }
        }
        UnaryKind::LeakyRelu => {
            if x > zero {
                g
            } else {
                g * p0
            }
        }
        UnaryKind::Elu => {
            if x <= zero {
                g * p0 * x.exp_fast()
            } else {
                g
            }
        }
        UnaryKind::Selu => {
            let s = T::from_f64(SELU_SCALE);
            if x <= zero {
                g * s * T::from_f64(SELU_ALPHA) * x.exp_fast()
            } else {
                g * s
            }
        }
        UnaryKind::Celu => {
            // PyTorch's gradient uses 1 / alpha with alpha rounded to f32 (derivatives.yaml)
            let inv = T::from_f64(1.0 / f64::from(p0.to_f64() as f32));
            if x <= zero {
                g * inv * p0 * (x * inv).exp_fast()
            } else {
                g
            }
        }
        UnaryKind::Hardswish => {
            if x < -three {
                zero
            } else if x <= three {
                g * (x / three + T::from_f64(0.5))
            } else {
                g
            }
        }
        UnaryKind::Hardsigmoid => {
            if x > -three && x < three {
                // PyTorch multiplies by the f32 constant 1/6
                g * T::from_f64(f64::from(1.0f32 / 6.0))
            } else {
                zero
            }
        }
        UnaryKind::Softplus => {
            let z = (x * p0).exp_fast();
            if x * p0 > p1 { g } else { g * z / (z + one) }
        }
        UnaryKind::Softsign => {
            let d = one + x.abs_val();
            g / (d * d)
        }
        UnaryKind::Tanh => {
            let t = x.tanh_fast();
            g * (one - t * t)
        }
        UnaryKind::Sigmoid => {
            let s = sigmoid(x);
            g * s * (one - s)
        }
        UnaryKind::LogSigmoid => g * sigmoid(-x),
    }
}

#[inline(always)]
fn forward_slice<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: &[T], y: &mut [T]) {
    // One loop per kind, so that the branch on `kind` is outside the loop and each loop vectorizes.
    macro_rules! each {
        ($k:expr) => {
            for (o, &v) in y.iter_mut().zip(x) {
                *o = fwd($k, p0, p1, v);
            }
        };
    }
    match kind {
        UnaryKind::Relu => each!(UnaryKind::Relu),
        UnaryKind::LeakyRelu => each!(UnaryKind::LeakyRelu),
        UnaryKind::Elu => each!(UnaryKind::Elu),
        UnaryKind::Selu => each!(UnaryKind::Selu),
        UnaryKind::Celu => each!(UnaryKind::Celu),
        UnaryKind::Hardswish => each!(UnaryKind::Hardswish),
        UnaryKind::Hardsigmoid => each!(UnaryKind::Hardsigmoid),
        UnaryKind::Softplus => each!(UnaryKind::Softplus),
        UnaryKind::Softsign => each!(UnaryKind::Softsign),
        UnaryKind::Tanh => each!(UnaryKind::Tanh),
        UnaryKind::Sigmoid => each!(UnaryKind::Sigmoid),
        UnaryKind::LogSigmoid => each!(UnaryKind::LogSigmoid),
    }
}

#[inline(always)]
fn backward_slice<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: &[T], g: &[T], gx: &mut [T]) {
    macro_rules! each {
        ($k:expr) => {
            for ((o, &v), &gv) in gx.iter_mut().zip(x).zip(g) {
                *o = bwd($k, p0, p1, v, gv);
            }
        };
    }
    match kind {
        UnaryKind::Relu => each!(UnaryKind::Relu),
        UnaryKind::LeakyRelu => each!(UnaryKind::LeakyRelu),
        UnaryKind::Elu => each!(UnaryKind::Elu),
        UnaryKind::Selu => each!(UnaryKind::Selu),
        UnaryKind::Celu => each!(UnaryKind::Celu),
        UnaryKind::Hardswish => each!(UnaryKind::Hardswish),
        UnaryKind::Hardsigmoid => each!(UnaryKind::Hardsigmoid),
        UnaryKind::Softplus => each!(UnaryKind::Softplus),
        UnaryKind::Softsign => each!(UnaryKind::Softsign),
        UnaryKind::Tanh => each!(UnaryKind::Tanh),
        UnaryKind::Sigmoid => each!(UnaryKind::Sigmoid),
        UnaryKind::LogSigmoid => each!(UnaryKind::LogSigmoid),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn forward_slice_avx2<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: &[T], y: &mut [T]) {
    forward_slice(kind, p0, p1, x, y);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn backward_slice_avx2<T: KernelFloat>(
    kind: UnaryKind,
    p0: T,
    p1: T,
    x: &[T],
    g: &[T],
    gx: &mut [T],
) {
    backward_slice(kind, p0, p1, x, g, gx);
}

fn fwd_dispatch<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: &[T], y: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { forward_slice_avx2(kind, p0, p1, x, y) };
        return;
    }
    forward_slice(kind, p0, p1, x, y);
}

fn bwd_dispatch<T: KernelFloat>(kind: UnaryKind, p0: T, p1: T, x: &[T], g: &[T], gx: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { backward_slice_avx2(kind, p0, p1, x, g, gx) };
        return;
    }
    backward_slice(kind, p0, p1, x, g, gx);
}

fn same_len(names: &[(&str, usize)], n: usize) -> Result<()> {
    for &(name, len) in names {
        if len != n {
            return Err(AlRustError::InvalidShape(format!(
                "{name} has {len} values, expected {n}"
            )));
        }
    }
    Ok(())
}

fn check_params<T: KernelFloat>(kind: UnaryKind, p0: T) -> Result<()> {
    if matches!(kind, UnaryKind::Celu | UnaryKind::Softplus) && p0 == T::zero_val() {
        return Err(AlRustError::InvalidShape(
            "alpha (CELU) and beta (Softplus) must not be zero".into(),
        ));
    }
    Ok(())
}

/// `y = f(x)` for every value.
pub fn unary_forward<T: KernelFloat>(
    kind: UnaryKind,
    p0: T,
    p1: T,
    x: &[T],
    y: &mut [T],
) -> Result<()> {
    same_len(&[("y", y.len())], x.len())?;
    check_params(kind, p0)?;
    #[cfg(feature = "rayon")]
    if worth_threads(x.len(), kind.cost()) {
        x.par_chunks(chunk(x.len()))
            .zip(y.par_chunks_mut(chunk(x.len())))
            .for_each(|(xc, yc)| fwd_dispatch(kind, p0, p1, xc, yc));
        return Ok(());
    }
    fwd_dispatch(kind, p0, p1, x, y);
    Ok(())
}

/// `gx = g * f'(x)` for every value.
pub fn unary_backward<T: KernelFloat>(
    kind: UnaryKind,
    p0: T,
    p1: T,
    x: &[T],
    g: &[T],
    gx: &mut [T],
) -> Result<()> {
    same_len(&[("g", g.len()), ("gx", gx.len())], x.len())?;
    check_params(kind, p0)?;
    #[cfg(feature = "rayon")]
    if worth_threads(x.len(), kind.cost()) {
        x.par_chunks(chunk(x.len()))
            .zip(g.par_chunks(chunk(x.len())))
            .zip(gx.par_chunks_mut(chunk(x.len())))
            .for_each(|((xc, gc), oc)| bwd_dispatch(kind, p0, p1, xc, gc, oc));
        return Ok(());
    }
    bwd_dispatch(kind, p0, p1, x, g, gx);
    Ok(())
}

/// Whether [`unary_backward_from_output`] serves this kind.
pub fn backward_from_output(kind: UnaryKind) -> bool {
    matches!(kind, UnaryKind::Tanh | UnaryKind::Sigmoid)
}

#[inline(always)]
fn out_bwd_slice<T: KernelFloat>(kind: UnaryKind, y: &[T], g: &[T], gx: &mut [T]) {
    let one = T::one_val();
    // PyTorch's formulas, in its order: tanh_backward `g * (1 - y * y)`, sigmoid_backward
    // `g * (1 - y) * y`.
    if kind == UnaryKind::Tanh {
        for ((o, &yv), &gv) in gx.iter_mut().zip(y).zip(g) {
            *o = gv * (one - yv * yv);
        }
    } else {
        for ((o, &yv), &gv) in gx.iter_mut().zip(y).zip(g) {
            *o = gv * (one - yv) * yv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
/// # Safety
/// The CPU must have AVX2 and FMA.
unsafe fn out_bwd_slice_avx2<T: KernelFloat>(kind: UnaryKind, y: &[T], g: &[T], gx: &mut [T]) {
    out_bwd_slice(kind, y, g, gx);
}

fn out_bwd_dispatch<T: KernelFloat>(kind: UnaryKind, y: &[T], g: &[T], gx: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` checked that the CPU has AVX2 and FMA.
        unsafe { out_bwd_slice_avx2(kind, y, g, gx) };
        return;
    }
    out_bwd_slice(kind, y, g, gx);
}

/// Gradient of Tanh or Sigmoid from the forward pass's output `y` (as PyTorch keeps it), which
/// needs no `exp`: [`unary_backward`] recomputes the function from the input.
pub fn unary_backward_from_output<T: KernelFloat>(
    kind: UnaryKind,
    y: &[T],
    g: &[T],
    gx: &mut [T],
) -> Result<()> {
    same_len(&[("g", g.len()), ("gx", gx.len())], y.len())?;
    if !backward_from_output(kind) {
        return Err(AlRustError::InvalidShape(format!(
            "{kind:?}: the gradient from the output is only for Tanh and Sigmoid"
        )));
    }
    #[cfg(feature = "rayon")]
    if worth_threads(y.len(), 1) {
        y.par_chunks(chunk(y.len()))
            .zip(g.par_chunks(chunk(y.len())))
            .zip(gx.par_chunks_mut(chunk(y.len())))
            .for_each(|((yc, gc), oc)| out_bwd_dispatch(kind, yc, gc, oc));
        return Ok(());
    }
    out_bwd_dispatch(kind, y, g, gx);
    Ok(())
}

/// PReLU on `x` laid out as `(outer, channels, inner)` with one slope per channel (or one slope
/// for all, `w.len() == 1`): `x` where positive, else `w[c] * x`.
pub fn prelu_forward<T: KernelFloat>(
    outer: usize,
    channels: usize,
    inner: usize,
    w: &[T],
    x: &[T],
    y: &mut [T],
) -> Result<()> {
    check_prelu(
        outer,
        channels,
        inner,
        w.len(),
        &[("x", x.len()), ("y", y.len())],
    )?;
    let one_slope = w.len() == 1;
    for (o, (xr, yr)) in x
        .chunks_exact(inner.max(1))
        .zip(y.chunks_exact_mut(inner.max(1)))
        .enumerate()
    {
        let a = if one_slope { w[0] } else { w[o % channels] };
        for (yv, &xv) in yr.iter_mut().zip(xr) {
            *yv = if xv > T::zero_val() { xv } else { a * xv };
        }
    }
    Ok(())
}

/// Gradients of [`prelu_forward`]: `gx`, and `gw` (same length as `w`, overwritten).
#[allow(clippy::too_many_arguments)]
pub fn prelu_backward<T: KernelFloat>(
    outer: usize,
    channels: usize,
    inner: usize,
    w: &[T],
    x: &[T],
    g: &[T],
    gx: &mut [T],
    gw: &mut [T],
) -> Result<()> {
    check_prelu(
        outer,
        channels,
        inner,
        w.len(),
        &[("x", x.len()), ("g", g.len()), ("gx", gx.len())],
    )?;
    if gw.len() != w.len() {
        return Err(AlRustError::InvalidShape(
            "gw must have the length of w".into(),
        ));
    }
    let one_slope = w.len() == 1;
    let mut acc = vec![0.0f64; w.len()];
    let rows = x
        .chunks_exact(inner.max(1))
        .zip(g.chunks_exact(inner.max(1)));
    for (o, ((xr, gr), gxr)) in rows.zip(gx.chunks_exact_mut(inner.max(1))).enumerate() {
        let c = if one_slope { 0 } else { o % channels };
        let a = w[c];
        let mut s = T::zero_val();
        for ((d, &xv), &gv) in gxr.iter_mut().zip(xr).zip(gr) {
            if xv > T::zero_val() {
                *d = gv;
            } else {
                *d = a * gv;
                s += xv * gv;
            }
        }
        acc[c] += s.to_f64();
    }
    for (o, v) in gw.iter_mut().zip(acc) {
        *o = T::from_f64(v);
    }
    Ok(())
}

fn check_prelu(
    outer: usize,
    channels: usize,
    inner: usize,
    nw: usize,
    lens: &[(&str, usize)],
) -> Result<()> {
    if nw != 1 && nw != channels {
        return Err(AlRustError::InvalidShape(format!(
            "PReLU has {nw} slopes for {channels} channels"
        )));
    }
    let n = outer
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(inner))
        .ok_or_else(|| AlRustError::InvalidShape("PReLU shape overflows".into()))?;
    same_len(lens, n)
}
