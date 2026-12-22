// SPDX-License-Identifier: MIT OR Apache-2.0
//! Python entry points of the B2 backfill kernels: activations, softmax, normalizations,
//! dropout, losses, self-supervised losses and CTC.
//!
//! Every function takes the addresses of tensors that `python/alrust/_raw.py` allocated or checked
//! (contiguous, on the CPU, of the dtype named by `double`, alive for the call, and outputs not
//! shared with anything else). Kernels run without the GIL; a panic becomes a Python exception.

use alrust_core::ctc::{CtcShape, ctc};
use alrust_core::dropout::{dropout_backward, dropout_forward, scale_rows};
use alrust_core::gemm::KernelFloat;
use alrust_core::losses::{
    ClassKind, PointKind, class_loss_backward, class_loss_forward, cosine_embedding_backward,
    cosine_embedding_forward, point_loss_backward, point_loss_forward, triplet_backward,
    triplet_forward, tversky_backward, tversky_forward,
};
use alrust_core::norms::{
    apply_affine, batch_norm_backward, batch_norm_train_forward, group_norm_backward,
    group_norm_forward, layer_norm_backward, layer_norm_forward, lrn_backward, lrn_forward,
    weight_norm_backward, weight_norm_forward,
};
use alrust_core::softmax::{softmax_backward, softmax_forward};
use alrust_core::spectral::{spectral_norm_backward, spectral_norm_forward};
use alrust_core::ssl::{VicregCoeffs, barlow_twins, dino, vicreg};
use alrust_core::unary::{
    UnaryKind, prelu_backward, prelu_forward, unary_backward, unary_backward_from_output,
    unary_forward,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{input_at, output_at, run_detached};

/// Large enough to run on alrust's thread pool.
const BIG: usize = 1 << 17;

macro_rules! typed {
    ($double:expr, $f:ident($($a:expr),* $(,)?)) => {
        if $double { $f::<f64>($($a),*) } else { $f::<f32>($($a),*) }
    };
}

fn prod(dims: &[usize]) -> PyResult<usize> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("too many values"))
}

fn unary_kind(name: &str) -> PyResult<UnaryKind> {
    UnaryKind::parse(name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown activation {name:?}")))
}

// ------------------------------------------------------------------- activations

fn unary_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: UnaryKind,
    p: (f64, f64),
    n: usize,
    (x, y): (usize, usize),
) -> PyResult<()> {
    // SAFETY: `_raw.py` passes live, contiguous CPU tensors of `n` values; `y` is a new tensor.
    let (x, y) = unsafe { (input_at::<T>(x, n)?, output_at::<T>(y, n)?) };
    run_detached(py, n >= BIG, || {
        unary_forward(k, T::from_f64(p.0), T::from_f64(p.1), x, y)
    })
}

/// Element-wise activation `kind` with parameters `p`.
#[pyfunction]
fn unary_fwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    p: (f64, f64),
    n: usize,
    io: (usize, usize),
) -> PyResult<()> {
    let k = unary_kind(kind)?;
    typed!(double, unary_fwd_t(py, k, p, n, io))
}

fn unary_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: UnaryKind,
    p: (f64, f64),
    n: usize,
    (x, g, gx): (usize, usize, usize),
) -> PyResult<()> {
    // SAFETY: as in `unary_fwd_t`; `gx` is a new tensor.
    let (x, g, gx) = unsafe {
        (
            input_at::<T>(x, n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
        )
    };
    run_detached(py, n >= BIG, || {
        unary_backward(k, T::from_f64(p.0), T::from_f64(p.1), x, g, gx)
    })
}

/// Gradient of `unary_fwd_at` from the input.
#[pyfunction]
fn unary_bwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    p: (f64, f64),
    n: usize,
    io: (usize, usize, usize),
) -> PyResult<()> {
    let k = unary_kind(kind)?;
    typed!(double, unary_bwd_t(py, k, p, n, io))
}

fn unary_out_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: UnaryKind,
    n: usize,
    (y, g, gx): (usize, usize, usize),
) -> PyResult<()> {
    // SAFETY: as in `unary_fwd_t`; `gx` is a new tensor.
    let (y, g, gx) = unsafe {
        (
            input_at::<T>(y, n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
        )
    };
    run_detached(py, n >= BIG, || unary_backward_from_output(k, y, g, gx))
}

/// Gradient of Tanh or Sigmoid from the forward output `y`.
#[pyfunction]
fn unary_out_bwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    n: usize,
    io: (usize, usize, usize),
) -> PyResult<()> {
    let k = unary_kind(kind)?;
    typed!(double, unary_out_bwd_t(py, k, n, io))
}

fn prelu_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    (o, c, i): (usize, usize, usize),
    nw: usize,
    (w, x, y): (usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[o, c, i])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `y` is new.
    let (w, x, y) = unsafe {
        (
            input_at::<T>(w, nw)?,
            input_at::<T>(x, n)?,
            output_at::<T>(y, n)?,
        )
    };
    run_detached(py, false, || prelu_forward(o, c, i, w, x, y))
}

/// PReLU on `(outer, channels, inner)` with `nw` slopes (1 or `channels`).
#[pyfunction]
fn prelu_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize),
    nw: usize,
    io: (usize, usize, usize),
) -> PyResult<()> {
    typed!(double, prelu_fwd_t(py, shape, nw, io))
}

fn prelu_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (o, c, i): (usize, usize, usize),
    nw: usize,
    (w, x, g, gx, gw): (usize, usize, usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[o, c, i])?;
    // SAFETY: as in `prelu_fwd_t`; `gx` and `gw` are new.
    let (w, x, g, gx, gw) = unsafe {
        (
            input_at::<T>(w, nw)?,
            input_at::<T>(x, n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
            output_at::<T>(gw, nw)?,
        )
    };
    run_detached(py, false, || prelu_backward(o, c, i, w, x, g, gx, gw))
}

/// Gradients of `prelu_fwd_at`.
#[pyfunction]
fn prelu_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize),
    nw: usize,
    io: (usize, usize, usize, usize, usize),
) -> PyResult<()> {
    typed!(double, prelu_bwd_t(py, shape, nw, io))
}

// ------------------------------------------------------------------- softmax

fn softmax_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, w): (usize, usize),
    log: bool,
    scale: f64,
    (x, y): (usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    // SAFETY: live `(r, w)` tensors from `_raw.py`; `y` is new.
    let (x, y) = unsafe { (input_at::<T>(x, n)?, output_at::<T>(y, n)?) };
    run_detached(py, n >= BIG, || {
        softmax_forward(r, w, log, T::from_f64(scale), x, y)
    })
}

/// Softmax or log-softmax of `scale * x` over rows.
#[pyfunction]
fn softmax_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    log: bool,
    scale: f64,
    io: (usize, usize),
) -> PyResult<()> {
    if scale.is_nan() || scale <= 0.0 {
        return Err(PyValueError::new_err("softmax scale must be positive"));
    }
    typed!(double, softmax_fwd_t(py, shape, log, scale, io))
}

fn softmax_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, w): (usize, usize),
    log: bool,
    scale: f64,
    (y, g, gx): (usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    // SAFETY: as in `softmax_fwd_t`; `gx` is new.
    let (y, g, gx) = unsafe {
        (
            input_at::<T>(y, n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
        )
    };
    run_detached(py, n >= BIG, || {
        softmax_backward(r, w, log, T::from_f64(scale), y, g, gx)
    })
}

/// Gradient of `softmax_fwd_at` from its output.
#[pyfunction]
fn softmax_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    log: bool,
    scale: f64,
    io: (usize, usize, usize),
) -> PyResult<()> {
    typed!(double, softmax_bwd_t(py, shape, log, scale, io))
}

// ------------------------------------------------------------------- normalizations

type Six = (usize, usize, usize, usize, usize, usize);
type Eight = (usize, usize, usize, usize, usize, usize, usize, usize);

fn layer_norm_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, wd): (usize, usize),
    eps: f64,
    (hw, hb): (bool, bool),
    (w, b, x, y, m, s): Six,
) -> PyResult<()> {
    let n = prod(&[r, wd])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `y`, `m`, `s` are new.
    let (w, b, x, y, m, s) = unsafe {
        (
            input_at::<T>(w, if hw { wd } else { 0 })?,
            input_at::<T>(b, if hb { wd } else { 0 })?,
            input_at::<T>(x, n)?,
            output_at::<T>(y, n)?,
            output_at::<T>(m, r)?,
            output_at::<T>(s, r)?,
        )
    };
    run_detached(py, n >= BIG, || {
        layer_norm_forward(r, wd, T::from_f64(eps), w, b, x, y, m, s)
    })
}

/// LayerNorm over rows; also writes each row's mean and 1 / std.
#[pyfunction]
fn layer_norm_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    eps: f64,
    has: (bool, bool),
    io: Six,
) -> PyResult<()> {
    typed!(double, layer_norm_fwd_t(py, shape, eps, has, io))
}

fn layer_norm_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, wd): (usize, usize),
    (hw, ww, wb): (bool, bool, bool),
    (w, x, m, s, g, gx, gw, gb): Eight,
) -> PyResult<()> {
    let n = prod(&[r, wd])?;
    // SAFETY: as in `layer_norm_fwd_t`; `gx`, `gw`, `gb` are new.
    let (w, x, m, s, g, gx, gw, gb) = unsafe {
        (
            input_at::<T>(w, if hw { wd } else { 0 })?,
            input_at::<T>(x, n)?,
            input_at::<T>(m, r)?,
            input_at::<T>(s, r)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
            output_at::<T>(gw, if ww { wd } else { 0 })?,
            output_at::<T>(gb, if wb { wd } else { 0 })?,
        )
    };
    run_detached(py, n >= BIG, || {
        layer_norm_backward(r, wd, w, x, m, s, g, gx, gw, gb)
    })
}

/// Gradients of `layer_norm_fwd_at`.
#[pyfunction]
fn layer_norm_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    flags: (bool, bool, bool),
    io: Eight,
) -> PyResult<()> {
    typed!(double, layer_norm_bwd_t(py, shape, flags, io))
}

fn group_norm_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    (n, c, s, gr): (usize, usize, usize, usize),
    eps: f64,
    (hw, hb): (bool, bool),
    (w, b, x, y, m, r): Six,
) -> PyResult<()> {
    let total = prod(&[n, c, s])?;
    let blocks = prod(&[n, gr])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `y`, `m`, `r` are new.
    let (w, b, x, y, m, r) = unsafe {
        (
            input_at::<T>(w, if hw { c } else { 0 })?,
            input_at::<T>(b, if hb { c } else { 0 })?,
            input_at::<T>(x, total)?,
            output_at::<T>(y, total)?,
            output_at::<T>(m, blocks)?,
            output_at::<T>(r, blocks)?,
        )
    };
    run_detached(py, total >= BIG, || {
        group_norm_forward(n, c, s, gr, T::from_f64(eps), w, b, x, y, m, r)
    })
}

/// GroupNorm of `(n, c, s)` with `groups` groups (InstanceNorm: `groups == c`).
#[pyfunction]
fn group_norm_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize, usize),
    eps: f64,
    has: (bool, bool),
    io: Six,
) -> PyResult<()> {
    typed!(double, group_norm_fwd_t(py, shape, eps, has, io))
}

fn group_norm_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (n, c, s, gr): (usize, usize, usize, usize),
    (hw, ww, wb): (bool, bool, bool),
    (w, x, m, r, g, gx, gw, gb): Eight,
) -> PyResult<()> {
    let total = prod(&[n, c, s])?;
    let blocks = prod(&[n, gr])?;
    // SAFETY: as in `group_norm_fwd_t`; `gx`, `gw`, `gb` are new.
    let (w, x, m, r, g, gx, gw, gb) = unsafe {
        (
            input_at::<T>(w, if hw { c } else { 0 })?,
            input_at::<T>(x, total)?,
            input_at::<T>(m, blocks)?,
            input_at::<T>(r, blocks)?,
            input_at::<T>(g, total)?,
            output_at::<T>(gx, total)?,
            output_at::<T>(gw, if ww { c } else { 0 })?,
            output_at::<T>(gb, if wb { c } else { 0 })?,
        )
    };
    run_detached(py, total >= BIG, || {
        group_norm_backward(n, c, s, gr, w, x, m, r, g, gx, gw, gb)
    })
}

/// Gradients of `group_norm_fwd_at`.
#[pyfunction]
fn group_norm_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize, usize),
    flags: (bool, bool, bool),
    io: Eight,
) -> PyResult<()> {
    typed!(double, group_norm_bwd_t(py, shape, flags, io))
}

#[allow(clippy::type_complexity)]
fn batch_norm_train_t<T: KernelFloat>(
    py: Python<'_>,
    (n, c, s): (usize, usize, usize),
    (eps, mo): (f64, f64),
    (hw, hb, hrm, hrv): (bool, bool, bool, bool),
    (w, b, x, y, m, is, rm, rv): Eight,
) -> PyResult<()> {
    let total = prod(&[n, c, s])?;
    let pick = |h: bool| if h { c } else { 0 };
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `y`, `m`, `is` are new; the running
    // statistics are the module's buffers, which nothing else touches during the call.
    let (w, b, x, y, m, is, rm, rv) = unsafe {
        (
            input_at::<T>(w, pick(hw))?,
            input_at::<T>(b, pick(hb))?,
            input_at::<T>(x, total)?,
            output_at::<T>(y, total)?,
            output_at::<T>(m, c)?,
            output_at::<T>(is, c)?,
            output_at::<T>(rm, pick(hrm))?,
            output_at::<T>(rv, pick(hrv))?,
        )
    };
    run_detached(py, total >= BIG, || {
        batch_norm_train_forward(
            n,
            c,
            s,
            T::from_f64(eps),
            T::from_f64(mo),
            w,
            b,
            x,
            y,
            m,
            is,
            rm,
            rv,
        )
    })
}

/// BatchNorm in training mode; updates the running statistics given.
#[pyfunction]
fn batch_norm_train_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize),
    eps_momentum: (f64, f64),
    has: (bool, bool, bool, bool),
    io: Eight,
) -> PyResult<()> {
    typed!(double, batch_norm_train_t(py, shape, eps_momentum, has, io))
}

fn batch_norm_eval_t<T: KernelFloat>(
    py: Python<'_>,
    (n, c, s): (usize, usize, usize),
    (hw, hb): (bool, bool),
    (w, b, m, is, x, y): Six,
) -> PyResult<()> {
    let total = prod(&[n, c, s])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `y` is new.
    let (w, b, m, is, x, y) = unsafe {
        (
            input_at::<T>(w, if hw { c } else { 0 })?,
            input_at::<T>(b, if hb { c } else { 0 })?,
            input_at::<T>(m, c)?,
            input_at::<T>(is, c)?,
            input_at::<T>(x, total)?,
            output_at::<T>(y, total)?,
        )
    };
    run_detached(py, total >= BIG, || {
        apply_affine(n, c, s, w, b, m, is, x, y);
        Ok(())
    })
}

/// BatchNorm with given statistics (`m`, `invstd`).
#[pyfunction]
fn batch_norm_eval_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize),
    has: (bool, bool),
    io: Six,
) -> PyResult<()> {
    typed!(double, batch_norm_eval_t(py, shape, has, io))
}

fn batch_norm_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (n, c, s): (usize, usize, usize),
    training: bool,
    (hw, ww, wb): (bool, bool, bool),
    (w, x, m, is, g, gx, gw, gb): Eight,
) -> PyResult<()> {
    let total = prod(&[n, c, s])?;
    // SAFETY: as in `batch_norm_train_t`; `gx`, `gw`, `gb` are new.
    let (w, x, m, is, g, gx, gw, gb) = unsafe {
        (
            input_at::<T>(w, if hw { c } else { 0 })?,
            input_at::<T>(x, total)?,
            input_at::<T>(m, c)?,
            input_at::<T>(is, c)?,
            input_at::<T>(g, total)?,
            output_at::<T>(gx, total)?,
            output_at::<T>(gw, if ww { c } else { 0 })?,
            output_at::<T>(gb, if wb { c } else { 0 })?,
        )
    };
    run_detached(py, total >= BIG, || {
        batch_norm_backward(n, c, s, training, w, x, m, is, g, gx, gw, gb)
    })
}

/// Gradients of BatchNorm.
#[pyfunction]
fn batch_norm_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize),
    training: bool,
    flags: (bool, bool, bool),
    io: Eight,
) -> PyResult<()> {
    typed!(double, batch_norm_bwd_t(py, shape, training, flags, io))
}

fn lrn_t<T: KernelFloat>(
    py: Python<'_>,
    backward: bool,
    (n, c, s, size): (usize, usize, usize, usize),
    (a, b, k): (f64, f64, f64),
    (x, g, out): (usize, usize, usize),
) -> PyResult<()> {
    let total = prod(&[n, c, s])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `out` is new; `g` is unused (0) in
    // the forward pass.
    let (x, g, out) = unsafe {
        (
            input_at::<T>(x, total)?,
            input_at::<T>(g, if backward { total } else { 0 })?,
            output_at::<T>(out, total)?,
        )
    };
    let (a, b, k) = (T::from_f64(a), T::from_f64(b), T::from_f64(k));
    run_detached(py, total >= BIG, || {
        if backward {
            lrn_backward(n, c, s, size, a, b, k, x, g, out)
        } else {
            lrn_forward(n, c, s, size, a, b, k, x, out)
        }
    })
}

/// LocalResponseNorm (forward, or backward with `backward`) on `(n, c, s)`.
#[pyfunction]
fn lrn_at(
    py: Python<'_>,
    double: bool,
    backward: bool,
    shape: (usize, usize, usize, usize),
    abk: (f64, f64, f64),
    io: (usize, usize, usize),
) -> PyResult<()> {
    typed!(double, lrn_t(py, backward, shape, abk, io))
}

fn weight_norm_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, c): (usize, usize),
    (v, g, w, nr): (usize, usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, c])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `w` and `nr` are new.
    let (v, g, w, nr) = unsafe {
        (
            input_at::<T>(v, n)?,
            input_at::<T>(g, r)?,
            output_at::<T>(w, n)?,
            output_at::<T>(nr, r)?,
        )
    };
    run_detached(py, false, || weight_norm_forward(r, c, v, g, w, nr))
}

/// Weight normalization over rows.
#[pyfunction]
fn weight_norm_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    io: (usize, usize, usize, usize),
) -> PyResult<()> {
    typed!(double, weight_norm_fwd_t(py, shape, io))
}

fn weight_norm_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, c): (usize, usize),
    (v, g, nr, gw, gv, gg): Six,
) -> PyResult<()> {
    let n = prod(&[r, c])?;
    // SAFETY: as in `weight_norm_fwd_t`; `gv` and `gg` are new.
    let (v, g, nr, gw, gv, gg) = unsafe {
        (
            input_at::<T>(v, n)?,
            input_at::<T>(g, r)?,
            input_at::<T>(nr, r)?,
            input_at::<T>(gw, n)?,
            output_at::<T>(gv, n)?,
            output_at::<T>(gg, r)?,
        )
    };
    run_detached(py, false, || {
        weight_norm_backward(r, c, v, g, nr, gw, gv, gg)
    })
}

/// Gradients of `weight_norm_fwd_at`.
#[pyfunction]
fn weight_norm_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    io: Six,
) -> PyResult<()> {
    typed!(double, weight_norm_bwd_t(py, shape, io))
}

fn spectral_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, c): (usize, usize),
    iters: usize,
    eps: f64,
    (w, u, v, out): (usize, usize, usize, usize),
) -> PyResult<f64> {
    let n = prod(&[r, c])?;
    // SAFETY: live tensors from `_raw.py`; `u` and `v` are the parametrization's buffers, which
    // nothing else touches during the call; `out` is new.
    let (w, u, v, out) = unsafe {
        (
            input_at::<T>(w, n)?,
            output_at::<T>(u, r)?,
            output_at::<T>(v, c)?,
            output_at::<T>(out, n)?,
        )
    };
    run_detached(py, false, || {
        spectral_norm_forward(r, c, iters, eps, w, u, v, out)
    })
}

/// Spectral normalization of a `(rows, cols)` weight; returns sigma.
#[pyfunction]
fn spectral_norm_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    iters: usize,
    eps: f64,
    io: (usize, usize, usize, usize),
) -> PyResult<f64> {
    typed!(double, spectral_fwd_t(py, shape, iters, eps, io))
}

fn spectral_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    (r, c): (usize, usize),
    sigma: f64,
    (w, u, v, g, gw): (usize, usize, usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, c])?;
    // SAFETY: as in `spectral_fwd_t`; `gw` is new.
    let (w, u, v, g, gw) = unsafe {
        (
            input_at::<T>(w, n)?,
            input_at::<T>(u, r)?,
            input_at::<T>(v, c)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gw, n)?,
        )
    };
    run_detached(py, false, || {
        spectral_norm_backward(r, c, sigma, w, u, v, g, gw)
    })
}

/// Gradient of `spectral_norm_fwd_at` with respect to the weight.
#[pyfunction]
fn spectral_norm_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    sigma: f64,
    io: (usize, usize, usize, usize, usize),
) -> PyResult<()> {
    typed!(double, spectral_bwd_t(py, shape, sigma, io))
}

// ------------------------------------------------------------------- dropout

fn dropout_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    n: usize,
    p: f64,
    seed: u64,
    (x, y, m): (usize, usize, usize),
) -> PyResult<()> {
    // SAFETY: live tensors of `n` values from `_raw.py`; `y` and the `uint8` mask are new.
    let (x, y, m) = unsafe {
        (
            input_at::<T>(x, n)?,
            output_at::<T>(y, n)?,
            output_at::<u8>(m, n)?,
        )
    };
    run_detached(py, n >= BIG, || dropout_forward(p, seed, x, y, m))
}

/// Dropout with probability `p`, random numbers from `seed`; writes a `uint8` mask.
#[pyfunction]
fn dropout_fwd_at(
    py: Python<'_>,
    double: bool,
    n: usize,
    p: f64,
    seed: u64,
    io: (usize, usize, usize),
) -> PyResult<()> {
    typed!(double, dropout_fwd_t(py, n, p, seed, io))
}

fn dropout_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    n: usize,
    p: f64,
    (m, g, gx): (usize, usize, usize),
) -> PyResult<()> {
    // SAFETY: as in `dropout_fwd_t`; `gx` is new.
    let (m, g, gx) = unsafe {
        (
            input_at::<u8>(m, n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
        )
    };
    run_detached(py, n >= BIG, || dropout_backward(p, m, g, gx))
}

/// Gradient of `dropout_fwd_at`.
#[pyfunction]
fn dropout_bwd_at(
    py: Python<'_>,
    double: bool,
    n: usize,
    p: f64,
    io: (usize, usize, usize),
) -> PyResult<()> {
    typed!(double, dropout_bwd_t(py, n, p, io))
}

fn scale_rows_t<T: KernelFloat>(
    py: Python<'_>,
    (r, w): (usize, usize),
    (s, x, y): (usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    // SAFETY: live tensors of the stated sizes from `_raw.py`; `y` is new.
    let (s, x, y) = unsafe {
        (
            input_at::<T>(s, r)?,
            input_at::<T>(x, n)?,
            output_at::<T>(y, n)?,
        )
    };
    run_detached(py, n >= BIG, || scale_rows(w, s, x, y))
}

/// `y[row] = x[row] * s[row]`.
#[pyfunction]
fn scale_rows_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    io: (usize, usize, usize),
) -> PyResult<()> {
    typed!(double, scale_rows_t(py, shape, io))
}

// ------------------------------------------------------------------- losses

fn point_kind(name: &str) -> PyResult<PointKind> {
    PointKind::parse(name).ok_or_else(|| PyValueError::new_err(format!("unknown loss {name:?}")))
}

fn class_kind(name: &str) -> PyResult<ClassKind> {
    ClassKind::parse(name).ok_or_else(|| PyValueError::new_err(format!("unknown loss {name:?}")))
}

fn point_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: PointKind,
    p: (f64, f64),
    n: usize,
    divisor: f64,
    (a, b, c): (usize, usize, usize),
) -> PyResult<f64> {
    let nc = if k.inputs() == 3 { n } else { 0 };
    // SAFETY: live tensors of `n` values from `_raw.py`.
    let (a, b, c) = unsafe {
        (
            input_at::<T>(a, n)?,
            input_at::<T>(b, n)?,
            input_at::<T>(c, nc)?,
        )
    };
    run_detached(py, n >= BIG, || {
        point_loss_forward(k, p.0, p.1, a, b, c, divisor)
    })
}

/// Point-wise loss `kind`, summed and divided by `divisor`.
#[pyfunction]
fn point_loss_fwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    p: (f64, f64),
    n: usize,
    divisor: f64,
    io: (usize, usize, usize),
) -> PyResult<f64> {
    let k = point_kind(kind)?;
    typed!(double, point_fwd_t(py, k, p, n, divisor, io))
}

#[allow(clippy::type_complexity)]
fn point_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: PointKind,
    p: (f64, f64),
    n: usize,
    scale: f64,
    (a, b, c, ga, gb, gc): Six,
) -> PyResult<()> {
    let nc = if k.inputs() == 3 { n } else { 0 };
    let pick = |addr: usize| if addr == 0 { 0 } else { n };
    // SAFETY: as in `point_fwd_t`; the gradient buffers are new or absent (address 0).
    let (a, b, c, ga, gb, gc) = unsafe {
        (
            input_at::<T>(a, n)?,
            input_at::<T>(b, n)?,
            input_at::<T>(c, nc)?,
            output_at::<T>(ga, pick(ga))?,
            output_at::<T>(gb, pick(gb))?,
            output_at::<T>(gc, pick(gc))?,
        )
    };
    run_detached(py, n >= BIG, || {
        point_loss_backward(k, p.0, p.1, a, b, c, scale, ga, gb, gc)
    })
}

/// Gradients of `point_loss_fwd_at` times `scale`; a gradient address of 0 means not wanted.
#[pyfunction]
fn point_loss_bwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    p: (f64, f64),
    n: usize,
    scale: f64,
    io: Six,
) -> PyResult<()> {
    let k = point_kind(kind)?;
    typed!(double, point_bwd_t(py, k, p, n, scale, io))
}

fn class_fwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: ClassKind,
    p: (f64, f64),
    (r, w): (usize, usize),
    divisor: f64,
    (x, t): (usize, usize),
) -> PyResult<f64> {
    let n = prod(&[r, w])?;
    // SAFETY: live `(r, w)` logits and `(r,)` int64 targets from `_raw.py`.
    let (x, t) = unsafe { (input_at::<T>(x, n)?, input_at::<i64>(t, r)?) };
    run_detached(py, n >= BIG, || {
        class_loss_forward(k, p.0, p.1, r, w, x, t, divisor)
    })
}

/// Class loss `kind` over rows, summed and divided by `divisor`.
#[pyfunction]
fn class_loss_fwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    p: (f64, f64),
    shape: (usize, usize),
    divisor: f64,
    io: (usize, usize),
) -> PyResult<f64> {
    let k = class_kind(kind)?;
    typed!(double, class_fwd_t(py, k, p, shape, divisor, io))
}

fn class_bwd_t<T: KernelFloat>(
    py: Python<'_>,
    k: ClassKind,
    p: (f64, f64),
    (r, w): (usize, usize),
    scale: f64,
    (x, t, gx): (usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    // SAFETY: as in `class_fwd_t`; `gx` is new.
    let (x, t, gx) = unsafe {
        (
            input_at::<T>(x, n)?,
            input_at::<i64>(t, r)?,
            output_at::<T>(gx, n)?,
        )
    };
    run_detached(py, n >= BIG, || {
        class_loss_backward(k, p.0, p.1, r, w, x, t, scale, gx)
    })
}

/// Gradient of `class_loss_fwd_at` times `scale`.
#[pyfunction]
fn class_loss_bwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    p: (f64, f64),
    shape: (usize, usize),
    scale: f64,
    io: (usize, usize, usize),
) -> PyResult<()> {
    let k = class_kind(kind)?;
    typed!(double, class_bwd_t(py, k, p, shape, scale, io))
}

fn tversky_t<T: KernelFloat>(
    py: Python<'_>,
    backward: bool,
    (r, w): (usize, usize),
    (a, b, e): (f64, f64, f64),
    (p, t, g, out): (usize, usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    // SAFETY: live tensors from `_raw.py`; `out` is new (`(r,)` forward, `(r, w)` backward).
    let (p, t, g, out) = unsafe {
        (
            input_at::<T>(p, n)?,
            input_at::<T>(t, n)?,
            input_at::<T>(g, if backward { r } else { 0 })?,
            output_at::<T>(out, if backward { n } else { r })?,
        )
    };
    run_detached(py, n >= BIG, || {
        if backward {
            tversky_backward(r, w, a, b, e, p, t, g, out)
        } else {
            tversky_forward(r, w, a, b, e, p, t, out)
        }
    })
}

/// Tversky loss per row (forward), or its gradient given per-row `g` (backward).
#[pyfunction]
fn tversky_at(
    py: Python<'_>,
    double: bool,
    backward: bool,
    shape: (usize, usize),
    abe: (f64, f64, f64),
    io: (usize, usize, usize, usize),
) -> PyResult<()> {
    typed!(double, tversky_t(py, backward, shape, abe, io))
}

fn cosine_t<T: KernelFloat>(
    py: Python<'_>,
    backward: bool,
    (r, w): (usize, usize),
    margin: f64,
    (x1, x2, y, g, o1, o2): Six,
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    // SAFETY: live tensors from `_raw.py`; outputs are new (`o2` only in the backward pass).
    let (x1, x2, y, g, o1, o2) = unsafe {
        (
            input_at::<T>(x1, n)?,
            input_at::<T>(x2, n)?,
            input_at::<T>(y, r)?,
            input_at::<T>(g, if backward { r } else { 0 })?,
            output_at::<T>(o1, if backward { n } else { r })?,
            output_at::<T>(o2, if backward { n } else { 0 })?,
        )
    };
    run_detached(py, false, || {
        if backward {
            cosine_embedding_backward(r, w, margin, x1, x2, y, g, o1, o2)
        } else {
            cosine_embedding_forward(r, w, margin, x1, x2, y, o1)
        }
    })
}

/// Cosine embedding loss per row, or its gradients.
#[pyfunction]
fn cosine_embedding_at(
    py: Python<'_>,
    double: bool,
    backward: bool,
    shape: (usize, usize),
    margin: f64,
    io: Six,
) -> PyResult<()> {
    typed!(double, cosine_t(py, backward, shape, margin, io))
}

#[allow(clippy::type_complexity)]
fn triplet_t<T: KernelFloat>(
    py: Python<'_>,
    backward: bool,
    (r, w): (usize, usize),
    (margin, eps, swap): (f64, f64, bool),
    (a, p, ng, g, oa, op, on): (usize, usize, usize, usize, usize, usize, usize),
) -> PyResult<()> {
    let n = prod(&[r, w])?;
    let out = if backward { n } else { 0 };
    // SAFETY: live tensors from `_raw.py`; outputs are new.
    let (a, p, ng, g, oa, op, on) = unsafe {
        (
            input_at::<T>(a, n)?,
            input_at::<T>(p, n)?,
            input_at::<T>(ng, n)?,
            input_at::<T>(g, if backward { r } else { 0 })?,
            output_at::<T>(oa, if backward { n } else { r })?,
            output_at::<T>(op, out)?,
            output_at::<T>(on, out)?,
        )
    };
    run_detached(py, false, || {
        if backward {
            triplet_backward(r, w, margin, eps, swap, a, p, ng, g, oa, op, on)
        } else {
            triplet_forward(r, w, margin, eps, swap, a, p, ng, oa)
        }
    })
}

/// Triplet margin loss per row (p = 2), or its gradients.
#[pyfunction]
fn triplet_at(
    py: Python<'_>,
    double: bool,
    backward: bool,
    shape: (usize, usize),
    params: (f64, f64, bool),
    io: (usize, usize, usize, usize, usize, usize, usize),
) -> PyResult<()> {
    typed!(double, triplet_t(py, backward, shape, params, io))
}

// ------------------------------------------------------------------- self-supervised, CTC

fn vicreg_t<T: KernelFloat>(
    py: Python<'_>,
    (n, d): (usize, usize),
    c: (f64, f64, f64, f64, f64),
    want: bool,
    (a, b, ga, gb): (usize, usize, usize, usize),
) -> PyResult<f64> {
    let total = prod(&[n, d])?;
    let gl = if want { total } else { 0 };
    // SAFETY: live `(n, d)` tensors from `_raw.py`; gradient buffers are new.
    let (a, b, ga, gb) = unsafe {
        (
            input_at::<T>(a, total)?,
            input_at::<T>(b, total)?,
            output_at::<T>(ga, gl)?,
            output_at::<T>(gb, gl)?,
        )
    };
    let k = VicregCoeffs {
        sim: c.0,
        std: c.1,
        cov: c.2,
        gamma: c.3,
        eps: c.4,
    };
    run_detached(py, true, || vicreg(n, d, k, a, b, want, ga, gb))
}

/// VICReg loss, and its gradients with `want_grad`.
#[pyfunction]
fn vicreg_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    coeffs: (f64, f64, f64, f64, f64),
    want_grad: bool,
    io: (usize, usize, usize, usize),
) -> PyResult<f64> {
    typed!(double, vicreg_t(py, shape, coeffs, want_grad, io))
}

fn barlow_t<T: KernelFloat>(
    py: Python<'_>,
    (n, d): (usize, usize),
    (l, e): (f64, f64),
    want: bool,
    (a, b, ga, gb): (usize, usize, usize, usize),
) -> PyResult<f64> {
    let total = prod(&[n, d])?;
    let gl = if want { total } else { 0 };
    // SAFETY: as in `vicreg_t`.
    let (a, b, ga, gb) = unsafe {
        (
            input_at::<T>(a, total)?,
            input_at::<T>(b, total)?,
            output_at::<T>(ga, gl)?,
            output_at::<T>(gb, gl)?,
        )
    };
    run_detached(py, true, || barlow_twins(n, d, l, e, a, b, want, ga, gb))
}

/// Barlow Twins loss, and its gradients with `want_grad`.
#[pyfunction]
fn barlow_twins_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    lambd_eps: (f64, f64),
    want_grad: bool,
    io: (usize, usize, usize, usize),
) -> PyResult<f64> {
    typed!(double, barlow_t(py, shape, lambd_eps, want_grad, io))
}

fn dino_t<T: KernelFloat>(
    py: Python<'_>,
    (vs, vt, n, k): (usize, usize, usize, usize),
    (st, tt): (f64, f64),
    want: bool,
    (s, t, c, gs): (usize, usize, usize, usize),
) -> PyResult<f64> {
    let ns = prod(&[vs, n, k])?;
    let nt = prod(&[vt, n, k])?;
    // SAFETY: live tensors from `_raw.py`; `gs` is new.
    let (s, t, c, gs) = unsafe {
        (
            input_at::<T>(s, ns)?,
            input_at::<T>(t, nt)?,
            input_at::<T>(c, k)?,
            output_at::<T>(gs, if want { ns } else { 0 })?,
        )
    };
    run_detached(py, true, || dino(vs, vt, n, k, st, tt, s, t, c, want, gs))
}

/// DINO loss, and the student gradient with `want_grad`.
#[pyfunction]
fn dino_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize, usize),
    temps: (f64, f64),
    want_grad: bool,
    io: (usize, usize, usize, usize),
) -> PyResult<f64> {
    typed!(double, dino_t(py, shape, temps, want_grad, io))
}

#[allow(clippy::type_complexity)]
fn ctc_t<T: KernelFloat>(
    py: Python<'_>,
    (t, n, c, blank): (usize, usize, usize, usize),
    ntargets: usize,
    zero_inf: bool,
    want: bool,
    (lp, tg, il, tl, nll, wts, grad): (usize, usize, usize, usize, usize, usize, usize),
) -> PyResult<()> {
    let total = prod(&[t, n, c])?;
    // SAFETY: live tensors from `_raw.py`: float log-probabilities, int64 targets and lengths,
    // float64 `nll` (new) and weights; `grad` is new.
    let (lp, tg, il, tl, nll, wts, grad) = unsafe {
        (
            input_at::<T>(lp, total)?,
            input_at::<i64>(tg, ntargets)?,
            input_at::<i64>(il, n)?,
            input_at::<i64>(tl, n)?,
            output_at::<f64>(nll, n)?,
            input_at::<f64>(wts, if want { n } else { 0 })?,
            output_at::<T>(grad, if want { total } else { 0 })?,
        )
    };
    let sh = CtcShape { t, n, c, blank };
    run_detached(py, true, || {
        ctc(
            sh,
            lp,
            tg,
            il,
            tl,
            nll,
            wts,
            zero_inf,
            if want { Some(grad) } else { None },
        )
    })
}

/// CTC negative log likelihood per sample and, with `want_grad`, the weighted gradient.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ctc_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize, usize, usize),
    ntargets: usize,
    zero_inf: bool,
    want_grad: bool,
    io: (usize, usize, usize, usize, usize, usize, usize),
) -> PyResult<()> {
    typed!(double, ctc_t(py, shape, ntargets, zero_inf, want_grad, io))
}

/// Adds this module's functions to `_alrust_rs`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unary_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(unary_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(unary_out_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(prelu_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(prelu_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(softmax_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(softmax_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(layer_norm_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(layer_norm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(group_norm_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(group_norm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(batch_norm_train_at, m)?)?;
    m.add_function(wrap_pyfunction!(batch_norm_eval_at, m)?)?;
    m.add_function(wrap_pyfunction!(batch_norm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(lrn_at, m)?)?;
    m.add_function(wrap_pyfunction!(weight_norm_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(weight_norm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_norm_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_norm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(dropout_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(dropout_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(scale_rows_at, m)?)?;
    m.add_function(wrap_pyfunction!(point_loss_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(point_loss_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(class_loss_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(class_loss_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(tversky_at, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_embedding_at, m)?)?;
    m.add_function(wrap_pyfunction!(triplet_at, m)?)?;
    m.add_function(wrap_pyfunction!(vicreg_at, m)?)?;
    m.add_function(wrap_pyfunction!(barlow_twins_at, m)?)?;
    m.add_function(wrap_pyfunction!(dino_at, m)?)?;
    m.add_function(wrap_pyfunction!(ctc_at, m)?)?;
    Ok(())
}
