// SPDX-License-Identifier: MIT OR Apache-2.0
//! PyO3 0.30 + rust-numpy 0.30 bindings for `alrust`.
//!
//! Safety & FFI policy:
//! - Every array validates dtype, dimensionality, shape, and C-contiguity before borrowing slices.
//! - Long computations run inside `py.detach` (GIL released) and `std::panic::catch_unwind`.
//! - Rust errors map cleanly to Python `ValueError` / `TypeError` / `IndexError`; never panic across FFI.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use alrust_core::activations::{
    ACTIVATION_PAR_THRESHOLD, ActivationKind, activation_backward, activation_backward_into,
    activation_forward, activation_forward_into,
};
use alrust_core::cells::{
    Cell, CellGrads, CellInput, IndRnn, MinGru, MinLstm, Qrnn, RgLru, Sru, cell_backward,
    cell_forward,
};
use alrust_core::error::AlRustError;
use alrust_core::gemm::{GemmBackend, KernelFloat};
use alrust_core::glu::{GluKind, glu_backward, glu_forward, glu_may_parallelize};
use alrust_core::graph::{SAMPLE_PAR_THRESHOLD, csr_sample_neighbors, csr_sample_subgraph};
use alrust_core::gru::{
    GruGradsMut, GruInput, GruTape, packed_gru_backward_into, packed_gru_forward_into,
};
use alrust_core::lstm::{
    LstmGradsMut, LstmInput, LstmTape, lstm_may_parallelize, packed_lstm_backward_into,
    packed_lstm_forward_into,
};
use alrust_core::rms_norm::{rms_norm_backward, rms_norm_forward, rms_norm_may_parallelize};
use alrust_core::rnn::{
    PreparedRnnWeights, RnnGradsMut, jagged_layout, jagged_tanh_rnn_forward_into,
    packed_tanh_rnn_backward, packed_tanh_rnn_backward_into, packed_tanh_rnn_forward,
    packed_tanh_rnn_forward_into, packed_tanh_rnn_forward_prepared, rnn_may_parallelize,
};
use alrust_core::scan::{
    Lanes, complex_scan_backward, complex_scan_columns_backward, complex_scan_columns_forward,
    complex_scan_forward, linear_scan_backward, linear_scan_forward, scan_may_parallelize,
};
use alrust_core::sparsemax::{sparsemax_backward, sparsemax_forward, sparsemax_may_parallelize};
use alrust_core::stack::{Columns, copy_may_parallelize, copy_rows, reversed_rows};
use numpy::ndarray::{Array, IxDyn};
use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

/// Duration of the most recent kernel, without the Python and FFI layers around it.
static LAST_KERNEL_NS: AtomicU64 = AtomicU64::new(0);

static CUSTOM_POOL: RwLock<Option<rayon::ThreadPool>> = RwLock::new(None);

fn to_py_err(err: AlRustError) -> PyErr {
    match err {
        AlRustError::InvalidShape(msg)
        | AlRustError::InvalidArgument(msg)
        | AlRustError::Unsupported(msg) => PyValueError::new_err(msg),
        AlRustError::IndexOutOfBounds(msg) => PyIndexError::new_err(msg),
    }
}

/// Run `f` with the GIL released and panics caught.
///
/// `may_parallelize` must be true whenever `f` can reach a Rayon call. Only then is `f` moved into
/// the pool made by `set_num_threads`: that hand-off wakes another thread (tens of microseconds),
/// which would dominate small low-latency calls that run on one thread anyway.
fn run_detached<F, R>(py: Python<'_>, may_parallelize: bool, f: F) -> PyResult<R>
where
    F: FnOnce() -> alrust_core::Result<R> + Send,
    R: Send,
{
    let f = move || {
        let start = Instant::now();
        let out = f();
        LAST_KERNEL_NS.store(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    };
    let res = py.detach(|| {
        catch_unwind(AssertUnwindSafe(|| {
            if !may_parallelize {
                return f();
            }
            let guard = CUSTOM_POOL.read().unwrap_or_else(|p| p.into_inner());
            if let Some(pool) = guard.as_ref() {
                pool.install(f)
            } else {
                f()
            }
        }))
    });

    match res {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(err)) => Err(to_py_err(err)),
        Err(_) => Err(PyRuntimeError::new_err(
            "internal panic in alrust Rust kernel (caught at FFI boundary)",
        )),
    }
}

fn parse_backend(backend: &str) -> PyResult<GemmBackend> {
    match backend {
        "auto" => Ok(GemmBackend::Auto),
        "faer" => Ok(GemmBackend::Faer),
        "matrixmultiply" => Ok(GemmBackend::MatrixMultiply),
        other => Err(PyValueError::new_err(format!(
            "unknown GEMM backend '{other}'; expected 'auto', 'faer' or 'matrixmultiply'"
        ))),
    }
}

fn parse_activation(kind: &str) -> PyResult<ActivationKind> {
    match kind {
        "gelu" | "gelu_exact" => Ok(ActivationKind::GeluExact),
        "gelu_tanh" => Ok(ActivationKind::GeluTanh),
        "silu" => Ok(ActivationKind::SiLU),
        "mish" => Ok(ActivationKind::Mish),
        other => Err(PyValueError::new_err(format!(
            "unknown activation '{other}'; expected 'gelu_exact', 'gelu_tanh', 'silu', or 'mish'"
        ))),
    }
}

fn require_contiguous_1d<'a, T: Element>(
    arr: &'a PyReadonlyArray1<'a, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "argument '{name}' must be a contiguous 1D array (got non-contiguous strides)"
        ))
    })
}

fn require_contiguous_2d<'a, T: Element>(
    arr: &'a PyReadonlyArray2<'a, T>,
    name: &str,
) -> PyResult<(&'a [T], [usize; 2])> {
    let shape = arr.shape();
    let slice = arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "argument '{name}' must be a C-contiguous 2D array (got non-contiguous strides)"
        ))
    })?;
    Ok((slice, [shape[0], shape[1]]))
}

fn require_contiguous_dyn<'a, T: Element>(
    arr: &'a PyReadonlyArrayDyn<'a, T>,
    name: &str,
) -> PyResult<(&'a [T], Vec<usize>)> {
    let shape = arr.shape().to_vec();
    let slice = arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!(
            "argument '{name}' must be a C-contiguous array (got non-contiguous strides)"
        ))
    })?;
    Ok((slice, shape))
}

fn vec_to_pyarray2<'py, T: Element>(
    py: Python<'py>,
    vec: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let arr = Array::from_shape_vec((rows, cols), vec)
        .map_err(|e| PyValueError::new_err(format!("shape conversion failed: {e}")))?;
    Ok(PyArray::from_owned_array(py, arr))
}

fn vec_to_pyarray_dyn<'py, T: Element>(
    py: Python<'py>,
    vec: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let arr = Array::from_shape_vec(IxDyn(shape), vec)
        .map_err(|e| PyValueError::new_err(format!("shape conversion failed: {e}")))?;
    Ok(PyArray::from_owned_array(py, arr))
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Nanoseconds spent inside the most recent CPU kernel of any thread. For benchmarks.
#[pyfunction]
fn last_kernel_ns() -> u64 {
    LAST_KERNEL_NS.load(Ordering::Relaxed)
}

#[pyfunction]
fn set_num_threads(num_threads: usize) -> PyResult<()> {
    if num_threads == 0 {
        let mut guard = CUSTOM_POOL.write().unwrap_or_else(|p| p.into_inner());
        *guard = None;
        return Ok(());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("failed to create rayon threadpool: {e}")))?;
    let mut guard = CUSTOM_POOL.write().unwrap_or_else(|p| p.into_inner());
    *guard = Some(pool);
    Ok(())
}

#[pyfunction]
fn get_num_threads() -> usize {
    let guard = CUSTOM_POOL.read().unwrap_or_else(|p| p.into_inner());
    if let Some(pool) = guard.as_ref() {
        pool.current_num_threads()
    } else {
        rayon::current_num_threads()
    }
}

type RnnFwdArrays<'py, T> = (Bound<'py, PyArray2<T>>, Bound<'py, PyArray2<T>>);
type CsrSampleArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

#[allow(clippy::too_many_arguments)]
fn packed_rnn_fwd_typed<'py, T: KernelFloat + Element>(
    py: Python<'py>,
    x_packed: PyReadonlyArray2<'py, T>,
    batch_sizes: PyReadonlyArray1<'py, i64>,
    h_0: PyReadonlyArray2<'py, T>,
    w_ih: PyReadonlyArray2<'py, T>,
    w_hh: PyReadonlyArray2<'py, T>,
    b_ih: Option<PyReadonlyArray1<'py, T>>,
    b_hh: Option<PyReadonlyArray1<'py, T>>,
    backend: GemmBackend,
) -> PyResult<RnnFwdArrays<'py, T>> {
    let (x_s, x_shape) = require_contiguous_2d(&x_packed, "x_packed")?;
    let bs_s = require_contiguous_1d(&batch_sizes, "batch_sizes")?;
    let (h0_s, h0_shape) = require_contiguous_2d(&h_0, "h_0")?;
    let (wih_s, wih_shape) = require_contiguous_2d(&w_ih, "w_ih")?;
    let (whh_s, whh_shape) = require_contiguous_2d(&w_hh, "w_hh")?;

    let bih_s = match b_ih.as_ref() {
        Some(b) => Some(require_contiguous_1d(b, "b_ih")?),
        None => None,
    };
    let bhh_s = match b_hh.as_ref() {
        Some(b) => Some(require_contiguous_1d(b, "b_hh")?),
        None => None,
    };

    let input_size = x_shape[1];
    let hidden_size = wih_shape[0];
    if wih_shape[1] != input_size {
        return Err(PyValueError::new_err(format!(
            "w_ih shape {:?} incompatible with input_size {input_size}",
            wih_shape
        )));
    }
    if whh_shape != [hidden_size, hidden_size] {
        return Err(PyValueError::new_err(format!(
            "w_hh shape {:?} must be [{hidden_size}, {hidden_size}]",
            whh_shape
        )));
    }
    if h0_shape[1] != hidden_size {
        return Err(PyValueError::new_err(format!(
            "h_0 shape {:?} incompatible with hidden_size {hidden_size}",
            h0_shape
        )));
    }

    let mut bs_usize = Vec::with_capacity(bs_s.len());
    for (idx, &v) in bs_s.iter().enumerate() {
        if v <= 0 {
            return Err(PyValueError::new_err(format!(
                "batch_sizes[{idx}] must be > 0, got {v}"
            )));
        }
        bs_usize.push(v as usize);
    }

    let out = run_detached(
        py,
        rnn_may_parallelize::<T>(x_shape[0], input_size, hidden_size, backend),
        || {
            packed_tanh_rnn_forward(
                x_s,
                &bs_usize,
                h0_s,
                wih_s,
                whh_s,
                bih_s,
                bhh_s,
                input_size,
                hidden_size,
                backend,
            )
        },
    )?;

    let total_tokens = x_shape[0];
    let batch_b = h0_shape[0];
    let y_arr = vec_to_pyarray2(py, out.y_packed, total_tokens, hidden_size)?;
    let hn_arr = vec_to_pyarray2(py, out.h_n, batch_b, hidden_size)?;
    Ok((y_arr, hn_arr))
}

#[pyfunction]
#[pyo3(signature = (x_packed, batch_sizes, h_0, w_ih, w_hh, b_ih=None, b_hh=None, backend="auto"))]
#[allow(clippy::too_many_arguments)]
fn packed_rnn_tanh_forward<'py>(
    py: Python<'py>,
    x_packed: &Bound<'py, PyAny>,
    batch_sizes: PyReadonlyArray1<'py, i64>,
    h_0: &Bound<'py, PyAny>,
    w_ih: &Bound<'py, PyAny>,
    w_hh: &Bound<'py, PyAny>,
    b_ih: Option<&Bound<'py, PyAny>>,
    b_hh: Option<&Bound<'py, PyAny>>,
    backend: &str,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let gemm_backend = parse_backend(backend)?;

    if let Ok(x32) = x_packed.extract::<PyReadonlyArray2<'py, f32>>() {
        let h0_32 = h_0
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("h_0 must match float32 dtype and 2D shape"))?;
        let wih_32 = w_ih
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("w_ih must match float32 dtype and 2D shape"))?;
        let whh_32 = w_hh
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("w_hh must match float32 dtype and 2D shape"))?;
        let bih_32 =
            match b_ih {
                Some(b) => Some(b.extract::<PyReadonlyArray1<'py, f32>>().map_err(|_| {
                    PyTypeError::new_err("b_ih must match float32 dtype and 1D shape")
                })?),
                None => None,
            };
        let bhh_32 =
            match b_hh {
                Some(b) => Some(b.extract::<PyReadonlyArray1<'py, f32>>().map_err(|_| {
                    PyTypeError::new_err("b_hh must match float32 dtype and 1D shape")
                })?),
                None => None,
            };
        let (y, hn) = packed_rnn_fwd_typed::<f32>(
            py,
            x32,
            batch_sizes,
            h0_32,
            wih_32,
            whh_32,
            bih_32,
            bhh_32,
            gemm_backend,
        )?;
        return Ok((y.into_any().unbind(), hn.into_any().unbind()));
    }

    if let Ok(x64) = x_packed.extract::<PyReadonlyArray2<'py, f64>>() {
        let h0_64 = h_0
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("h_0 must match float64 dtype and 2D shape"))?;
        let wih_64 = w_ih
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("w_ih must match float64 dtype and 2D shape"))?;
        let whh_64 = w_hh
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("w_hh must match float64 dtype and 2D shape"))?;
        let bih_64 =
            match b_ih {
                Some(b) => Some(b.extract::<PyReadonlyArray1<'py, f64>>().map_err(|_| {
                    PyTypeError::new_err("b_ih must match float64 dtype and 1D shape")
                })?),
                None => None,
            };
        let bhh_64 =
            match b_hh {
                Some(b) => Some(b.extract::<PyReadonlyArray1<'py, f64>>().map_err(|_| {
                    PyTypeError::new_err("b_hh must match float64 dtype and 1D shape")
                })?),
                None => None,
            };
        let (y, hn) = packed_rnn_fwd_typed::<f64>(
            py,
            x64,
            batch_sizes,
            h0_64,
            wih_64,
            whh_64,
            bih_64,
            bhh_64,
            gemm_backend,
        )?;
        return Ok((y.into_any().unbind(), hn.into_any().unbind()));
    }

    Err(PyTypeError::new_err(
        "x_packed must be a 2D float32 or float64 NumPy array",
    ))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn packed_rnn_bwd_typed<'py, T: KernelFloat + Element>(
    py: Python<'py>,
    grad_y_packed: PyReadonlyArray2<'py, T>,
    grad_h_n: PyReadonlyArray2<'py, T>,
    x_packed: PyReadonlyArray2<'py, T>,
    y_packed: PyReadonlyArray2<'py, T>,
    batch_sizes: PyReadonlyArray1<'py, i64>,
    h_0: PyReadonlyArray2<'py, T>,
    w_ih: PyReadonlyArray2<'py, T>,
    w_hh: PyReadonlyArray2<'py, T>,
    backend: GemmBackend,
) -> PyResult<(
    Bound<'py, PyArray2<T>>,
    Bound<'py, PyArray2<T>>,
    Bound<'py, PyArray2<T>>,
    Bound<'py, PyArray2<T>>,
    Bound<'py, PyArray1<T>>,
    Bound<'py, PyArray1<T>>,
)> {
    let (gy_s, gy_shape) = require_contiguous_2d(&grad_y_packed, "grad_y_packed")?;
    let (ghn_s, ghn_shape) = require_contiguous_2d(&grad_h_n, "grad_h_n")?;
    let (x_s, x_shape) = require_contiguous_2d(&x_packed, "x_packed")?;
    let (y_s, y_shape) = require_contiguous_2d(&y_packed, "y_packed")?;
    let bs_s = require_contiguous_1d(&batch_sizes, "batch_sizes")?;
    let (h0_s, h0_shape) = require_contiguous_2d(&h_0, "h_0")?;
    let (wih_s, wih_shape) = require_contiguous_2d(&w_ih, "w_ih")?;
    let (whh_s, whh_shape) = require_contiguous_2d(&w_hh, "w_hh")?;

    let input_size = x_shape[1];
    let hidden_size = wih_shape[0];
    if y_shape != gy_shape || y_shape != [x_shape[0], hidden_size] {
        return Err(PyValueError::new_err(
            "y_packed / grad_y_packed shape mismatch",
        ));
    }
    if ghn_shape != h0_shape {
        return Err(PyValueError::new_err("grad_h_n shape must match h_0"));
    }
    if wih_shape[1] != input_size || whh_shape != [hidden_size, hidden_size] {
        return Err(PyValueError::new_err("weight matrix shape mismatch"));
    }

    let mut bs_usize = Vec::with_capacity(bs_s.len());
    for (idx, &v) in bs_s.iter().enumerate() {
        if v <= 0 {
            return Err(PyValueError::new_err(format!(
                "batch_sizes[{idx}] must be > 0, got {v}"
            )));
        }
        bs_usize.push(v as usize);
    }

    let out = run_detached(
        py,
        rnn_may_parallelize::<T>(x_shape[0], input_size, hidden_size, backend),
        || {
            packed_tanh_rnn_backward(
                gy_s,
                ghn_s,
                x_s,
                y_s,
                &bs_usize,
                h0_s,
                wih_s,
                whh_s,
                input_size,
                hidden_size,
                backend,
            )
        },
    )?;

    Ok((
        vec_to_pyarray2(py, out.dx_packed, x_shape[0], input_size)?,
        vec_to_pyarray2(py, out.dh_0, h0_shape[0], hidden_size)?,
        vec_to_pyarray2(py, out.dw_ih, hidden_size, input_size)?,
        vec_to_pyarray2(py, out.dw_hh, hidden_size, hidden_size)?,
        out.db_ih.into_pyarray(py),
        out.db_hh.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (grad_y_packed, grad_h_n, x_packed, y_packed, batch_sizes, h_0, w_ih, w_hh, backend="auto"))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn packed_rnn_tanh_backward<'py>(
    py: Python<'py>,
    grad_y_packed: &Bound<'py, PyAny>,
    grad_h_n: &Bound<'py, PyAny>,
    x_packed: &Bound<'py, PyAny>,
    y_packed: &Bound<'py, PyAny>,
    batch_sizes: PyReadonlyArray1<'py, i64>,
    h_0: &Bound<'py, PyAny>,
    w_ih: &Bound<'py, PyAny>,
    w_hh: &Bound<'py, PyAny>,
    backend: &str,
) -> PyResult<(
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
    Py<PyAny>,
)> {
    let gemm_backend = parse_backend(backend)?;

    if let Ok(x32) = x_packed.extract::<PyReadonlyArray2<'py, f32>>() {
        let gy32 = grad_y_packed
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("grad_y_packed must be float32 2D"))?;
        let ghn32 = grad_h_n
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("grad_h_n must be float32 2D"))?;
        let y32 = y_packed
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("y_packed must be float32 2D"))?;
        let h0_32 = h_0
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("h_0 must be float32 2D"))?;
        let wih32 = w_ih
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("w_ih must be float32 2D"))?;
        let whh32 = w_hh
            .extract::<PyReadonlyArray2<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("w_hh must be float32 2D"))?;
        let (dx, dh0, dwih, dwhh, dbih, dbhh) = packed_rnn_bwd_typed::<f32>(
            py,
            gy32,
            ghn32,
            x32,
            y32,
            batch_sizes,
            h0_32,
            wih32,
            whh32,
            gemm_backend,
        )?;
        return Ok((
            dx.into_any().unbind(),
            dh0.into_any().unbind(),
            dwih.into_any().unbind(),
            dwhh.into_any().unbind(),
            dbih.into_any().unbind(),
            dbhh.into_any().unbind(),
        ));
    }

    if let Ok(x64) = x_packed.extract::<PyReadonlyArray2<'py, f64>>() {
        let gy64 = grad_y_packed
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("grad_y_packed must be float64 2D"))?;
        let ghn64 = grad_h_n
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("grad_h_n must be float64 2D"))?;
        let y64 = y_packed
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("y_packed must be float64 2D"))?;
        let h0_64 = h_0
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("h_0 must be float64 2D"))?;
        let wih64 = w_ih
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("w_ih must be float64 2D"))?;
        let whh64 = w_hh
            .extract::<PyReadonlyArray2<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("w_hh must be float64 2D"))?;
        let (dx, dh0, dwih, dwhh, dbih, dbhh) = packed_rnn_bwd_typed::<f64>(
            py,
            gy64,
            ghn64,
            x64,
            y64,
            batch_sizes,
            h0_64,
            wih64,
            whh64,
            gemm_backend,
        )?;
        return Ok((
            dx.into_any().unbind(),
            dh0.into_any().unbind(),
            dwih.into_any().unbind(),
            dwhh.into_any().unbind(),
            dbih.into_any().unbind(),
            dbhh.into_any().unbind(),
        ));
    }

    Err(PyTypeError::new_err(
        "x_packed must be a 2D float32 or float64 NumPy array",
    ))
}

enum PreparedWeightsVariant {
    F32(PreparedRnnWeights<f32>),
    F64(PreparedRnnWeights<f64>),
}

fn prepared_matches<'py, T: KernelFloat + Element>(
    prep: &PreparedRnnWeights<T>,
    w_ih: &Bound<'py, PyAny>,
    w_hh: &Bound<'py, PyAny>,
    b_ih: Option<&Bound<'py, PyAny>>,
    b_hh: Option<&Bound<'py, PyAny>>,
) -> bool {
    // Any extraction failure means the dtype, rank or layout changed, i.e. "does not match".
    let (Ok(wih), Ok(whh)) = (
        w_ih.extract::<PyReadonlyArray2<'py, T>>(),
        w_hh.extract::<PyReadonlyArray2<'py, T>>(),
    ) else {
        return false;
    };
    if wih.shape() != [prep.hidden_size, prep.input_size] {
        return false;
    }
    let bih = b_ih.map(|b| b.extract::<PyReadonlyArray1<'py, T>>());
    let bhh = b_hh.map(|b| b.extract::<PyReadonlyArray1<'py, T>>());
    if matches!(bih, Some(Err(_))) || matches!(bhh, Some(Err(_))) {
        return false;
    }
    let (bih, bhh) = (bih.and_then(Result::ok), bhh.and_then(Result::ok));
    let bih_s = bih.as_ref().map(|b| b.as_slice());
    let bhh_s = bhh.as_ref().map(|b| b.as_slice());
    if matches!(bih_s, Some(Err(_))) || matches!(bhh_s, Some(Err(_))) {
        return false;
    }
    match (wih.as_slice(), whh.as_slice()) {
        (Ok(wih_s), Ok(whh_s)) => prep.matches(
            wih_s,
            whh_s,
            bih_s.and_then(Result::ok),
            bhh_s.and_then(Result::ok),
        ),
        _ => false,
    }
}

/// Pre-packed RNN weights cache for low-latency repeated CPU inference.
#[pyclass]
struct PreparedRnn {
    inner: PreparedWeightsVariant,
}

#[pymethods]
impl PreparedRnn {
    #[new]
    #[pyo3(signature = (w_ih, w_hh, b_ih=None, b_hh=None))]
    fn new<'py>(
        w_ih: &Bound<'py, PyAny>,
        w_hh: &Bound<'py, PyAny>,
        b_ih: Option<&Bound<'py, PyAny>>,
        b_hh: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        if let Ok(wih32) = w_ih.extract::<PyReadonlyArray2<'py, f32>>() {
            let whh32 = w_hh
                .extract::<PyReadonlyArray2<'py, f32>>()
                .map_err(|_| PyTypeError::new_err("w_hh must be float32 2D"))?;
            let (wih_s, wih_shape) = require_contiguous_2d(&wih32, "w_ih")?;
            let (whh_s, _) = require_contiguous_2d(&whh32, "w_hh")?;
            let bih_arr = match b_ih {
                Some(b) => Some(
                    b.extract::<PyReadonlyArray1<'py, f32>>()
                        .map_err(|_| PyTypeError::new_err("b_ih must be float32 1D"))?,
                ),
                None => None,
            };
            let bhh_arr = match b_hh {
                Some(b) => Some(
                    b.extract::<PyReadonlyArray1<'py, f32>>()
                        .map_err(|_| PyTypeError::new_err("b_hh must be float32 1D"))?,
                ),
                None => None,
            };
            let bih_s = match bih_arr.as_ref() {
                Some(b) => Some(require_contiguous_1d(b, "b_ih")?),
                None => None,
            };
            let bhh_s = match bhh_arr.as_ref() {
                Some(b) => Some(require_contiguous_1d(b, "b_hh")?),
                None => None,
            };
            let prep =
                PreparedRnnWeights::new(wih_shape[1], wih_shape[0], wih_s, whh_s, bih_s, bhh_s)
                    .map_err(to_py_err)?;
            return Ok(Self {
                inner: PreparedWeightsVariant::F32(prep),
            });
        }

        if let Ok(wih64) = w_ih.extract::<PyReadonlyArray2<'py, f64>>() {
            let whh64 = w_hh
                .extract::<PyReadonlyArray2<'py, f64>>()
                .map_err(|_| PyTypeError::new_err("w_hh must be float64 2D"))?;
            let (wih_s, wih_shape) = require_contiguous_2d(&wih64, "w_ih")?;
            let (whh_s, _) = require_contiguous_2d(&whh64, "w_hh")?;
            let bih_arr = match b_ih {
                Some(b) => Some(
                    b.extract::<PyReadonlyArray1<'py, f64>>()
                        .map_err(|_| PyTypeError::new_err("b_ih must be float64 1D"))?,
                ),
                None => None,
            };
            let bhh_arr = match b_hh {
                Some(b) => Some(
                    b.extract::<PyReadonlyArray1<'py, f64>>()
                        .map_err(|_| PyTypeError::new_err("b_hh must be float64 1D"))?,
                ),
                None => None,
            };
            let bih_s = match bih_arr.as_ref() {
                Some(b) => Some(require_contiguous_1d(b, "b_ih")?),
                None => None,
            };
            let bhh_s = match bhh_arr.as_ref() {
                Some(b) => Some(require_contiguous_1d(b, "b_hh")?),
                None => None,
            };
            let prep =
                PreparedRnnWeights::new(wih_shape[1], wih_shape[0], wih_s, whh_s, bih_s, bhh_s)
                    .map_err(to_py_err)?;
            return Ok(Self {
                inner: PreparedWeightsVariant::F64(prep),
            });
        }

        Err(PyTypeError::new_err(
            "w_ih must be a 2D float32 or float64 NumPy array",
        ))
    }

    /// True if the cache was built from exactly these weights (same dtype, shape and values).
    #[pyo3(signature = (w_ih, w_hh, b_ih=None, b_hh=None))]
    fn matches<'py>(
        &self,
        w_ih: &Bound<'py, PyAny>,
        w_hh: &Bound<'py, PyAny>,
        b_ih: Option<&Bound<'py, PyAny>>,
        b_hh: Option<&Bound<'py, PyAny>>,
    ) -> bool {
        match &self.inner {
            PreparedWeightsVariant::F32(prep) => prepared_matches(prep, w_ih, w_hh, b_ih, b_hh),
            PreparedWeightsVariant::F64(prep) => prepared_matches(prep, w_ih, w_hh, b_ih, b_hh),
        }
    }

    #[pyo3(signature = (x_packed, batch_sizes, h_0, backend="auto"))]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        x_packed: &Bound<'py, PyAny>,
        batch_sizes: PyReadonlyArray1<'py, i64>,
        h_0: &Bound<'py, PyAny>,
        backend: &str,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let gemm_backend = parse_backend(backend)?;
        let bs_s = require_contiguous_1d(&batch_sizes, "batch_sizes")?;
        let mut bs_usize = Vec::with_capacity(bs_s.len());
        for (idx, &v) in bs_s.iter().enumerate() {
            if v <= 0 {
                return Err(PyValueError::new_err(format!(
                    "batch_sizes[{idx}] must be > 0, got {v}"
                )));
            }
            bs_usize.push(v as usize);
        }

        match &self.inner {
            PreparedWeightsVariant::F32(prep) => {
                let x32 = x_packed
                    .extract::<PyReadonlyArray2<'py, f32>>()
                    .map_err(|_| PyTypeError::new_err("x_packed must be float32 2D"))?;
                let h0_32 = h_0
                    .extract::<PyReadonlyArray2<'py, f32>>()
                    .map_err(|_| PyTypeError::new_err("h_0 must be float32 2D"))?;
                let (x_s, x_shape) = require_contiguous_2d(&x32, "x_packed")?;
                let (h0_s, h0_shape) = require_contiguous_2d(&h0_32, "h_0")?;
                let out = run_detached(
                    py,
                    rnn_may_parallelize::<f32>(
                        x_shape[0],
                        prep.input_size,
                        prep.hidden_size,
                        gemm_backend,
                    ),
                    || packed_tanh_rnn_forward_prepared(x_s, &bs_usize, h0_s, prep, gemm_backend),
                )?;
                let y = vec_to_pyarray2(py, out.y_packed, x_shape[0], prep.hidden_size)?;
                let hn = vec_to_pyarray2(py, out.h_n, h0_shape[0], prep.hidden_size)?;
                Ok((y.into_any().unbind(), hn.into_any().unbind()))
            }
            PreparedWeightsVariant::F64(prep) => {
                let x64 = x_packed
                    .extract::<PyReadonlyArray2<'py, f64>>()
                    .map_err(|_| PyTypeError::new_err("x_packed must be float64 2D"))?;
                let h0_64 = h_0
                    .extract::<PyReadonlyArray2<'py, f64>>()
                    .map_err(|_| PyTypeError::new_err("h_0 must be float64 2D"))?;
                let (x_s, x_shape) = require_contiguous_2d(&x64, "x_packed")?;
                let (h0_s, h0_shape) = require_contiguous_2d(&h0_64, "h_0")?;
                let out = run_detached(
                    py,
                    rnn_may_parallelize::<f64>(
                        x_shape[0],
                        prep.input_size,
                        prep.hidden_size,
                        gemm_backend,
                    ),
                    || packed_tanh_rnn_forward_prepared(x_s, &bs_usize, h0_s, prep, gemm_backend),
                )?;
                let y = vec_to_pyarray2(py, out.y_packed, x_shape[0], prep.hidden_size)?;
                let hn = vec_to_pyarray2(py, out.h_n, h0_shape[0], prep.hidden_size)?;
                Ok((y.into_any().unbind(), hn.into_any().unbind()))
            }
        }
    }
}

#[pyfunction]
fn activation_fwd<'py>(py: Python<'py>, kind: &str, x: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
    let act_kind = parse_activation(kind)?;
    if let Ok(x32) = x.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        let (x_s, shape) = require_contiguous_dyn(&x32, "x")?;
        let out = run_detached(py, x_s.len() >= ACTIVATION_PAR_THRESHOLD, || {
            Ok(activation_forward(act_kind, x_s))
        })?;
        return Ok(vec_to_pyarray_dyn(py, out, &shape)?.into_any().unbind());
    }
    if let Ok(x64) = x.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        let (x_s, shape) = require_contiguous_dyn(&x64, "x")?;
        let out = run_detached(py, x_s.len() >= ACTIVATION_PAR_THRESHOLD, || {
            Ok(activation_forward(act_kind, x_s))
        })?;
        return Ok(vec_to_pyarray_dyn(py, out, &shape)?.into_any().unbind());
    }
    Err(PyTypeError::new_err(
        "x must be a float32 or float64 NumPy array",
    ))
}

#[pyfunction]
fn activation_bwd<'py>(
    py: Python<'py>,
    kind: &str,
    x: &Bound<'py, PyAny>,
    grad_out: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let act_kind = parse_activation(kind)?;
    if let Ok(x32) = x.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        let go32 = grad_out
            .extract::<PyReadonlyArrayDyn<'py, f32>>()
            .map_err(|_| PyTypeError::new_err("grad_out must match float32 dtype"))?;
        let (x_s, shape) = require_contiguous_dyn(&x32, "x")?;
        let (go_s, go_shape) = require_contiguous_dyn(&go32, "grad_out")?;
        if shape != go_shape {
            return Err(PyValueError::new_err(format!(
                "shape mismatch: x {:?} != grad_out {:?}",
                shape, go_shape
            )));
        }
        let out = run_detached(py, x_s.len() >= ACTIVATION_PAR_THRESHOLD, || {
            activation_backward(act_kind, x_s, go_s)
        })?;
        return Ok(vec_to_pyarray_dyn(py, out, &shape)?.into_any().unbind());
    }
    if let Ok(x64) = x.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        let go64 = grad_out
            .extract::<PyReadonlyArrayDyn<'py, f64>>()
            .map_err(|_| PyTypeError::new_err("grad_out must match float64 dtype"))?;
        let (x_s, shape) = require_contiguous_dyn(&x64, "x")?;
        let (go_s, go_shape) = require_contiguous_dyn(&go64, "grad_out")?;
        if shape != go_shape {
            return Err(PyValueError::new_err(format!(
                "shape mismatch: x {:?} != grad_out {:?}",
                shape, go_shape
            )));
        }
        let out = run_detached(py, x_s.len() >= ACTIVATION_PAR_THRESHOLD, || {
            activation_backward(act_kind, x_s, go_s)
        })?;
        return Ok(vec_to_pyarray_dyn(py, out, &shape)?.into_any().unbind());
    }
    Err(PyTypeError::new_err(
        "x must be a float32 or float64 NumPy array",
    ))
}

// ---------------------------------------------------------------------------------------------
// Address-based entry points
//
// Building NumPy views costs about a microsecond per tensor, more than the kernel itself for small
// inputs. These private functions take `Tensor.data_ptr()` addresses instead. `alrust/_raw.py` is
// their only caller: it checks dtype, device, shape, contiguity and the negative bit, and keeps
// every tensor alive for the duration of the call.
// ---------------------------------------------------------------------------------------------

/// # Safety
/// `addr` must be the address of `len` initialized, aligned values that nothing writes to for `'a`.
unsafe fn input_at<'a, T>(addr: usize, len: usize) -> PyResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    check_addr::<T>(addr)?;
    // SAFETY: non-null and aligned (checked); validity and aliasing are promised by the caller.
    Ok(unsafe { std::slice::from_raw_parts(addr as *const T, len) })
}

/// # Safety
/// `addr` must be the address of `len` aligned, writable values that nothing else uses for `'a`.
unsafe fn output_at<'a, T>(addr: usize, len: usize) -> PyResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    check_addr::<T>(addr)?;
    // SAFETY: non-null and aligned (checked); validity and uniqueness are promised by the caller.
    Ok(unsafe { std::slice::from_raw_parts_mut(addr as *mut T, len) })
}

fn check_addr<T>(addr: usize) -> PyResult<()> {
    if addr == 0 || addr % std::mem::align_of::<T>() != 0 {
        return Err(PyValueError::new_err(
            "tensor has no usable CPU data pointer",
        ));
    }
    Ok(())
}

fn activation_fwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    kind: ActivationKind,
    (x, out, len): (usize, usize, usize),
) -> PyResult<()> {
    // SAFETY: `_raw.py` passes addresses of live CPU tensors with `len` values; `out` is new.
    let (x, out) = unsafe { (input_at::<T>(x, len)?, output_at::<T>(out, len)?) };
    run_detached(py, len >= ACTIVATION_PAR_THRESHOLD, || {
        activation_forward_into(kind, x, out)
    })
}

#[pyfunction]
fn activation_fwd_at(
    py: Python<'_>,
    kind: &str,
    double: bool,
    x: usize,
    out: usize,
    len: usize,
) -> PyResult<()> {
    let kind = parse_activation(kind)?;
    if double {
        activation_fwd_at_typed::<f64>(py, kind, (x, out, len))
    } else {
        activation_fwd_at_typed::<f32>(py, kind, (x, out, len))
    }
}

fn activation_bwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    kind: ActivationKind,
    (x, grad_out, grad_in, len): (usize, usize, usize, usize),
) -> PyResult<()> {
    // SAFETY: as in `activation_fwd_at_typed`; `grad_in` is new.
    let (x, go, gi) = unsafe {
        (
            input_at::<T>(x, len)?,
            input_at::<T>(grad_out, len)?,
            output_at::<T>(grad_in, len)?,
        )
    };
    run_detached(py, len >= ACTIVATION_PAR_THRESHOLD, || {
        activation_backward_into(kind, x, go, gi)
    })
}

#[pyfunction]
fn activation_bwd_at(
    py: Python<'_>,
    kind: &str,
    double: bool,
    x: usize,
    grad_out: usize,
    grad_in: usize,
    len: usize,
) -> PyResult<()> {
    let kind = parse_activation(kind)?;
    if double {
        activation_bwd_at_typed::<f64>(py, kind, (x, grad_out, grad_in, len))
    } else {
        activation_bwd_at_typed::<f32>(py, kind, (x, grad_out, grad_in, len))
    }
}

/// Sizes of one RNN call. `steps` is `(T, B)` for a dense batch; for packed input it is the
/// address and length of the int64 `batch_sizes`.
#[derive(Clone, Copy)]
struct RnnShape {
    steps: (usize, usize),
    packed: bool,
    tokens: usize,
    batch: usize,
    input_size: usize,
    hidden_size: usize,
}

impl RnnShape {
    fn batch_sizes(&self) -> PyResult<Vec<usize>> {
        let (first, second) = self.steps;
        if !self.packed {
            return Ok(vec![second; first]);
        }
        // SAFETY: `_raw.py` passes the address of a live contiguous int64 CPU tensor.
        let sizes = unsafe { input_at::<i64>(first, second)? };
        sizes
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| PyValueError::new_err("batch_sizes must be > 0"))
            })
            .collect()
    }
}

fn rnn_fwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    shape: RnnShape,
    [x, h_0, w_ih, w_hh, b_ih, b_hh]: [usize; 6],
    [y, h_n]: [usize; 2],
    backend: GemmBackend,
) -> PyResult<()> {
    let (i, h) = (shape.input_size, shape.hidden_size);
    let batch_sizes = shape.batch_sizes()?;
    let state = shape.batch * h;
    let zeros;
    // SAFETY: `_raw.py` passes addresses of live contiguous CPU tensors with exactly these sizes;
    // `y` and `h_n` were just allocated. Address 0 marks an absent optional tensor.
    unsafe {
        let h_0 = if h_0 == 0 {
            zeros = vec![T::zero_val(); state];
            zeros.as_slice()
        } else {
            input_at::<T>(h_0, state)?
        };
        let bias = |addr: usize| (addr != 0).then(|| input_at::<T>(addr, h)).transpose();
        let (b_ih, b_hh) = (bias(b_ih)?, bias(b_hh)?);
        let x = input_at::<T>(x, shape.tokens * i)?;
        let w_ih = input_at::<T>(w_ih, h * i)?;
        let w_hh = input_at::<T>(w_hh, h * h)?;
        let y = output_at::<T>(y, shape.tokens * h)?;
        let h_n = output_at::<T>(h_n, state)?;
        run_detached(
            py,
            rnn_may_parallelize::<T>(shape.tokens, i, h, backend),
            || {
                packed_tanh_rnn_forward_into(
                    x,
                    &batch_sizes,
                    h_0,
                    w_ih,
                    w_hh,
                    b_ih,
                    b_hh,
                    i,
                    h,
                    backend,
                    y,
                    h_n,
                )
            },
        )
    }
}

/// `shape` is `(tokens, batch, input_size, hidden_size)`; `inputs` are the addresses of
/// `(x, h_0, w_ih, w_hh, b_ih, b_hh)` and `outputs` those of `(y, h_n)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rnn_tanh_fwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    shape: (usize, usize, usize, usize),
    inputs: [usize; 6],
    outputs: [usize; 2],
    backend: &str,
) -> PyResult<()> {
    let backend = parse_backend(backend)?;
    let (tokens, batch, input_size, hidden_size) = shape;
    let shape = RnnShape {
        steps,
        packed,
        tokens,
        batch,
        input_size,
        hidden_size,
    };
    if double {
        rnn_fwd_at_typed::<f64>(py, shape, inputs, outputs, backend)
    } else {
        rnn_fwd_at_typed::<f32>(py, shape, inputs, outputs, backend)
    }
}

fn rnn_bwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    shape: RnnShape,
    [grad_y, grad_h_n, x, y, h_0, w_ih, w_hh]: [usize; 7],
    [dx, dh_0, dw_ih, dw_hh, db]: [usize; 5],
    backend: GemmBackend,
) -> PyResult<()> {
    let (i, h) = (shape.input_size, shape.hidden_size);
    let batch_sizes = shape.batch_sizes()?;
    let (state, total) = (shape.batch * h, shape.tokens * h);
    // SAFETY: as in `rnn_fwd_at_typed`; the gradient buffers were just allocated and are distinct.
    unsafe {
        let grad = |addr: usize, len| (addr != 0).then(|| output_at::<T>(addr, len)).transpose();
        let grads = RnnGradsMut {
            dx_packed: grad(dx, shape.tokens * i)?,
            dh_0: grad(dh_0, state)?,
            dw_ih: grad(dw_ih, h * i)?,
            dw_hh: grad(dw_hh, h * h)?,
            db: grad(db, h)?,
        };
        let grad_y = input_at::<T>(grad_y, total)?;
        let grad_h_n = input_at::<T>(grad_h_n, state)?;
        let x = input_at::<T>(x, shape.tokens * i)?;
        let y = input_at::<T>(y, total)?;
        let h_0 = input_at::<T>(h_0, state)?;
        let w_ih = input_at::<T>(w_ih, h * i)?;
        let w_hh = input_at::<T>(w_hh, h * h)?;
        run_detached(
            py,
            rnn_may_parallelize::<T>(shape.tokens, i, h, backend),
            || {
                packed_tanh_rnn_backward_into(
                    grad_y,
                    grad_h_n,
                    x,
                    y,
                    &batch_sizes,
                    h_0,
                    w_ih,
                    w_hh,
                    i,
                    h,
                    backend,
                    grads,
                )
            },
        )
    }
}

/// `inputs` are the addresses of `(grad_y, grad_h_n, x, y, h_0, w_ih, w_hh)` and `outputs` those
/// of `(dx, dh_0, dw_ih, dw_hh, db)`, where 0 means "not needed".
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rnn_tanh_bwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    shape: (usize, usize, usize, usize),
    inputs: [usize; 7],
    outputs: [usize; 5],
    backend: &str,
) -> PyResult<()> {
    let backend = parse_backend(backend)?;
    let (tokens, batch, input_size, hidden_size) = shape;
    let shape = RnnShape {
        steps,
        packed,
        tokens,
        batch,
        input_size,
        hidden_size,
    };
    if double {
        rnn_bwd_at_typed::<f64>(py, shape, inputs, outputs, backend)
    } else {
        rnn_bwd_at_typed::<f32>(py, shape, inputs, outputs, backend)
    }
}

/// The shared inputs of both LSTM kernels.
///
/// # Safety
/// Addresses must come from live contiguous CPU tensors with the sizes given by `shape`; the
/// biases may be 0 for "absent". The result must not outlive those tensors.
unsafe fn lstm_input_at<'a, T>(
    shape: RnnShape,
    batch_sizes: &'a [usize],
    [x, h_0, c_0, w_ih, w_hh, b_ih, b_hh]: [usize; 7],
) -> PyResult<LstmInput<'a, T>> {
    let (i, h, state) = (
        shape.input_size,
        shape.hidden_size,
        shape.batch * shape.hidden_size,
    );
    // SAFETY: guaranteed by the caller.
    unsafe {
        let bias = |addr: usize| (addr != 0).then(|| input_at::<T>(addr, 4 * h)).transpose();
        Ok(LstmInput {
            x: input_at(x, shape.tokens * i)?,
            batch_sizes,
            h_0: input_at(h_0, state)?,
            c_0: input_at(c_0, state)?,
            w_ih: input_at(w_ih, 4 * h * i)?,
            w_hh: input_at(w_hh, 4 * h * h)?,
            b_ih: bias(b_ih)?,
            b_hh: bias(b_hh)?,
            input_size: i,
            hidden_size: h,
        })
    }
}

fn lstm_fwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    shape: RnnShape,
    inputs: [usize; 7],
    [y, h_n, c_n, gates, cells]: [usize; 5],
) -> PyResult<()> {
    let (tokens, h) = (shape.tokens, shape.hidden_size);
    let batch_sizes = shape.batch_sizes()?;
    let state = shape.batch * h;
    // SAFETY: `_raw.py` passes addresses of live contiguous CPU tensors with exactly these sizes;
    // the outputs were just allocated and are distinct.
    unsafe {
        let input = lstm_input_at::<T>(shape, &batch_sizes, inputs)?;
        let tape = if gates == 0 {
            None
        } else {
            let gates = output_at::<T>(gates, tokens * 4 * h)?;
            Some((gates, output_at::<T>(cells, tokens * h)?))
        };
        let y = output_at::<T>(y, tokens * h)?;
        let (h_n, c_n) = (output_at::<T>(h_n, state)?, output_at::<T>(c_n, state)?);
        let parallel = lstm_may_parallelize::<T>(tokens, shape.input_size, h);
        run_detached(py, parallel, || {
            packed_lstm_forward_into(&input, y, h_n, c_n, tape)
        })
    }
}

fn lstm_bwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    shape: RnnShape,
    inputs: [usize; 7],
    [grad_y, grad_h_n, grad_c_n, y, gates, cells]: [usize; 6],
    [dx, dh_0, dc_0, dw_ih, dw_hh, db]: [usize; 6],
) -> PyResult<()> {
    let (tokens, i, h) = (shape.tokens, shape.input_size, shape.hidden_size);
    let batch_sizes = shape.batch_sizes()?;
    let state = shape.batch * h;
    // SAFETY: as in `lstm_fwd_at_typed`.
    unsafe {
        let input = lstm_input_at::<T>(shape, &batch_sizes, inputs)?;
        let grad = |addr: usize, len| (addr != 0).then(|| output_at::<T>(addr, len)).transpose();
        let grads = LstmGradsMut {
            dx: grad(dx, tokens * i)?,
            dh_0: grad(dh_0, state)?,
            dc_0: grad(dc_0, state)?,
            dw_ih: grad(dw_ih, 4 * h * i)?,
            dw_hh: grad(dw_hh, 4 * h * h)?,
            db: grad(db, 4 * h)?,
        };
        let tape = LstmTape {
            y: input_at::<T>(y, tokens * h)?,
            gates: input_at::<T>(gates, tokens * 4 * h)?,
            cells: input_at::<T>(cells, tokens * h)?,
        };
        let grad_y = input_at::<T>(grad_y, tokens * h)?;
        let grad_h_n = input_at::<T>(grad_h_n, state)?;
        let grad_c_n = input_at::<T>(grad_c_n, state)?;
        run_detached(py, lstm_may_parallelize::<T>(tokens, i, h), || {
            packed_lstm_backward_into(&input, &tape, grad_y, grad_h_n, grad_c_n, grads)
        })
    }
}

fn lstm_shape(
    steps: (usize, usize),
    packed: bool,
    (tokens, batch, input_size, hidden_size): (usize, usize, usize, usize),
) -> RnnShape {
    RnnShape {
        steps,
        packed,
        tokens,
        batch,
        input_size,
        hidden_size,
    }
}

/// The shared inputs of both GRU kernels.
///
/// # Safety
/// As [`lstm_input_at`].
unsafe fn gru_input_at<'a, T>(
    shape: RnnShape,
    batch_sizes: &'a [usize],
    [x, h_0, w_ih, w_hh, b_ih, b_hh]: [usize; 6],
) -> PyResult<GruInput<'a, T>> {
    let (i, h) = (shape.input_size, shape.hidden_size);
    // SAFETY: guaranteed by the caller.
    unsafe {
        let bias = |addr: usize| (addr != 0).then(|| input_at::<T>(addr, 3 * h)).transpose();
        Ok(GruInput {
            x: input_at(x, shape.tokens * i)?,
            batch_sizes,
            h_0: input_at(h_0, shape.batch * h)?,
            w_ih: input_at(w_ih, 3 * h * i)?,
            w_hh: input_at(w_hh, 3 * h * h)?,
            b_ih: bias(b_ih)?,
            b_hh: bias(b_hh)?,
            input_size: i,
            hidden_size: h,
        })
    }
}

fn gru_fwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    shape: RnnShape,
    inputs: [usize; 6],
    [y, h_n, gates]: [usize; 3],
) -> PyResult<()> {
    let (tokens, h) = (shape.tokens, shape.hidden_size);
    let batch_sizes = shape.batch_sizes()?;
    // SAFETY: as in `lstm_fwd_at_typed`.
    unsafe {
        let input = gru_input_at::<T>(shape, &batch_sizes, inputs)?;
        let gates = (gates != 0)
            .then(|| output_at::<T>(gates, tokens * 4 * h))
            .transpose()?;
        let y = output_at::<T>(y, tokens * h)?;
        let h_n = output_at::<T>(h_n, shape.batch * h)?;
        // A GRU does less work than an LSTM of the same shape, so this never misses a case.
        let parallel = lstm_may_parallelize::<T>(tokens, shape.input_size, h);
        run_detached(py, parallel, || {
            packed_gru_forward_into(&input, y, h_n, gates)
        })
    }
}

fn gru_bwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    shape: RnnShape,
    inputs: [usize; 6],
    [grad_y, grad_h_n, y, gates]: [usize; 4],
    [dx, dh_0, dw_ih, dw_hh, db_ih, db_hh]: [usize; 6],
) -> PyResult<()> {
    let (tokens, i, h) = (shape.tokens, shape.input_size, shape.hidden_size);
    let batch_sizes = shape.batch_sizes()?;
    let state = shape.batch * h;
    // SAFETY: as in `lstm_fwd_at_typed`.
    unsafe {
        let input = gru_input_at::<T>(shape, &batch_sizes, inputs)?;
        let grad = |addr: usize, len| (addr != 0).then(|| output_at::<T>(addr, len)).transpose();
        let grads = GruGradsMut {
            dx: grad(dx, tokens * i)?,
            dh_0: grad(dh_0, state)?,
            dw_ih: grad(dw_ih, 3 * h * i)?,
            dw_hh: grad(dw_hh, 3 * h * h)?,
            db_ih: grad(db_ih, 3 * h)?,
            db_hh: grad(db_hh, 3 * h)?,
        };
        let tape = GruTape {
            y: input_at::<T>(y, tokens * h)?,
            gates: input_at::<T>(gates, tokens * 4 * h)?,
        };
        let grad_y = input_at::<T>(grad_y, tokens * h)?;
        let grad_h_n = input_at::<T>(grad_h_n, state)?;
        run_detached(py, lstm_may_parallelize::<T>(tokens, i, h), || {
            packed_gru_backward_into(&input, &tape, grad_y, grad_h_n, grads)
        })
    }
}

/// `inputs` are the addresses of `(x, h_0, w_ih, w_hh, b_ih, b_hh)` and `outputs` those of
/// `(y, h_n, gates)`; `gates` is 0 if no backward pass will follow.
#[pyfunction]
fn gru_fwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    shape: (usize, usize, usize, usize),
    inputs: [usize; 6],
    outputs: [usize; 3],
) -> PyResult<()> {
    let shape = lstm_shape(steps, packed, shape);
    if double {
        gru_fwd_at_typed::<f64>(py, shape, inputs, outputs)
    } else {
        gru_fwd_at_typed::<f32>(py, shape, inputs, outputs)
    }
}

/// `inputs` as in `gru_fwd_at`; `tape` are the addresses of `(grad_y, grad_h_n, y, gates)` and
/// `outputs` those of `(dx, dh_0, dw_ih, dw_hh, db_ih, db_hh)`, where 0 means "not needed".
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gru_bwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    shape: (usize, usize, usize, usize),
    inputs: [usize; 6],
    tape: [usize; 4],
    outputs: [usize; 6],
) -> PyResult<()> {
    let shape = lstm_shape(steps, packed, shape);
    if double {
        gru_bwd_at_typed::<f64>(py, shape, inputs, tape, outputs)
    } else {
        gru_bwd_at_typed::<f32>(py, shape, inputs, tape, outputs)
    }
}

/// `inputs` are the addresses of `(x, h_0, c_0, w_ih, w_hh, b_ih, b_hh)` and `outputs` those of
/// `(y, h_n, c_n, gates, cells)`; the last two are 0 if no backward pass will follow.
#[pyfunction]
fn lstm_fwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    shape: (usize, usize, usize, usize),
    inputs: [usize; 7],
    outputs: [usize; 5],
) -> PyResult<()> {
    let shape = lstm_shape(steps, packed, shape);
    if double {
        lstm_fwd_at_typed::<f64>(py, shape, inputs, outputs)
    } else {
        lstm_fwd_at_typed::<f32>(py, shape, inputs, outputs)
    }
}

/// `inputs` as in `lstm_fwd_at`; `tape` are the addresses of
/// `(grad_y, grad_h_n, grad_c_n, y, gates, cells)` and `outputs` those of
/// `(dx, dh_0, dc_0, dw_ih, dw_hh, db)`, where 0 means "not needed".
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lstm_bwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    shape: (usize, usize, usize, usize),
    inputs: [usize; 7],
    tape: [usize; 6],
    outputs: [usize; 6],
) -> PyResult<()> {
    let shape = lstm_shape(steps, packed, shape);
    if double {
        lstm_bwd_at_typed::<f64>(py, shape, inputs, tape, outputs)
    } else {
        lstm_bwd_at_typed::<f32>(py, shape, inputs, tape, outputs)
    }
}

fn copy_rows_at_typed<T: KernelFloat>(
    py: Python<'_>,
    batch_sizes: Option<Vec<usize>>,
    (tokens, width): (usize, usize),
    (src, from): (usize, Columns),
    (dst, to): (usize, Columns),
) -> PyResult<()> {
    // SAFETY: `_raw.py` passes addresses of live contiguous CPU tensors with `tokens` rows of
    // `cols` values. `dst` was just allocated; its other columns are not read.
    let (src, dst) = unsafe {
        (
            input_at::<T>(src, tokens * from.cols)?,
            output_at::<T>(dst, tokens * to.cols)?,
        )
    };
    run_detached(py, copy_may_parallelize(tokens * width), || {
        let rows = batch_sizes.as_deref().map(reversed_rows).transpose()?;
        copy_rows(src, from, dst, to, width, rows.as_deref())
    })
}

/// Copy `width` columns of every token. `src` and `dst` are `(address, columns, first column)`.
/// With `reverse`, every sequence is written back to front.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn copy_rows_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    reverse: bool,
    shape: (usize, usize),
    src: (usize, usize, usize),
    dst: (usize, usize, usize),
) -> PyResult<()> {
    let batch_sizes = if reverse {
        Some(lstm_shape(steps, packed, (shape.0, 0, 0, 0)).batch_sizes()?)
    } else {
        None
    };
    let columns = |(addr, cols, first): (usize, usize, usize)| (addr, Columns { cols, first });
    if double {
        copy_rows_at_typed::<f64>(py, batch_sizes, shape, columns(src), columns(dst))
    } else {
        copy_rows_at_typed::<f32>(py, batch_sizes, shape, columns(src), columns(dst))
    }
}

// ---------------------------------------------------------------------------------------------
// Element-wise recurrences (alrust/scan.py). Sizes of all tensors follow from `steps` and `width`:
// `(tokens, width)` for sequences, `(batch, width)` for states, `(width,)` for parameters.
// ---------------------------------------------------------------------------------------------

fn scan_lanes(steps: (usize, usize), packed: bool, width: usize) -> PyResult<Lanes> {
    let batch_sizes = lstm_shape(steps, packed, (0, 0, 0, 0)).batch_sizes()?;
    Lanes::new(&batch_sizes, width).map_err(to_py_err)
}

/// Value counts of a sequence tensor and of a state tensor.
fn scan_sizes(lanes: &Lanes, width: usize) -> (usize, usize) {
    (lanes.tokens() * width, lanes.batch() * width)
}

fn linear_scan_fwd_typed<T: KernelFloat>(
    py: Python<'_>,
    complex: bool,
    lanes: Lanes,
    width: usize,
    (a, b, h_0): (usize, usize, usize),
    (h, h_n): (usize, usize),
) -> PyResult<()> {
    let (n, s) = scan_sizes(&lanes, width);
    // SAFETY: `_raw.py` passes addresses of live contiguous CPU tensors of these sizes; the outputs
    // were just allocated and are not aliased.
    let (a, b, h_0, h, h_n) = unsafe {
        (
            input_at::<T>(a, n)?,
            input_at::<T>(b, n)?,
            input_at::<T>(h_0, s)?,
            output_at::<T>(h, n)?,
            output_at::<T>(h_n, s)?,
        )
    };
    run_detached(py, scan_may_parallelize(lanes.tokens(), width), || {
        if complex {
            complex_scan_forward(&lanes, a, b, h_0, h, h_n)
        } else {
            linear_scan_forward(&lanes, a, b, h_0, h, h_n)
        }
    })
}

/// `h_t = a_t * h_{t-1} + b_t`; with `complex`, values are (real, imaginary) pairs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn linear_scan_fwd_at(
    py: Python<'_>,
    double: bool,
    complex: bool,
    steps: (usize, usize),
    packed: bool,
    width: usize,
    inputs: (usize, usize, usize),
    outputs: (usize, usize),
) -> PyResult<()> {
    let lanes = scan_lanes(steps, packed, width)?;
    if double {
        linear_scan_fwd_typed::<f64>(py, complex, lanes, width, inputs, outputs)
    } else {
        linear_scan_fwd_typed::<f32>(py, complex, lanes, width, inputs, outputs)
    }
}

fn linear_scan_bwd_typed<T: KernelFloat>(
    py: Python<'_>,
    complex: bool,
    lanes: Lanes,
    width: usize,
    (a, h_0, h, grad_h, grad_h_n): (usize, usize, usize, usize, usize),
    (grad_a, grad_b, grad_h_0): (usize, usize, usize),
) -> PyResult<()> {
    let (n, s) = scan_sizes(&lanes, width);
    // SAFETY: as in `linear_scan_fwd_typed`.
    let (a, h_0, h, grad_h, grad_h_n, grad_a, grad_b, grad_h_0) = unsafe {
        (
            input_at::<T>(a, n)?,
            input_at::<T>(h_0, s)?,
            input_at::<T>(h, n)?,
            input_at::<T>(grad_h, n)?,
            input_at::<T>(grad_h_n, s)?,
            output_at::<T>(grad_a, n)?,
            output_at::<T>(grad_b, n)?,
            output_at::<T>(grad_h_0, s)?,
        )
    };
    run_detached(py, scan_may_parallelize(lanes.tokens(), width), || {
        let f = if complex {
            complex_scan_backward
        } else {
            linear_scan_backward
        };
        f(
            &lanes, a, h_0, h, grad_h, grad_h_n, grad_a, grad_b, grad_h_0,
        )
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn linear_scan_bwd_at(
    py: Python<'_>,
    double: bool,
    complex: bool,
    steps: (usize, usize),
    packed: bool,
    width: usize,
    inputs: (usize, usize, usize, usize, usize),
    outputs: (usize, usize, usize),
) -> PyResult<()> {
    let lanes = scan_lanes(steps, packed, width)?;
    if double {
        linear_scan_bwd_typed::<f64>(py, complex, lanes, width, inputs, outputs)
    } else {
        linear_scan_bwd_typed::<f32>(py, complex, lanes, width, inputs, outputs)
    }
}

fn complex_columns_fwd_typed<T: KernelFloat>(
    py: Python<'_>,
    lanes: Lanes,
    width: usize,
    (a, b, h_0): (usize, usize, usize),
    (h, h_n): (usize, usize),
) -> PyResult<()> {
    let (n, s) = scan_sizes(&lanes, width);
    // SAFETY: as in `linear_scan_fwd_typed`; `a` has `width` values.
    let (a, b, h_0, h, h_n) = unsafe {
        (
            input_at::<T>(a, width)?,
            input_at::<T>(b, n)?,
            input_at::<T>(h_0, s)?,
            output_at::<T>(h, n)?,
            output_at::<T>(h_n, s)?,
        )
    };
    run_detached(py, scan_may_parallelize(lanes.tokens(), width), || {
        complex_scan_columns_forward(&lanes, a, b, h_0, h, h_n)
    })
}

/// Complex scan with one `a` per column: `(a, b, h_0)` -> `(h, h_n)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn complex_columns_fwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    width: usize,
    inputs: (usize, usize, usize),
    outputs: (usize, usize),
) -> PyResult<()> {
    let lanes = scan_lanes(steps, packed, width)?;
    if double {
        complex_columns_fwd_typed::<f64>(py, lanes, width, inputs, outputs)
    } else {
        complex_columns_fwd_typed::<f32>(py, lanes, width, inputs, outputs)
    }
}

fn complex_columns_bwd_typed<T: KernelFloat>(
    py: Python<'_>,
    lanes: Lanes,
    width: usize,
    (a, h_0, h, grad_h, grad_h_n): (usize, usize, usize, usize, usize),
    (grad_a, grad_b, grad_h_0): (usize, usize, usize),
) -> PyResult<()> {
    let (n, s) = scan_sizes(&lanes, width);
    // SAFETY: as in `complex_columns_fwd_typed`; `grad_a` has one value per lane of a state.
    let (a, h_0, h, grad_h, grad_h_n, grad_a, grad_b, grad_h_0) = unsafe {
        (
            input_at::<T>(a, width)?,
            input_at::<T>(h_0, s)?,
            input_at::<T>(h, n)?,
            input_at::<T>(grad_h, n)?,
            input_at::<T>(grad_h_n, s)?,
            output_at::<T>(grad_a, s)?,
            output_at::<T>(grad_b, n)?,
            output_at::<T>(grad_h_0, s)?,
        )
    };
    run_detached(py, scan_may_parallelize(lanes.tokens(), width), || {
        complex_scan_columns_backward(
            &lanes, a, h_0, h, grad_h, grad_h_n, grad_a, grad_b, grad_h_0,
        )
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn complex_columns_bwd_at(
    py: Python<'_>,
    double: bool,
    steps: (usize, usize),
    packed: bool,
    width: usize,
    inputs: (usize, usize, usize, usize, usize),
    outputs: (usize, usize, usize),
) -> PyResult<()> {
    let lanes = scan_lanes(steps, packed, width)?;
    if double {
        complex_columns_bwd_typed::<f64>(py, lanes, width, inputs, outputs)
    } else {
        complex_columns_bwd_typed::<f32>(py, lanes, width, inputs, outputs)
    }
}

/// Addresses of a fused cell's inputs: `u`, `x`, two per-column parameters and `s_0`. Absent ones
/// are 0.
type CellAddrs = (usize, usize, usize, usize, usize);

/// Value counts of the inputs and outputs of cell `C`: `(u, x, parameter, sequence, state)`.
fn cell_sizes<T: KernelFloat, C: Cell<T>>(
    lanes: &Lanes,
    width: usize,
) -> (usize, usize, [usize; 2], usize, usize) {
    let (n, s) = scan_sizes(lanes, width);
    let params = [
        if C::PARAMS >= 1 { width } else { 0 },
        if C::PARAMS >= 2 { width } else { 0 },
    ];
    (C::K * n, if C::X { n } else { 0 }, params, n, s)
}

fn cell_fwd_typed<T: KernelFloat, C: Cell<T>>(
    py: Python<'_>,
    cell: C,
    lanes: Lanes,
    width: usize,
    (u, x, _, _, s_0): CellAddrs,
    (s, y, s_n): (usize, usize, usize),
) -> PyResult<()> {
    let (nu, nx, _, n, st) = cell_sizes::<T, C>(&lanes, width);
    // SAFETY: `_raw.py` passes addresses of live contiguous CPU tensors of these sizes (0 for
    // absent ones, which get length 0); the outputs were just allocated and are not aliased.
    let (u, x, s_0, s, y, s_n) = unsafe {
        (
            input_at::<T>(u, nu)?,
            input_at::<T>(x, nx)?,
            input_at::<T>(s_0, st)?,
            output_at::<T>(s, n)?,
            output_at::<T>(y, if C::OUTPUT { n } else { 0 })?,
            output_at::<T>(s_n, st)?,
        )
    };
    run_detached(py, scan_may_parallelize(lanes.tokens(), width), || {
        cell_forward(&cell, &lanes, CellInput { u, x, s_0 }, s, y, s_n)
    })
}

type CellBwdAddrs = (usize, usize, usize, usize, usize, usize, usize, usize);

fn cell_bwd_typed<T: KernelFloat, C: Cell<T>>(
    py: Python<'_>,
    cell: C,
    lanes: Lanes,
    width: usize,
    (u, x, _, _, s_0, s, g_y, g_s_n): CellBwdAddrs,
    (gu, gx, g1, g2, g0): CellAddrs,
) -> PyResult<()> {
    let (nu, nx, [p1, p2], n, st) = cell_sizes::<T, C>(&lanes, width);
    let lane = |p: usize| if p == 0 { 0 } else { st };
    // SAFETY: as in `cell_fwd_typed`; parameter gradients have one value per lane of a state.
    let (u, x, s_0, s, g_y, g_s_n) = unsafe {
        (
            input_at::<T>(u, nu)?,
            input_at::<T>(x, nx)?,
            input_at::<T>(s_0, st)?,
            input_at::<T>(s, n)?,
            input_at::<T>(g_y, n)?,
            input_at::<T>(g_s_n, st)?,
        )
    };
    // SAFETY: as above, outputs.
    let grads = unsafe {
        CellGrads {
            u: output_at::<T>(gu, nu)?,
            x: output_at::<T>(gx, nx)?,
            p1: output_at::<T>(g1, lane(p1))?,
            p2: output_at::<T>(g2, lane(p2))?,
            s_0: output_at::<T>(g0, st)?,
        }
    };
    run_detached(py, scan_may_parallelize(lanes.tokens(), width), || {
        cell_backward(&cell, &lanes, CellInput { u, x, s_0 }, s, g_y, g_s_n, grads)
    })
}

/// The per-column parameters `(p1, p2)` of a cell, `width` values each where the cell has them.
///
/// # Safety
/// As [`input_at`].
unsafe fn cell_params<'a, T>(
    (p1, p2): (usize, usize),
    counts: [usize; 2],
) -> PyResult<(&'a [T], &'a [T])> {
    // SAFETY: promised by the caller.
    unsafe { Ok((input_at::<T>(p1, counts[0])?, input_at::<T>(p2, counts[1])?)) }
}

/// Calls `$run::<T, Cell>(py, cell, ...)` for the cell named `$kind`.
macro_rules! with_cell {
    ($T:ty, $kind:expr, $c:expr, $lanes:expr, $width:expr, $params:expr, $run:ident, $($rest:expr),*) => {{
        let w = $width;
        let params: (usize, usize) = $params;
        let one = [w, 0];
        let two = [w, w];
        match $kind {
            "mingru" => $run::<$T, MinGru>($($rest,)* MinGru, $lanes, w, ),
            "minlstm" => $run::<$T, MinLstm>($($rest,)* MinLstm, $lanes, w, ),
            "qrnn" => $run::<$T, Qrnn>($($rest,)* Qrnn, $lanes, w, ),
            "rglru" => {
                // SAFETY: `_raw.py` passes the address of a live `(width,)` tensor.
                let (lambda, _) = unsafe { cell_params::<$T>(params, one)? };
                let cell = RgLru::new(lambda, <$T>::from_f64($c));
                $run::<$T, RgLru<$T>>($($rest,)* cell, $lanes, w, )
            }
            "indrnn_relu" | "indrnn_tanh" => {
                // SAFETY: as above.
                let (v, _) = unsafe { cell_params::<$T>(params, one)? };
                let cell = IndRnn { v: v.to_vec(), relu: $kind == "indrnn_relu" };
                $run::<$T, IndRnn<$T>>($($rest,)* cell, $lanes, w, )
            }
            "sru" => {
                // SAFETY: as above, two parameters.
                let (v_f, v_r) = unsafe { cell_params::<$T>(params, two)? };
                let cell = Sru { v_f: v_f.to_vec(), v_r: v_r.to_vec() };
                $run::<$T, Sru<$T>>($($rest,)* cell, $lanes, w, )
            }
            other => Err(PyValueError::new_err(format!("unknown cell {other:?}"))),
        }
    }};
}

/// Forward pass of a fused cell. Inputs `(u, x, p1, p2, s_0)`, outputs `(s, y, s_n)`; `c` is the
/// constant of RG-LRU.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cell_fwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    steps: (usize, usize),
    packed: bool,
    width: usize,
    c: f64,
    inputs: CellAddrs,
    outputs: (usize, usize, usize),
) -> PyResult<()> {
    let lanes = scan_lanes(steps, packed, width)?;
    let params = (inputs.2, inputs.3);
    if double {
        with_cell!(
            f64,
            kind,
            c,
            lanes,
            width,
            params,
            cell_fwd_typed_args,
            py,
            inputs,
            outputs
        )
    } else {
        with_cell!(
            f32,
            kind,
            c,
            lanes,
            width,
            params,
            cell_fwd_typed_args,
            py,
            inputs,
            outputs
        )
    }
}

fn cell_fwd_typed_args<T: KernelFloat, C: Cell<T>>(
    py: Python<'_>,
    inputs: CellAddrs,
    outputs: (usize, usize, usize),
    cell: C,
    lanes: Lanes,
    width: usize,
) -> PyResult<()> {
    cell_fwd_typed::<T, C>(py, cell, lanes, width, inputs, outputs)
}

fn cell_bwd_typed_args<T: KernelFloat, C: Cell<T>>(
    py: Python<'_>,
    inputs: CellBwdAddrs,
    outputs: CellAddrs,
    cell: C,
    lanes: Lanes,
    width: usize,
) -> PyResult<()> {
    cell_bwd_typed::<T, C>(py, cell, lanes, width, inputs, outputs)
}

/// Backward pass of a fused cell. Inputs `(u, x, p1, p2, s_0, s, g_y, g_s_n)`, outputs the
/// gradients of `(u, x, p1, p2, s_0)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cell_bwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    steps: (usize, usize),
    packed: bool,
    width: usize,
    c: f64,
    inputs: CellBwdAddrs,
    outputs: CellAddrs,
) -> PyResult<()> {
    let lanes = scan_lanes(steps, packed, width)?;
    let params = (inputs.2, inputs.3);
    if double {
        with_cell!(
            f64,
            kind,
            c,
            lanes,
            width,
            params,
            cell_bwd_typed_args,
            py,
            inputs,
            outputs
        )
    } else {
        with_cell!(
            f32,
            kind,
            c,
            lanes,
            width,
            params,
            cell_bwd_typed_args,
            py,
            inputs,
            outputs
        )
    }
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, seeds, fanout, replace=false, rng_seed=0))]
fn csr_sample_neighbors_py<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    seeds: PyReadonlyArray1<'py, i64>,
    fanout: usize,
    replace: bool,
    rng_seed: u64,
) -> PyResult<CsrSampleArrays<'py>> {
    let indptr_s = require_contiguous_1d(&indptr, "indptr")?;
    let indices_s = require_contiguous_1d(&indices, "indices")?;
    let seeds_s = require_contiguous_1d(&seeds, "seeds")?;

    let out = run_detached(py, seeds_s.len() >= SAMPLE_PAR_THRESHOLD, || {
        csr_sample_neighbors(indptr_s, indices_s, seeds_s, fanout, replace, rng_seed)
    })?;

    Ok((
        out.indptr.into_pyarray(py),
        out.neighbors.into_pyarray(py),
        out.eids.into_pyarray(py),
    ))
}

/// True if this build contains the CUDA kernels.
#[pyfunction]
fn gpu_built() -> bool {
    cfg!(feature = "gpu")
}

/// Run a GPU call with the GIL released. A missing CUDA library panics inside `cudarc`; like every
/// other panic it must become a Python exception.
#[cfg(feature = "gpu")]
fn run_gpu<F>(py: Python<'_>, f: F) -> PyResult<()>
where
    F: FnOnce() -> Result<(), alrust_gpu::cuda_backend::GpuError> + Send,
{
    match py.detach(|| catch_unwind(AssertUnwindSafe(f))) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(PyRuntimeError::new_err(format!("alrust GPU kernel: {e}"))),
        Err(_) => Err(PyRuntimeError::new_err(
            "alrust GPU kernel: CUDA driver or NVRTC library could not be loaded; \
             alrust.set_device_policy('copy_to_cpu') runs the CPU kernel instead",
        )),
    }
}

/// `target` is `(device ordinal, stream handle)`, `graph` is
/// `(indptr, seeds, counts, error)` addresses and `sizes` is `(seeds, nodes, edges)`.
#[cfg(feature = "gpu")]
#[pyfunction]
fn gpu_count_samples_at(
    py: Python<'_>,
    target: (usize, usize),
    graph: [u64; 4],
    sizes: (usize, usize, usize),
    fanout: usize,
    replace: bool,
) -> PyResult<()> {
    let [indptr, seeds, counts, error] = graph;
    let (num_seeds, num_nodes, num_edges) = sizes;
    let args = alrust_gpu::cuda_backend::SampleArgs {
        num_seeds,
        fanout,
        replace,
    };
    run_gpu(py, || {
        // SAFETY: `_gpu.py` passes live contiguous int64 tensors of these sizes on this device and
        // PyTorch's current stream.
        unsafe {
            alrust_gpu::cuda_backend::count_samples(
                target.0, target.1, indptr, seeds, counts, error, num_nodes, num_edges, args,
            )
        }
    })
}

/// `graph` is `(indptr, indices, seeds, offsets, neighbors, eids)` addresses.
#[cfg(feature = "gpu")]
#[pyfunction]
fn gpu_sample_neighbors_at(
    py: Python<'_>,
    target: (usize, usize),
    graph: [u64; 6],
    num_seeds: usize,
    fanout: usize,
    replace: bool,
    rng_seed: u64,
) -> PyResult<()> {
    let [indptr, indices, seeds, offsets, neighbors, eids] = graph;
    let args = alrust_gpu::cuda_backend::SampleArgs {
        num_seeds,
        fanout,
        replace,
    };
    run_gpu(py, || {
        // SAFETY: as above; `_gpu.py` calls this only after the count kernel reported no error and
        // sizes the outputs from its offsets.
        unsafe {
            alrust_gpu::cuda_backend::sample_neighbors(
                target.0, target.1, indptr, indices, seeds, offsets, neighbors, eids, args,
                rng_seed,
            )
        }
    })
}

#[cfg(feature = "gpu")]
#[pyfunction]
fn gpu_mish_at(
    py: Python<'_>,
    target: (usize, usize),
    x: u64,
    out: u64,
    len: usize,
) -> PyResult<()> {
    run_gpu(py, || {
        // SAFETY: `_gpu.py` passes live contiguous float32 tensors with `len` values.
        unsafe { alrust_gpu::cuda_backend::mish(target.0, target.1, x, out, len) }
    })
}

fn read_lengths(lengths: (usize, usize)) -> PyResult<Vec<usize>> {
    // SAFETY: `_raw.py` passes the address and size of a live contiguous int64 CPU tensor.
    let lengths = unsafe { input_at::<i64>(lengths.0, lengths.1)? };
    lengths
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("lengths must be > 0")))
        .collect()
}

/// `(packed token -> input token, input token -> packed token, batch_sizes, order)`.
#[pyfunction]
fn jagged_layout_at<'py>(
    py: Python<'py>,
    lengths: (usize, usize),
) -> PyResult<[Bound<'py, PyArray1<i64>>; 4]> {
    let layout = jagged_layout(&read_lengths(lengths)?).map_err(to_py_err)?;
    let mut gather = vec![0i64; layout.token_to_packed.len()];
    for (token, &at) in layout.token_to_packed.iter().enumerate() {
        gather[at] = token as i64;
    }
    let to_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect::<Vec<_>>();
    Ok([
        gather.into_pyarray(py),
        to_i64(layout.token_to_packed).into_pyarray(py),
        to_i64(layout.batch_sizes).into_pyarray(py),
        to_i64(layout.order).into_pyarray(py),
    ])
}

fn rnn_jagged_fwd_at_typed<T: KernelFloat>(
    py: Python<'_>,
    lengths: &[usize],
    (tokens, batch, i, h): (usize, usize, usize, usize),
    [values, h_0, w_ih, w_hh, b_ih, b_hh]: [usize; 6],
    [y, h_n]: [usize; 2],
    backend: GemmBackend,
) -> PyResult<()> {
    // SAFETY: as in `rnn_fwd_at_typed`; address 0 marks an absent optional tensor.
    unsafe {
        let optional = |at: usize, len| (at != 0).then(|| input_at::<T>(at, len)).transpose();
        let (h_0, b_ih, b_hh) = (
            optional(h_0, batch * h)?,
            optional(b_ih, h)?,
            optional(b_hh, h)?,
        );
        let values = input_at::<T>(values, tokens * i)?;
        let w_ih = input_at::<T>(w_ih, h * i)?;
        let w_hh = input_at::<T>(w_hh, h * h)?;
        let y = output_at::<T>(y, tokens * h)?;
        let h_n = output_at::<T>(h_n, batch * h)?;
        run_detached(py, rnn_may_parallelize::<T>(tokens, i, h, backend), || {
            jagged_tanh_rnn_forward_into(
                values, lengths, h_0, w_ih, w_hh, b_ih, b_hh, i, h, backend, y, h_n,
            )
        })
    }
}

/// Like [`rnn_tanh_fwd_at`] for concatenated sequences; `lengths` is an address and a size.
#[pyfunction]
fn rnn_tanh_jagged_fwd_at(
    py: Python<'_>,
    double: bool,
    lengths: (usize, usize),
    shape: (usize, usize, usize, usize),
    inputs: [usize; 6],
    outputs: [usize; 2],
    backend: &str,
) -> PyResult<()> {
    let backend = parse_backend(backend)?;
    let lengths = read_lengths(lengths)?;
    if double {
        rnn_jagged_fwd_at_typed::<f64>(py, &lengths, shape, inputs, outputs, backend)
    } else {
        rnn_jagged_fwd_at_typed::<f32>(py, &lengths, shape, inputs, outputs, backend)
    }
}

/// `(nodes, row, col, eids, nodes_per_hop, edges_per_hop)`.
#[pyfunction]
fn csr_sample_subgraph_py<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    seeds: PyReadonlyArray1<'py, i64>,
    fanouts: Vec<usize>,
    replace: bool,
    rng_seed: u64,
) -> PyResult<[Bound<'py, PyArray1<i64>>; 6]> {
    let indptr_s = require_contiguous_1d(&indptr, "indptr")?;
    let indices_s = require_contiguous_1d(&indices, "indices")?;
    let seeds_s = require_contiguous_1d(&seeds, "seeds")?;
    // Later hops are larger than the seed batch, so any of them may use Rayon.
    let out = run_detached(py, true, || {
        csr_sample_subgraph(indptr_s, indices_s, seeds_s, &fanouts, replace, rng_seed)
    })?;
    Ok([
        out.nodes.into_pyarray(py),
        out.row.into_pyarray(py),
        out.col.into_pyarray(py),
        out.eids.into_pyarray(py),
        out.nodes_per_hop.into_pyarray(py),
        out.edges_per_hop.into_pyarray(py),
    ])
}

#[pyfunction]
fn hop_seed(rng_seed: u64, hop: usize) -> u64 {
    alrust_core::graph::hop_seed(rng_seed, hop)
}

/// Panics inside a kernel call, so the tests can check that panics become Python exceptions.
#[pyfunction]
fn panic_for_tests(py: Python<'_>, parallel: bool) -> PyResult<()> {
    run_detached(py, parallel, || {
        panic!("deliberate panic from the test suite")
    })
}

// ---------------------------------------------------------------------------------------------
// Batch B2: gated linear units and sparsemax

fn glu_kind(name: &str) -> PyResult<GluKind> {
    match name {
        "glu" | "sigmoid" => Ok(GluKind::Sigmoid),
        "swiglu" | "silu" => Ok(GluKind::Silu),
        "geglu" | "gelu" => Ok(GluKind::Gelu),
        "geglu_tanh" | "gelu_tanh" => Ok(GluKind::GeluTanh),
        "reglu" | "relu" => Ok(GluKind::Relu),
        other => Err(PyValueError::new_err(format!(
            "unknown gated linear unit {other:?}"
        ))),
    }
}

fn glu_fwd_typed<T: KernelFloat>(
    py: Python<'_>,
    kind: GluKind,
    (rows, width): (usize, usize),
    (x, y): (usize, usize),
) -> PyResult<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("too many values"))?;
    // SAFETY: `_raw.py` passes addresses of live contiguous CPU tensors of these sizes; the output
    // was just allocated and is not aliased.
    let (x, y) = unsafe { (input_at::<T>(x, 2 * n)?, output_at::<T>(y, n)?) };
    run_detached(py, glu_may_parallelize(rows, width), || {
        glu_forward(kind, rows, width, x, y)
    })
}

/// `y = x[..., :w] * act(x[..., w:])` for `rows` rows of `2 * width` values.
#[pyfunction]
fn glu_fwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    shape: (usize, usize),
    io: (usize, usize),
) -> PyResult<()> {
    let kind = glu_kind(kind)?;
    if double {
        glu_fwd_typed::<f64>(py, kind, shape, io)
    } else {
        glu_fwd_typed::<f32>(py, kind, shape, io)
    }
}

fn glu_bwd_typed<T: KernelFloat>(
    py: Python<'_>,
    kind: GluKind,
    (rows, width): (usize, usize),
    (x, g, gx): (usize, usize, usize),
) -> PyResult<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("too many values"))?;
    // SAFETY: as in `glu_fwd_typed`.
    let (x, g, gx) = unsafe {
        (
            input_at::<T>(x, 2 * n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, 2 * n)?,
        )
    };
    run_detached(py, glu_may_parallelize(rows, width), || {
        glu_backward(kind, rows, width, x, g, gx)
    })
}

/// Gradient of `glu_fwd_at` with respect to `x`.
#[pyfunction]
fn glu_bwd_at(
    py: Python<'_>,
    double: bool,
    kind: &str,
    shape: (usize, usize),
    io: (usize, usize, usize),
) -> PyResult<()> {
    let kind = glu_kind(kind)?;
    if double {
        glu_bwd_typed::<f64>(py, kind, shape, io)
    } else {
        glu_bwd_typed::<f32>(py, kind, shape, io)
    }
}

fn sparsemax_fwd_typed<T: KernelFloat>(
    py: Python<'_>,
    (rows, width): (usize, usize),
    (z, y): (usize, usize),
) -> PyResult<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("too many values"))?;
    // SAFETY: as in `glu_fwd_typed`.
    let (z, y) = unsafe { (input_at::<T>(z, n)?, output_at::<T>(y, n)?) };
    run_detached(py, sparsemax_may_parallelize(rows, width), || {
        sparsemax_forward(rows, width, z, y)
    })
}

/// Sparsemax of `rows` rows of `width` values.
#[pyfunction]
fn sparsemax_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    io: (usize, usize),
) -> PyResult<()> {
    if double {
        sparsemax_fwd_typed::<f64>(py, shape, io)
    } else {
        sparsemax_fwd_typed::<f32>(py, shape, io)
    }
}

fn sparsemax_bwd_typed<T: KernelFloat>(
    py: Python<'_>,
    (rows, width): (usize, usize),
    (y, g, gz): (usize, usize, usize),
) -> PyResult<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("too many values"))?;
    // SAFETY: as in `glu_fwd_typed`.
    let (y, g, gz) = unsafe {
        (
            input_at::<T>(y, n)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gz, n)?,
        )
    };
    run_detached(py, sparsemax_may_parallelize(rows, width), || {
        sparsemax_backward(rows, width, y, g, gz)
    })
}

/// Gradient of `sparsemax_fwd_at`, from its output and the output gradient.
#[pyfunction]
fn sparsemax_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    io: (usize, usize, usize),
) -> PyResult<()> {
    if double {
        sparsemax_bwd_typed::<f64>(py, shape, io)
    } else {
        sparsemax_bwd_typed::<f32>(py, shape, io)
    }
}

fn rms_norm_fwd_typed<T: KernelFloat>(
    py: Python<'_>,
    (rows, width): (usize, usize),
    eps: f64,
    weighted: bool,
    (x, w, y, r): (usize, usize, usize, usize),
) -> PyResult<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("too many values"))?;
    let wl = if weighted { width } else { 0 };
    // SAFETY: as in `glu_fwd_typed`; without a weight its address is not read (length 0).
    let (x, w, y, r) = unsafe {
        (
            input_at::<T>(x, n)?,
            input_at::<T>(w, wl)?,
            output_at::<T>(y, n)?,
            output_at::<T>(r, rows)?,
        )
    };
    let eps = T::from_f64(eps);
    run_detached(py, rms_norm_may_parallelize(rows, width), || {
        rms_norm_forward(rows, width, eps, w, x, y, r)
    })
}

/// RMSNorm of `rows` rows of `width` values, with an optional weight; also returns `1 / rms`.
#[pyfunction]
fn rms_norm_fwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    eps: f64,
    weighted: bool,
    io: (usize, usize, usize, usize),
) -> PyResult<()> {
    if double {
        rms_norm_fwd_typed::<f64>(py, shape, eps, weighted, io)
    } else {
        rms_norm_fwd_typed::<f32>(py, shape, eps, weighted, io)
    }
}

fn rms_norm_bwd_typed<T: KernelFloat>(
    py: Python<'_>,
    (rows, width): (usize, usize),
    weighted: bool,
    (w, x, r, g, gx, gw): (usize, usize, usize, usize, usize, usize),
) -> PyResult<()> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| PyValueError::new_err("too many values"))?;
    let wl = if weighted { width } else { 0 };
    // SAFETY: as in `rms_norm_fwd_typed`.
    let (w, x, r, g, gx, gw) = unsafe {
        (
            input_at::<T>(w, wl)?,
            input_at::<T>(x, n)?,
            input_at::<T>(r, rows)?,
            input_at::<T>(g, n)?,
            output_at::<T>(gx, n)?,
            output_at::<T>(gw, wl)?,
        )
    };
    run_detached(py, rms_norm_may_parallelize(rows, width), || {
        rms_norm_backward(rows, width, w, x, r, g, gx, gw)
    })
}

/// Gradient of `rms_norm_fwd_at` with respect to the input and, with a weight, the weight.
#[pyfunction]
fn rms_norm_bwd_at(
    py: Python<'_>,
    double: bool,
    shape: (usize, usize),
    weighted: bool,
    io: (usize, usize, usize, usize, usize, usize),
) -> PyResult<()> {
    if double {
        rms_norm_bwd_typed::<f64>(py, shape, weighted, io)
    } else {
        rms_norm_bwd_typed::<f32>(py, shape, weighted, io)
    }
}

mod b2x;

#[pymodule]
fn _alrust_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    b2x::register(m)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(last_kernel_ns, m)?)?;
    m.add_function(wrap_pyfunction!(packed_rnn_tanh_forward, m)?)?;
    m.add_function(wrap_pyfunction!(packed_rnn_tanh_backward, m)?)?;
    m.add_function(wrap_pyfunction!(activation_fwd, m)?)?;
    m.add_function(wrap_pyfunction!(activation_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(csr_sample_neighbors_py, m)?)?;
    m.add_function(wrap_pyfunction!(activation_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(activation_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(rnn_tanh_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(rnn_tanh_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(jagged_layout_at, m)?)?;
    m.add_function(wrap_pyfunction!(rnn_tanh_jagged_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(lstm_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(lstm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(gru_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(gru_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(copy_rows_at, m)?)?;
    m.add_function(wrap_pyfunction!(linear_scan_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(glu_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(glu_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(sparsemax_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(sparsemax_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(rms_norm_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(rms_norm_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(linear_scan_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(complex_columns_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(complex_columns_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(cell_fwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(cell_bwd_at, m)?)?;
    m.add_function(wrap_pyfunction!(csr_sample_subgraph_py, m)?)?;
    m.add_function(wrap_pyfunction!(hop_seed, m)?)?;
    m.add_function(wrap_pyfunction!(panic_for_tests, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_built, m)?)?;
    #[cfg(feature = "gpu")]
    {
        m.add_function(wrap_pyfunction!(gpu_count_samples_at, m)?)?;
        m.add_function(wrap_pyfunction!(gpu_sample_neighbors_at, m)?)?;
        m.add_function(wrap_pyfunction!(gpu_mish_at, m)?)?;
    }
    m.add_class::<PreparedRnn>()?;
    Ok(())
}
