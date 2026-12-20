// SPDX-License-Identifier: MIT OR Apache-2.0
//! CUDA kernels via `cudarc` and NVRTC.
//!
//! The kernels run in the device's primary context, which is the one PyTorch uses, and on the
//! stream the caller passes in, so they are ordered with surrounding PyTorch work and need no
//! host synchronization or copies. CUDA libraries are loaded on first use, not at import.

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, result, sys};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::collections::HashMap;
use std::ffi::{c_int, c_longlong, c_ulonglong, c_void};
use std::sync::{Arc, Mutex, OnceLock};

/// CUDA C++ source of every kernel.
pub const KERNEL_SOURCE: &str = include_str!("kernels.cu");

const BLOCK: u32 = 256;

/// Device memory address, as returned by `Tensor.data_ptr()`.
pub type DevicePtr = sys::CUdeviceptr;

#[derive(Debug)]
pub struct GpuError(String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

fn err(what: &'static str) -> impl Fn(cudarc::driver::DriverError) -> GpuError {
    move |e| GpuError(format!("{what}: {e}"))
}

struct Device {
    ctx: Arc<CudaContext>,
    _module: Arc<CudaModule>,
    count: CudaFunction,
    sample: CudaFunction,
    mish: CudaFunction,
}

impl Device {
    fn new(ordinal: usize) -> Result<Self, GpuError> {
        let ctx = CudaContext::new(ordinal).map_err(err("cannot open CUDA device"))?;
        let options = CompileOptions {
            name: Some("alrust_kernels.cu".to_string()),
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(KERNEL_SOURCE, options)
            .map_err(|e| GpuError(format!("NVRTC could not compile the kernels: {e:?}")))?;
        let module = ctx
            .load_module(ptx)
            .map_err(err("cannot load the compiled kernels"))?;
        let function = |name| {
            module
                .load_function(name)
                .map_err(err("kernel not found in module"))
        };
        Ok(Self {
            count: function("count_samples")?,
            sample: function("sample_neighbors")?,
            mish: function("mish")?,
            ctx,
            _module: module,
        })
    }
}

/// Compiled kernels for `ordinal`, built on first use and kept for the life of the process.
fn device(ordinal: usize) -> Result<Arc<Device>, GpuError> {
    static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Device>>>> = OnceLock::new();
    let mut devices = DEVICES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(device) = devices.get(&ordinal) {
        return Ok(device.clone());
    }
    let device = Arc::new(Device::new(ordinal)?);
    devices.insert(ordinal, device.clone());
    Ok(device)
}

fn arg<T>(value: &T) -> *mut c_void {
    std::ptr::from_ref(value).cast_mut().cast()
}

/// Launch one thread per item.
///
/// # Safety
/// `params` must point to arguments matching the kernel's signature, every device address among
/// them must be valid for what the kernel accesses, and `stream` must be a live stream (or 0).
unsafe fn launch(
    device: &Device,
    function: &CudaFunction,
    items: usize,
    stream: usize,
    params: &mut [*mut c_void],
) -> Result<(), GpuError> {
    if items == 0 {
        return Ok(());
    }
    let blocks = u32::try_from(items.div_ceil(BLOCK as usize))
        .map_err(|_| GpuError(format!("{items} items are too many for one kernel launch")))?;
    device
        .ctx
        .bind_to_thread()
        .map_err(err("cannot bind the CUDA context"))?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        result::launch_kernel(
            function.cu_function(),
            (blocks, 1, 1),
            (BLOCK, 1, 1),
            0,
            stream as sys::CUstream,
            params,
        )
    }
    .map_err(err("kernel launch failed"))
}

/// Sizes and options shared by both sampling kernels.
#[derive(Debug, Clone, Copy)]
pub struct SampleArgs {
    pub num_seeds: usize,
    pub fanout: usize,
    pub replace: bool,
}

/// Write the number of samples per seed to `counts`, and a nonzero code to `error` on bad input.
///
/// # Safety
/// Addresses must be valid on `ordinal`: `indptr` for `num_nodes + 1`, `seeds` and `counts` for
/// `num_seeds`, and `error` for one `i64`. `stream` must be 0 or a live stream of that device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn count_samples(
    ordinal: usize,
    stream: usize,
    indptr: DevicePtr,
    seeds: DevicePtr,
    counts: DevicePtr,
    error: DevicePtr,
    num_nodes: usize,
    num_edges: usize,
    args: SampleArgs,
) -> Result<(), GpuError> {
    let device = device(ordinal)?;
    let num_seeds = args.num_seeds as c_longlong;
    let (num_nodes, num_edges) = (num_nodes as c_longlong, num_edges as c_longlong);
    let (fanout, replace) = (args.fanout as c_longlong, c_int::from(args.replace));
    let mut params = [
        arg(&indptr),
        arg(&seeds),
        arg(&counts),
        arg(&error),
        arg(&num_seeds),
        arg(&num_nodes),
        arg(&num_edges),
        arg(&fanout),
        arg(&replace),
    ];
    // SAFETY: argument order and types match `count_samples` in kernels.cu; addresses are
    // guaranteed by the caller.
    unsafe { launch(&device, &device.count, args.num_seeds, stream, &mut params) }
}

/// Fill `neighbors` and `eids` for offsets derived from a successful [`count_samples`].
///
/// # Safety
/// As [`count_samples`]; additionally `offsets` must hold `num_seeds + 1` exclusive prefix sums of
/// those counts and `neighbors`/`eids` must be valid for the last offset.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sample_neighbors(
    ordinal: usize,
    stream: usize,
    indptr: DevicePtr,
    indices: DevicePtr,
    seeds: DevicePtr,
    offsets: DevicePtr,
    neighbors: DevicePtr,
    eids: DevicePtr,
    args: SampleArgs,
    rng_seed: u64,
) -> Result<(), GpuError> {
    let device = device(ordinal)?;
    let num_seeds = args.num_seeds as c_longlong;
    let (fanout, replace) = (args.fanout as c_longlong, c_int::from(args.replace));
    let rng_seed = rng_seed as c_ulonglong;
    let mut params = [
        arg(&indptr),
        arg(&indices),
        arg(&seeds),
        arg(&offsets),
        arg(&neighbors),
        arg(&eids),
        arg(&num_seeds),
        arg(&fanout),
        arg(&replace),
        arg(&rng_seed),
    ];
    // SAFETY: argument order and types match `sample_neighbors` in kernels.cu; addresses are
    // guaranteed by the caller.
    unsafe { launch(&device, &device.sample, args.num_seeds, stream, &mut params) }
}

/// `out[i] = mish(x[i])` for `f32`.
///
/// # Safety
/// `x` and `out` must be valid for `len` `f32` values on `ordinal`; `stream` as above.
pub unsafe fn mish(
    ordinal: usize,
    stream: usize,
    x: DevicePtr,
    out: DevicePtr,
    len: usize,
) -> Result<(), GpuError> {
    let device = device(ordinal)?;
    let n = len as c_longlong;
    let mut params = [arg(&x), arg(&out), arg(&n)];
    // SAFETY: argument order and types match `mish` in kernels.cu; addresses are guaranteed by
    // the caller.
    unsafe { launch(&device, &device.mish, len, stream, &mut params) }
}
