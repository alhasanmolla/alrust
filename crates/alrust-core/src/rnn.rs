// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed & dense `tanh` RNN forward and backward kernels.
//!
//! Performance engineering:
//! - Pre-projects `X @ W_ih^T` in a single GEMM before the time loop.
//! - Pre-allocates all scratch buffers once before the time loop (zero allocations in loop).
//! - Fuses bias addition and `tanh` activation in a single pass.
//! - Backward computes `dW_ih`, `dW_hh` and `dX` in three large GEMMs outside the time loop.

use crate::activations::fused_bias_tanh;
use crate::error::{AlRustError, Result};
use crate::gemm::{GEMM_PAR_THRESHOLD, GemmBackend, KernelFloat, gemm_rm};

/// Pre-packed transposed weights for low-latency repeated CPU RNN inference.
#[derive(Debug, Clone)]
pub struct PreparedRnnWeights<T: KernelFloat> {
    pub input_size: usize,
    pub hidden_size: usize,
    pub w_ih_t: Vec<T>, // [I, H] row-major
    pub w_hh_t: Vec<T>, // [H, H] row-major
    pub bias: Vec<T>,   // [H] = b_ih + b_hh
    source: SourceWeights<T>,
}

/// Untouched copy of the weights a [`PreparedRnnWeights`] was built from.
#[derive(Debug, Clone)]
struct SourceWeights<T> {
    w_ih: Vec<T>,
    w_hh: Vec<T>,
    b_ih: Option<Vec<T>>,
    b_hh: Option<Vec<T>>,
}

impl<T: KernelFloat> PreparedRnnWeights<T> {
    /// Pre-pack `w_ih` (`[H, I]`), `w_hh` (`[H, H]`), and optional biases (`[H]`).
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        w_ih: &[T],
        w_hh: &[T],
        b_ih: Option<&[T]>,
        b_hh: Option<&[T]>,
    ) -> Result<Self> {
        let expected_ih = hidden_size * input_size;
        let expected_hh = hidden_size * hidden_size;
        if w_ih.len() != expected_ih {
            return Err(AlRustError::InvalidShape(format!(
                "w_ih length mismatch: expected {expected_ih}, got {}",
                w_ih.len()
            )));
        }
        if w_hh.len() != expected_hh {
            return Err(AlRustError::InvalidShape(format!(
                "w_hh length mismatch: expected {expected_hh}, got {}",
                w_hh.len()
            )));
        }

        let mut w_ih_t = vec![T::zero_val(); input_size * hidden_size];
        for h in 0..hidden_size {
            for i in 0..input_size {
                w_ih_t[i * hidden_size + h] = w_ih[h * input_size + i];
            }
        }

        let mut w_hh_t = vec![T::zero_val(); hidden_size * hidden_size];
        for h0 in 0..hidden_size {
            for h1 in 0..hidden_size {
                w_hh_t[h1 * hidden_size + h0] = w_hh[h0 * hidden_size + h1];
            }
        }

        let mut bias = vec![T::zero_val(); hidden_size];
        if let Some(b) = b_ih {
            if b.len() != hidden_size {
                return Err(AlRustError::InvalidShape(format!(
                    "b_ih length mismatch: expected {hidden_size}, got {}",
                    b.len()
                )));
            }
            for (dst, &src) in bias.iter_mut().zip(b.iter()) {
                *dst += src;
            }
        }
        if let Some(b) = b_hh {
            if b.len() != hidden_size {
                return Err(AlRustError::InvalidShape(format!(
                    "b_hh length mismatch: expected {hidden_size}, got {}",
                    b.len()
                )));
            }
            for (dst, &src) in bias.iter_mut().zip(b.iter()) {
                *dst += src;
            }
        }

        Ok(Self {
            input_size,
            hidden_size,
            w_ih_t,
            w_hh_t,
            bias,
            source: SourceWeights {
                w_ih: w_ih.to_vec(),
                w_hh: w_hh.to_vec(),
                b_ih: b_ih.map(<[T]>::to_vec),
                b_hh: b_hh.map(<[T]>::to_vec),
            },
        })
    }

    /// True if these are still the exact values this cache was built from.
    ///
    /// PyTorch's version counter misses writes through `param.data`, so cache validity is decided
    /// by content. This reads each weight once, far less work than one forward pass. Weights
    /// containing NaN never match, which only costs a rebuild.
    pub fn matches(&self, w_ih: &[T], w_hh: &[T], b_ih: Option<&[T]>, b_hh: Option<&[T]>) -> bool {
        self.source.w_ih == w_ih
            && self.source.w_hh == w_hh
            && self.source.b_ih.as_deref() == b_ih
            && self.source.b_hh.as_deref() == b_hh
    }
}

/// Output buffers of packed RNN forward pass.
#[derive(Debug, Clone)]
pub struct RnnForwardOutput<T: KernelFloat> {
    pub y_packed: Vec<T>, // [total_tokens, H]
    pub h_n: Vec<T>,      // [B, H]
}

/// Output buffers of packed RNN backward pass.
#[derive(Debug, Clone)]
pub struct RnnBackwardOutput<T: KernelFloat> {
    pub dx_packed: Vec<T>, // [total_tokens, I]
    pub dh_0: Vec<T>,      // [B, H]
    pub dw_ih: Vec<T>,     // [H, I]
    pub dw_hh: Vec<T>,     // [H, H]
    pub db_ih: Vec<T>,     // [H]
    pub db_hh: Vec<T>,     // [H]
}

pub(crate) fn validate_batch_sizes(
    batch_sizes: &[usize],
    total_tokens: usize,
    batch_b: usize,
) -> Result<()> {
    if batch_sizes.is_empty() {
        if total_tokens != 0 || batch_b != 0 {
            return Err(AlRustError::InvalidShape(
                "batch_sizes is empty while total_tokens or batch_size > 0".to_string(),
            ));
        }
        return Ok(());
    }
    if batch_sizes[0] != batch_b {
        return Err(AlRustError::InvalidShape(format!(
            "batch_sizes[0] ({}) must match h_0 batch size ({batch_b})",
            batch_sizes[0]
        )));
    }
    let mut sum = 0usize;
    let mut prev = usize::MAX;
    for (t, &bt) in batch_sizes.iter().enumerate() {
        if bt == 0 {
            return Err(AlRustError::InvalidArgument(format!(
                "batch_sizes[{t}] must be > 0"
            )));
        }
        if bt > prev {
            return Err(AlRustError::InvalidArgument(format!(
                "batch_sizes must be non-increasing: batch_sizes[{t}]={bt} > prev={prev}"
            )));
        }
        sum = sum
            .checked_add(bt)
            .ok_or_else(|| AlRustError::InvalidShape("total_tokens overflow".to_string()))?;
        prev = bt;
    }
    if sum != total_tokens {
        return Err(AlRustError::InvalidShape(format!(
            "sum(batch_sizes) = {sum} does not match x_packed rows = {total_tokens}"
        )));
    }
    Ok(())
}

/// Check every forward input. Returns `(total_tokens, batch, b_ih + b_hh)`.
#[allow(clippy::too_many_arguments)]
fn validate_forward<T: KernelFloat>(
    x_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    w_ih: &[T],
    w_hh: &[T],
    b_ih: Option<&[T]>,
    b_hh: Option<&[T]>,
    input_size: usize,
    hidden_size: usize,
) -> Result<(usize, usize, Vec<T>)> {
    if input_size == 0 || hidden_size == 0 {
        return Err(AlRustError::InvalidShape(
            "input_size and hidden_size must be > 0".to_string(),
        ));
    }
    if x_packed.len() % input_size != 0 {
        return Err(AlRustError::InvalidShape(format!(
            "x_packed len ({}) not divisible by input_size ({input_size})",
            x_packed.len()
        )));
    }
    let total_tokens = x_packed.len() / input_size;
    if h_0.len() % hidden_size != 0 {
        return Err(AlRustError::InvalidShape(format!(
            "h_0 len ({}) not divisible by hidden_size ({hidden_size})",
            h_0.len()
        )));
    }
    let batch_b = h_0.len() / hidden_size;
    validate_batch_sizes(batch_sizes, total_tokens, batch_b)?;

    if w_ih.len() != hidden_size * input_size {
        return Err(AlRustError::InvalidShape(format!(
            "w_ih len ({}) != hidden_size * input_size ({})",
            w_ih.len(),
            hidden_size * input_size
        )));
    }
    if w_hh.len() != hidden_size * hidden_size {
        return Err(AlRustError::InvalidShape(format!(
            "w_hh len ({}) != hidden_size * hidden_size ({})",
            w_hh.len(),
            hidden_size * hidden_size
        )));
    }

    let mut bias = vec![T::zero_val(); hidden_size];
    if let Some(b) = b_ih {
        if b.len() != hidden_size {
            return Err(AlRustError::InvalidShape(format!(
                "b_ih len ({}) != hidden_size ({hidden_size})",
                b.len()
            )));
        }
        for (d, &s) in bias.iter_mut().zip(b.iter()) {
            *d += s;
        }
    }
    if let Some(b) = b_hh {
        if b.len() != hidden_size {
            return Err(AlRustError::InvalidShape(format!(
                "b_hh len ({}) != hidden_size ({hidden_size})",
                b.len()
            )));
        }
        for (d, &s) in bias.iter_mut().zip(b.iter()) {
            *d += s;
        }
    }
    Ok((total_tokens, batch_b, bias))
}

/// View a generic slice as `f32` if `T` is `f32` and the AVX2 engine can run here.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn native_slice<T: KernelFloat>(s: &[T]) -> Option<&[f32]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() && crate::native::available() {
        // SAFETY: `T` is exactly `f32`, so size, alignment, layout and lifetime are unchanged.
        return Some(unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, s.len()) });
    }
    None
}

/// Mutable version of [`native_slice`].
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn native_slice_mut<T: KernelFloat>(s: &mut [T]) -> Option<&mut [f32]> {
    native_slice(s)?;
    // SAFETY: as in `native_slice`; `s` is uniquely borrowed for the returned lifetime.
    Some(unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut f32, s.len()) })
}

/// True if an RNN call of this size can reach Rayon.
pub fn rnn_may_parallelize<T: KernelFloat>(
    total_tokens: usize,
    input_size: usize,
    hidden_size: usize,
    backend: GemmBackend,
) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if backend == GemmBackend::Auto && native_slice::<T>(&[]).is_some() {
        return crate::native::may_parallelize(total_tokens, input_size, hidden_size);
    }
    let _ = backend;
    total_tokens
        .saturating_mul(hidden_size)
        .saturating_mul(input_size.max(hidden_size))
        >= GEMM_PAR_THRESHOLD
}

/// Forward pass for packed variable-length `tanh` RNN into caller-provided buffers.
///
/// Shapes are those of [`packed_tanh_rnn_forward`]; `y_packed` is `[total_tokens, hidden_size]`
/// and `h_n` is `[batch_sizes[0], hidden_size]`. Both are fully overwritten.
#[allow(clippy::too_many_arguments)]
pub fn packed_tanh_rnn_forward_into<T: KernelFloat>(
    x_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    w_ih: &[T],
    w_hh: &[T],
    b_ih: Option<&[T]>,
    b_hh: Option<&[T]>,
    input_size: usize,
    hidden_size: usize,
    backend: GemmBackend,
    y_packed: &mut [T],
    h_n: &mut [T],
) -> Result<()> {
    let (total_tokens, batch_b, bias) = validate_forward(
        x_packed,
        batch_sizes,
        h_0,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        input_size,
        hidden_size,
    )?;
    if y_packed.len() != total_tokens * hidden_size || h_n.len() != batch_b * hidden_size {
        return Err(AlRustError::InvalidShape(
            "output buffer length mismatch".to_string(),
        ));
    }
    if total_tokens == 0 {
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if backend == GemmBackend::Auto {
        if let (Some(x), Some(h_0), Some(w_ih), Some(w_hh), Some(bias), Some(y), Some(h_n)) = (
            native_slice(x_packed),
            native_slice(h_0),
            native_slice(w_ih),
            native_slice(w_hh),
            native_slice(&bias),
            native_slice_mut(y_packed),
            native_slice_mut(h_n),
        ) {
            crate::native::rnn_forward(
                x,
                batch_sizes,
                h_0,
                w_ih,
                w_hh,
                bias,
                input_size,
                hidden_size,
                y,
                h_n,
            );
            return Ok(());
        }
    }
    let _ = bias;

    let portable = match backend {
        GemmBackend::Auto => GemmBackend::Faer,
        other => other,
    };
    let out = packed_tanh_rnn_forward(
        x_packed,
        batch_sizes,
        h_0,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        input_size,
        hidden_size,
        portable,
    )?;
    y_packed.copy_from_slice(&out.y_packed);
    h_n.copy_from_slice(&out.h_n);
    Ok(())
}

/// Forward pass for packed variable-length `tanh` RNN.
///
/// - `x_packed`: `[total_tokens, input_size]`
/// - `batch_sizes`: `[t_max]`, non-increasing positive sequence counts per step
/// - `h_0`: `[batch_sizes[0], hidden_size]`
/// - `w_ih`: `[hidden_size, input_size]`
/// - `w_hh`: `[hidden_size, hidden_size]`
#[allow(clippy::too_many_arguments)]
pub fn packed_tanh_rnn_forward<T: KernelFloat>(
    x_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    w_ih: &[T],
    w_hh: &[T],
    b_ih: Option<&[T]>,
    b_hh: Option<&[T]>,
    input_size: usize,
    hidden_size: usize,
    backend: GemmBackend,
) -> Result<RnnForwardOutput<T>> {
    let (total_tokens, batch_b, bias) = validate_forward(
        x_packed,
        batch_sizes,
        h_0,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        input_size,
        hidden_size,
    )?;
    if backend == GemmBackend::Auto {
        let mut y_packed = vec![T::zero_val(); total_tokens * hidden_size];
        let mut h_n = vec![T::zero_val(); batch_b * hidden_size];
        packed_tanh_rnn_forward_into(
            x_packed,
            batch_sizes,
            h_0,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            input_size,
            hidden_size,
            backend,
            &mut y_packed,
            &mut h_n,
        )?;
        return Ok(RnnForwardOutput { y_packed, h_n });
    }

    if total_tokens == 0 {
        return Ok(RnnForwardOutput {
            y_packed: Vec::new(),
            h_n: Vec::new(),
        });
    }

    // 1. Pre-compute X @ W_ih^T for all tokens in one big GEMM before the time loop.
    let mut y_packed = vec![T::zero_val(); total_tokens * hidden_size];
    gemm_rm(
        backend,
        total_tokens,
        input_size,
        hidden_size,
        x_packed,
        false,
        w_ih,
        true,
        &mut y_packed,
        false,
        true,
    )?;

    // 2. Pre-allocate scratch buffers once; zero allocations inside the time loop.
    let mut h_prev = h_0.to_vec();
    let mut h_n = vec![T::zero_val(); batch_b * hidden_size];
    let mut hh_buf = vec![T::zero_val(); batch_b * hidden_size];

    let mut offset = 0usize;
    for &bt in batch_sizes {
        let count = bt * hidden_size;
        let allow_par = bt * hidden_size * hidden_size >= 4_194_304;
        gemm_rm(
            backend,
            bt,
            hidden_size,
            hidden_size,
            &h_prev[..count],
            false,
            w_hh,
            true,
            &mut hh_buf[..count],
            false,
            allow_par,
        )?;

        let y_slice = &mut y_packed[offset * hidden_size..(offset + bt) * hidden_size];
        let hh_slice = &hh_buf[..count];
        for (y_row, hh_row) in y_slice
            .chunks_exact_mut(hidden_size)
            .zip(hh_slice.chunks_exact(hidden_size))
        {
            fused_bias_tanh(y_row, hh_row, &bias);
        }
        h_prev[..count].copy_from_slice(y_slice);
        h_n[..count].copy_from_slice(y_slice);
        offset += bt;
    }

    Ok(RnnForwardOutput { y_packed, h_n })
}

/// Forward pass using pre-packed transposed weights (`PreparedRnnWeights`).
/// Avoids transposing weights during GEMM for low-latency CPU inference.
pub fn packed_tanh_rnn_forward_prepared<T: KernelFloat>(
    x_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    weights: &PreparedRnnWeights<T>,
    backend: GemmBackend,
) -> Result<RnnForwardOutput<T>> {
    let input_size = weights.input_size;
    let hidden_size = weights.hidden_size;
    if x_packed.len() % input_size != 0 {
        return Err(AlRustError::InvalidShape(format!(
            "x_packed len ({}) not divisible by input_size ({input_size})",
            x_packed.len()
        )));
    }
    let total_tokens = x_packed.len() / input_size;
    if h_0.len() % hidden_size != 0 {
        return Err(AlRustError::InvalidShape(format!(
            "h_0 len ({}) not divisible by hidden_size ({hidden_size})",
            h_0.len()
        )));
    }
    let batch_b = h_0.len() / hidden_size;
    validate_batch_sizes(batch_sizes, total_tokens, batch_b)?;

    if total_tokens == 0 {
        return Ok(RnnForwardOutput {
            y_packed: Vec::new(),
            h_n: Vec::new(),
        });
    }

    let mut y_packed = vec![T::zero_val(); total_tokens * hidden_size];
    gemm_rm(
        backend,
        total_tokens,
        input_size,
        hidden_size,
        x_packed,
        false,
        &weights.w_ih_t,
        false,
        &mut y_packed,
        false,
        true,
    )?;

    let mut h_prev = h_0.to_vec();
    let mut h_n = vec![T::zero_val(); batch_b * hidden_size];
    let mut hh_buf = vec![T::zero_val(); batch_b * hidden_size];

    let mut offset = 0usize;
    for &bt in batch_sizes {
        let count = bt * hidden_size;
        let allow_par = bt * hidden_size * hidden_size >= 4_194_304;
        gemm_rm(
            backend,
            bt,
            hidden_size,
            hidden_size,
            &h_prev[..count],
            false,
            &weights.w_hh_t,
            false,
            &mut hh_buf[..count],
            false,
            allow_par,
        )?;

        let y_slice = &mut y_packed[offset * hidden_size..(offset + bt) * hidden_size];
        let hh_slice = &hh_buf[..count];
        for (y_row, hh_row) in y_slice
            .chunks_exact_mut(hidden_size)
            .zip(hh_slice.chunks_exact(hidden_size))
        {
            fused_bias_tanh(y_row, hh_row, &weights.bias);
        }
        h_prev[..count].copy_from_slice(y_slice);
        h_n[..count].copy_from_slice(y_slice);
        offset += bt;
    }

    Ok(RnnForwardOutput { y_packed, h_n })
}

/// Check every backward input. Returns `(total_tokens, batch)`.
#[allow(clippy::too_many_arguments)]
fn validate_backward<T: KernelFloat>(
    grad_y_packed: &[T],
    grad_h_n: &[T],
    x_packed: &[T],
    y_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    w_ih: &[T],
    w_hh: &[T],
    input_size: usize,
    hidden_size: usize,
) -> Result<(usize, usize)> {
    if input_size == 0 || hidden_size == 0 {
        return Err(AlRustError::InvalidShape(
            "input_size and hidden_size must be > 0".to_string(),
        ));
    }
    if x_packed.len() % input_size != 0 {
        return Err(AlRustError::InvalidShape(
            "x_packed len not divisible by input_size".to_string(),
        ));
    }
    let total_tokens = x_packed.len() / input_size;
    if y_packed.len() != total_tokens * hidden_size
        || grad_y_packed.len() != total_tokens * hidden_size
    {
        return Err(AlRustError::InvalidShape(
            "y_packed or grad_y_packed length mismatch".to_string(),
        ));
    }
    if h_0.len() % hidden_size != 0 || grad_h_n.len() != h_0.len() {
        return Err(AlRustError::InvalidShape(
            "h_0 or grad_h_n length mismatch".to_string(),
        ));
    }
    let batch_b = h_0.len() / hidden_size;
    validate_batch_sizes(batch_sizes, total_tokens, batch_b)?;

    if w_ih.len() != hidden_size * input_size || w_hh.len() != hidden_size * hidden_size {
        return Err(AlRustError::InvalidShape(
            "weight length mismatch".to_string(),
        ));
    }
    Ok((total_tokens, batch_b))
}

/// Destination buffers for [`packed_tanh_rnn_backward_into`]. `None` skips that gradient's work.
#[derive(Debug)]
pub struct RnnGradsMut<'a, T> {
    pub dx_packed: Option<&'a mut [T]>, // [total_tokens, I]
    pub dh_0: Option<&'a mut [T]>,      // [B, H]
    pub dw_ih: Option<&'a mut [T]>,     // [H, I]
    pub dw_hh: Option<&'a mut [T]>,     // [H, H]
    pub db: Option<&'a mut [T]>,        // [H], the same for both biases
}

/// Backward pass for packed variable-length `tanh` RNN, computing only the requested gradients.
#[allow(clippy::too_many_arguments)]
pub fn packed_tanh_rnn_backward_into<T: KernelFloat>(
    grad_y_packed: &[T],
    grad_h_n: &[T],
    x_packed: &[T],
    y_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    w_ih: &[T],
    w_hh: &[T],
    input_size: usize,
    hidden_size: usize,
    backend: GemmBackend,
    grads: RnnGradsMut<'_, T>,
) -> Result<()> {
    let (total_tokens, _) = validate_backward(
        grad_y_packed,
        grad_h_n,
        x_packed,
        y_packed,
        batch_sizes,
        h_0,
        w_ih,
        w_hh,
        input_size,
        hidden_size,
    )?;
    let wrong = |g: &Option<&mut [T]>, len: usize| g.as_ref().is_some_and(|g| g.len() != len);
    if wrong(&grads.dx_packed, x_packed.len())
        || wrong(&grads.dh_0, h_0.len())
        || wrong(&grads.dw_ih, w_ih.len())
        || wrong(&grads.dw_hh, w_hh.len())
        || wrong(&grads.db, hidden_size)
    {
        return Err(AlRustError::InvalidShape(
            "gradient buffer length mismatch".to_string(),
        ));
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if backend == GemmBackend::Auto && total_tokens > 0 {
        if let (Some(gy), Some(ghn), Some(x), Some(y), Some(h_0), Some(w_ih), Some(w_hh)) = (
            native_slice(grad_y_packed),
            native_slice(grad_h_n),
            native_slice(x_packed),
            native_slice(y_packed),
            native_slice(h_0),
            native_slice(w_ih),
            native_slice(w_hh),
        ) {
            crate::native::rnn_backward(
                gy,
                ghn,
                x,
                y,
                batch_sizes,
                h_0,
                w_ih,
                w_hh,
                input_size,
                hidden_size,
                crate::native::Grads {
                    dx: grads.dx_packed.and_then(native_slice_mut),
                    dh_0: grads.dh_0.and_then(native_slice_mut),
                    dw_ih: grads.dw_ih.and_then(native_slice_mut),
                    dw_hh: grads.dw_hh.and_then(native_slice_mut),
                    db: grads.db.and_then(native_slice_mut),
                },
            );
            return Ok(());
        }
    }
    let _ = total_tokens;

    let out = packed_tanh_rnn_backward(
        grad_y_packed,
        grad_h_n,
        x_packed,
        y_packed,
        batch_sizes,
        h_0,
        w_ih,
        w_hh,
        input_size,
        hidden_size,
        backend,
    )?;
    for (dst, src) in [
        (grads.dx_packed, &out.dx_packed),
        (grads.dh_0, &out.dh_0),
        (grads.dw_ih, &out.dw_ih),
        (grads.dw_hh, &out.dw_hh),
        (grads.db, &out.db_ih),
    ] {
        if let Some(dst) = dst {
            dst.copy_from_slice(src);
        }
    }
    Ok(())
}

/// Backward pass for packed variable-length `tanh` RNN.
#[allow(clippy::too_many_arguments)]
pub fn packed_tanh_rnn_backward<T: KernelFloat>(
    grad_y_packed: &[T],
    grad_h_n: &[T],
    x_packed: &[T],
    y_packed: &[T],
    batch_sizes: &[usize],
    h_0: &[T],
    w_ih: &[T],
    w_hh: &[T],
    input_size: usize,
    hidden_size: usize,
    backend: GemmBackend,
) -> Result<RnnBackwardOutput<T>> {
    let (total_tokens, batch_b) = validate_backward(
        grad_y_packed,
        grad_h_n,
        x_packed,
        y_packed,
        batch_sizes,
        h_0,
        w_ih,
        w_hh,
        input_size,
        hidden_size,
    )?;

    if total_tokens == 0 {
        return Ok(RnnBackwardOutput {
            dx_packed: Vec::new(),
            dh_0: Vec::new(),
            dw_ih: vec![T::zero_val(); hidden_size * input_size],
            dw_hh: vec![T::zero_val(); hidden_size * hidden_size],
            db_ih: vec![T::zero_val(); hidden_size],
            db_hh: vec![T::zero_val(); hidden_size],
        });
    }

    let t_max = batch_sizes.len();
    let mut offsets = Vec::with_capacity(t_max);
    let mut acc = 0usize;
    for &bt in batch_sizes {
        offsets.push(acc);
        acc += bt;
    }

    let mut dh_next = grad_h_n.to_vec();
    let mut dh_prev_buf = vec![T::zero_val(); batch_b * hidden_size];
    let mut d_x_proj = vec![T::zero_val(); total_tokens * hidden_size];
    let mut h_prev_all = vec![T::zero_val(); total_tokens * hidden_size];
    let mut db_total = vec![T::zero_val(); hidden_size];
    let one = T::one_val();

    for t in (0..t_max).rev() {
        let bt = batch_sizes[t];
        let off = offsets[t];
        let count = bt * hidden_size;

        let y_t = &y_packed[off * hidden_size..(off + bt) * hidden_size];
        let gy_t = &grad_y_packed[off * hidden_size..(off + bt) * hidden_size];
        let dz_t = &mut d_x_proj[off * hidden_size..(off + bt) * hidden_size];

        for (((dz_row, y_row), gy_row), dh_row) in dz_t
            .chunks_exact_mut(hidden_size)
            .zip(y_t.chunks_exact(hidden_size))
            .zip(gy_t.chunks_exact(hidden_size))
            .zip(dh_next.chunks_exact(hidden_size))
        {
            for ((((dz, &h_val), &gy), &dh), db) in dz_row
                .iter_mut()
                .zip(y_row)
                .zip(gy_row)
                .zip(dh_row)
                .zip(db_total.iter_mut())
            {
                *dz = (gy + dh) * (one - h_val * h_val);
                *db += *dz;
            }
        }

        let h_prev_t = if t == 0 {
            &h_0[..count]
        } else {
            let prev_off = offsets[t - 1];
            &y_packed[prev_off * hidden_size..(prev_off + bt) * hidden_size]
        };
        h_prev_all[off * hidden_size..(off + bt) * hidden_size].copy_from_slice(h_prev_t);

        let allow_par = bt * hidden_size * hidden_size >= 4_194_304;
        gemm_rm(
            backend,
            bt,
            hidden_size,
            hidden_size,
            dz_t,
            false,
            w_hh,
            false,
            &mut dh_prev_buf[..count],
            false,
            allow_par,
        )?;
        dh_next[..count].copy_from_slice(&dh_prev_buf[..count]);
    }

    // Three large GEMMs outside the time loop
    let mut dw_hh = vec![T::zero_val(); hidden_size * hidden_size];
    gemm_rm(
        backend,
        hidden_size,
        total_tokens,
        hidden_size,
        &d_x_proj,
        true,
        &h_prev_all,
        false,
        &mut dw_hh,
        false,
        true,
    )?;

    let mut dx_packed = vec![T::zero_val(); total_tokens * input_size];
    gemm_rm(
        backend,
        total_tokens,
        hidden_size,
        input_size,
        &d_x_proj,
        false,
        w_ih,
        false,
        &mut dx_packed,
        false,
        true,
    )?;

    let mut dw_ih = vec![T::zero_val(); hidden_size * input_size];
    gemm_rm(
        backend,
        hidden_size,
        total_tokens,
        input_size,
        &d_x_proj,
        true,
        x_packed,
        false,
        &mut dw_ih,
        false,
        true,
    )?;

    let db_hh = db_total.clone();
    Ok(RnnBackwardOutput {
        dx_packed,
        dh_0: dh_next,
        dw_ih,
        dw_hh,
        db_ih: db_total,
        db_hh,
    })
}

/// How concatenated ("jagged") sequences map to the packed layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaggedLayout {
    /// `order[r]` is the input sequence in packed row `r`: longest first, ties in input order.
    pub order: Vec<usize>,
    /// Number of sequences still running at each step.
    pub batch_sizes: Vec<usize>,
    /// Packed position of every input token.
    pub token_to_packed: Vec<usize>,
}

/// Plan the packed layout for sequences of the given lengths.
pub fn jagged_layout(lengths: &[usize]) -> Result<JaggedLayout> {
    if let Some(s) = lengths.iter().position(|&len| len == 0) {
        return Err(AlRustError::InvalidArgument(format!(
            "every sequence needs at least one token, but lengths[{s}] is 0"
        )));
    }
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&s| std::cmp::Reverse(lengths[s]));
    let mut batch_sizes = vec![0usize; order.first().map_or(0, |&s| lengths[s])];
    let mut rows = order.len();
    for (t, size) in batch_sizes.iter_mut().enumerate() {
        while lengths[order[rows - 1]] <= t {
            rows -= 1;
        }
        *size = rows;
    }

    let mut rank = vec![0usize; order.len()];
    for (row, &s) in order.iter().enumerate() {
        rank[s] = row;
    }
    let mut step_start = Vec::with_capacity(batch_sizes.len());
    let mut total = 0usize;
    for &bt in &batch_sizes {
        step_start.push(total);
        total += bt;
    }
    let mut token_to_packed = Vec::with_capacity(total);
    for (s, &len) in lengths.iter().enumerate() {
        token_to_packed.extend(step_start[..len].iter().map(|start| start + rank[s]));
    }
    Ok(JaggedLayout {
        order,
        batch_sizes,
        token_to_packed,
    })
}

/// Forward pass over concatenated sequences, without padding and without a packed input.
///
/// - `values`: `[sum(lengths), input_size]`, the sequences one after another
/// - `h_0` (optional) and `h_n`: `[lengths.len(), hidden_size]` in input order
/// - `y`: `[sum(lengths), hidden_size]` in the layout of `values`
#[allow(clippy::too_many_arguments)]
pub fn jagged_tanh_rnn_forward_into<T: KernelFloat>(
    values: &[T],
    lengths: &[usize],
    h_0: Option<&[T]>,
    w_ih: &[T],
    w_hh: &[T],
    b_ih: Option<&[T]>,
    b_hh: Option<&[T]>,
    input_size: usize,
    hidden_size: usize,
    backend: GemmBackend,
    y: &mut [T],
    h_n: &mut [T],
) -> Result<()> {
    if input_size == 0 || hidden_size == 0 {
        return Err(AlRustError::InvalidShape(
            "input_size and hidden_size must be > 0".to_string(),
        ));
    }
    let layout = jagged_layout(lengths)?;
    let tokens = layout.token_to_packed.len();
    let state = lengths.len() * hidden_size;
    if values.len() != tokens * input_size
        || y.len() != tokens * hidden_size
        || h_n.len() != state
        || h_0.is_some_and(|h| h.len() != state)
    {
        return Err(AlRustError::InvalidShape(format!(
            "values, h_0, y and h_n must match {} sequences with {tokens} tokens in total",
            lengths.len()
        )));
    }

    let (i, h) = (input_size, hidden_size);
    let mut x_packed = vec![T::zero_val(); tokens * i];
    for (src, &at) in values.chunks_exact(i).zip(&layout.token_to_packed) {
        x_packed[at * i..][..i].copy_from_slice(src);
    }
    let mut h_0_packed = vec![T::zero_val(); state];
    if let Some(h_0) = h_0 {
        for (dst, &s) in h_0_packed.chunks_exact_mut(h).zip(&layout.order) {
            dst.copy_from_slice(&h_0[s * h..][..h]);
        }
    }
    let mut y_packed = vec![T::zero_val(); tokens * h];
    let mut h_n_packed = vec![T::zero_val(); state];
    packed_tanh_rnn_forward_into(
        &x_packed,
        &layout.batch_sizes,
        &h_0_packed,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        i,
        h,
        backend,
        &mut y_packed,
        &mut h_n_packed,
    )?;
    for (dst, &at) in y.chunks_exact_mut(h).zip(&layout.token_to_packed) {
        dst.copy_from_slice(&y_packed[at * h..][..h]);
    }
    for (src, &s) in h_n_packed.chunks_exact(h).zip(&layout.order) {
        h_n[s * h..][..h].copy_from_slice(src);
    }
    Ok(())
}
