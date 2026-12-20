// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed one-layer LSTM, forward and backward.
//!
//! Weights use PyTorch's layout: `w_ih` is `[4H, I]`, `w_hh` is `[4H, H]` and both biases `[4H]`,
//! with the gates in the order input, forget, cell, output. `f32` runs on the AVX2 engine where
//! the CPU has one; everything else uses the portable kernels below.

use crate::activations::{lstm_row_grad_scalar, lstm_row_scalar};
use crate::error::{AlRustError, Result};
use crate::gemm::{GEMM_PAR_THRESHOLD, GemmBackend, KernelFloat, gemm_rm};
use crate::rnn::validate_batch_sizes;

/// Inputs and weights of one call. `batch_sizes` is non-increasing, as in a `PackedSequence`.
#[derive(Debug, Clone, Copy)]
pub struct LstmInput<'a, T> {
    pub x: &'a [T], // [total_tokens, I]
    pub batch_sizes: &'a [usize],
    pub h_0: &'a [T],  // [B, H]
    pub c_0: &'a [T],  // [B, H]
    pub w_ih: &'a [T], // [4H, I]
    pub w_hh: &'a [T], // [4H, H]
    pub b_ih: Option<&'a [T]>,
    pub b_hh: Option<&'a [T]>,
    pub input_size: usize,
    pub hidden_size: usize,
}

/// What the backward pass needs from the forward pass.
#[derive(Debug, Clone, Copy)]
pub struct LstmTape<'a, T> {
    pub y: &'a [T],     // [total_tokens, H]
    pub gates: &'a [T], // [total_tokens, 4H]
    pub cells: &'a [T], // [total_tokens, H]
}

/// Gradients to compute; `None` skips that output.
#[derive(Debug)]
pub struct LstmGradsMut<'a, T> {
    pub dx: Option<&'a mut [T]>,
    pub dh_0: Option<&'a mut [T]>,
    pub dc_0: Option<&'a mut [T]>,
    pub dw_ih: Option<&'a mut [T]>,
    pub dw_hh: Option<&'a mut [T]>,
    pub db: Option<&'a mut [T]>, // [4H], the same for both biases
}

pub(crate) fn check(name: &str, got: usize, expected: usize) -> Result<()> {
    if got == expected {
        return Ok(());
    }
    Err(AlRustError::InvalidShape(format!(
        "{name} holds {got} values, expected {expected}"
    )))
}

impl<T: KernelFloat> LstmInput<'_, T> {
    /// Check every shape. Returns `(total_tokens, batch)`.
    fn validate(&self) -> Result<(usize, usize)> {
        let (i, h) = (self.input_size, self.hidden_size);
        if i == 0 || h == 0 {
            return Err(AlRustError::InvalidShape(
                "input_size and hidden_size must be > 0".to_string(),
            ));
        }
        let (tokens, batch) = (self.x.len() / i, self.h_0.len() / h);
        check("x", self.x.len(), tokens * i)?;
        check("h_0", self.h_0.len(), batch * h)?;
        check("c_0", self.c_0.len(), batch * h)?;
        check("w_ih", self.w_ih.len(), 4 * h * i)?;
        check("w_hh", self.w_hh.len(), 4 * h * h)?;
        for (name, bias) in [("b_ih", self.b_ih), ("b_hh", self.b_hh)] {
            check(name, bias.map_or(4 * h, <[T]>::len), 4 * h)?;
        }
        validate_batch_sizes(self.batch_sizes, tokens, batch)?;
        Ok((tokens, batch))
    }

    fn bias(&self) -> Vec<T> {
        let mut sum = vec![T::zero_val(); 4 * self.hidden_size];
        for bias in [self.b_ih, self.b_hh].into_iter().flatten() {
            for (s, &b) in sum.iter_mut().zip(bias) {
                *s += b;
            }
        }
        sum
    }
}

/// True if a call of this size can reach Rayon.
pub fn lstm_may_parallelize<T: KernelFloat>(
    total_tokens: usize,
    input_size: usize,
    hidden_size: usize,
) -> bool {
    // The same work as an RNN with four times as many outputs.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::rnn::native_slice::<T>(&[]).is_some() {
        let tokens = total_tokens.saturating_mul(4);
        #[cfg(feature = "rayon")]
        if crate::native_split::may_split(
            tokens
                .saturating_mul(hidden_size)
                .saturating_mul(input_size.saturating_add(hidden_size)),
        ) {
            return true;
        }
        return crate::native::may_parallelize(tokens, input_size, hidden_size);
    }
    total_tokens
        .saturating_mul(4 * hidden_size)
        .saturating_mul(input_size.max(hidden_size))
        >= GEMM_PAR_THRESHOLD
}

/// Forward pass. Writes `y` (`[total_tokens, H]`), `h_n` and `c_n` (`[B, H]`) and, if a backward
/// pass will follow, the `gates` and `cells` of [`LstmTape`].
pub fn packed_lstm_forward_into<T: KernelFloat>(
    input: &LstmInput<'_, T>,
    y: &mut [T],
    h_n: &mut [T],
    c_n: &mut [T],
    mut tape: Option<(&mut [T], &mut [T])>,
) -> Result<()> {
    let (tokens, batch) = input.validate()?;
    let h = input.hidden_size;
    check("y", y.len(), tokens * h)?;
    check("h_n", h_n.len(), batch * h)?;
    check("c_n", c_n.len(), batch * h)?;
    if let Some((gates, cells)) = &tape {
        check("gates", gates.len(), tokens * 4 * h)?;
        check("cells", cells.len(), tokens * h)?;
    }
    if tokens == 0 {
        return Ok(());
    }
    let bias = input.bias();

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        use crate::rnn::{native_slice, native_slice_mut};
        if let (Some(p), Some(bias)) = (native_input(input), native_slice(&bias)) {
            let expect = "T is f32 here";
            crate::native_lstm::forward(
                &p,
                bias,
                native_slice_mut(y).expect(expect),
                native_slice_mut(h_n).expect(expect),
                native_slice_mut(c_n).expect(expect),
                tape.map(|(gates, cells)| {
                    (
                        native_slice_mut(gates).expect(expect),
                        native_slice_mut(cells).expect(expect),
                    )
                }),
            );
            return Ok(());
        }
    }

    h_n.copy_from_slice(input.h_0);
    c_n.copy_from_slice(input.c_0);
    let mut z = vec![T::zero_val(); tokens * 4 * h];
    gemm_rm(
        GemmBackend::Faer,
        tokens,
        input.input_size,
        4 * h,
        input.x,
        false,
        input.w_ih,
        true,
        &mut z,
        false,
        true,
    )?;
    let mut offset = 0;
    for &bt in input.batch_sizes {
        let z_t = &mut z[offset * 4 * h..][..bt * 4 * h];
        gemm_rm(
            GemmBackend::Faer,
            bt,
            h,
            4 * h,
            h_n,
            false,
            input.w_hh,
            true,
            z_t,
            true,
            true,
        )?;
        let y_t = &mut y[offset * h..][..bt * h];
        for ((z_row, c_row), y_row) in z_t
            .chunks_exact_mut(4 * h)
            .zip(c_n.chunks_exact_mut(h))
            .zip(y_t.chunks_exact_mut(h))
        {
            lstm_row_scalar(z_row, &bias, c_row, y_row, 0);
        }
        h_n[..bt * h].copy_from_slice(y_t);
        if let Some((gates, cells)) = &mut tape {
            gates[offset * 4 * h..][..bt * 4 * h].copy_from_slice(z_t);
            cells[offset * h..][..bt * h].copy_from_slice(&c_n[..bt * h]);
        }
        offset += bt;
    }
    Ok(())
}

/// Backward pass, computing only the requested gradients.
pub fn packed_lstm_backward_into<T: KernelFloat>(
    input: &LstmInput<'_, T>,
    tape: &LstmTape<'_, T>,
    grad_y: &[T],
    grad_h_n: &[T],
    grad_c_n: &[T],
    mut grads: LstmGradsMut<'_, T>,
) -> Result<()> {
    let (tokens, batch) = input.validate()?;
    let (i, h) = (input.input_size, input.hidden_size);
    check("y", tape.y.len(), tokens * h)?;
    check("gates", tape.gates.len(), tokens * 4 * h)?;
    check("cells", tape.cells.len(), tokens * h)?;
    check("grad_y", grad_y.len(), tokens * h)?;
    check("grad_h_n", grad_h_n.len(), batch * h)?;
    check("grad_c_n", grad_c_n.len(), batch * h)?;
    for (name, grad, len) in [
        ("dx", &grads.dx, tokens * i),
        ("dh_0", &grads.dh_0, batch * h),
        ("dc_0", &grads.dc_0, batch * h),
        ("dw_ih", &grads.dw_ih, 4 * h * i),
        ("dw_hh", &grads.dw_hh, 4 * h * h),
        ("db", &grads.db, 4 * h),
    ] {
        check(name, grad.as_ref().map_or(len, |g| g.len()), len)?;
    }
    if tokens == 0 {
        for grad in [&mut grads.dw_ih, &mut grads.dw_hh, &mut grads.db]
            .into_iter()
            .flatten()
        {
            grad.fill(T::zero_val());
        }
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        use crate::rnn::{native_slice, native_slice_mut};
        if let Some(p) = native_input(input) {
            let get = |s| native_slice(s).expect("T is f32 here");
            let tape = LstmTape {
                y: get(tape.y),
                gates: get(tape.gates),
                cells: get(tape.cells),
            };
            let grads = LstmGradsMut {
                dx: grads.dx.and_then(native_slice_mut),
                dh_0: grads.dh_0.and_then(native_slice_mut),
                dc_0: grads.dc_0.and_then(native_slice_mut),
                dw_ih: grads.dw_ih.and_then(native_slice_mut),
                dw_hh: grads.dw_hh.and_then(native_slice_mut),
                db: grads.db.and_then(native_slice_mut),
            };
            let (gy, gh, gc) = (get(grad_y), get(grad_h_n), get(grad_c_n));
            crate::native_lstm::backward(&p, &tape, gy, gh, gc, grads);
            return Ok(());
        }
    }

    let mut dz = vec![T::zero_val(); tokens * 4 * h];
    let mut h_prev = vec![T::zero_val(); tokens * h];
    let (mut dh, mut dc) = (grad_h_n.to_vec(), grad_c_n.to_vec());
    let mut end = tokens;
    for (t, &bt) in input.batch_sizes.iter().enumerate().rev() {
        let at = end - bt;
        let before = at - if t == 0 { 0 } else { input.batch_sizes[t - 1] };
        let (c_prev, h_before) = if t == 0 {
            (input.c_0, input.h_0)
        } else {
            (&tape.cells[before * h..], &tape.y[before * h..])
        };
        h_prev[at * h..end * h].copy_from_slice(&h_before[..bt * h]);
        let dz_t = &mut dz[at * 4 * h..end * 4 * h];
        for (r, dz_row) in dz_t.chunks_exact_mut(4 * h).enumerate() {
            lstm_row_grad_scalar(
                &tape.gates[(at + r) * 4 * h..][..4 * h],
                &tape.cells[(at + r) * h..][..h],
                &c_prev[r * h..][..h],
                &grad_y[(at + r) * h..][..h],
                &dh[r * h..][..h],
                &mut dc[r * h..][..h],
                dz_row,
                0,
            );
        }
        let faer = GemmBackend::Faer;
        gemm_rm(
            faer,
            bt,
            4 * h,
            h,
            dz_t,
            false,
            input.w_hh,
            false,
            &mut dh,
            false,
            true,
        )?;
        end = at;
    }

    for (out, value) in [(grads.dh_0, &dh), (grads.dc_0, &dc)] {
        if let Some(out) = out {
            out.copy_from_slice(value);
        }
    }
    let faer = GemmBackend::Faer;
    if let Some(dx) = grads.dx {
        gemm_rm(
            faer,
            tokens,
            4 * h,
            i,
            &dz,
            false,
            input.w_ih,
            false,
            dx,
            false,
            true,
        )?;
    }
    if let Some(dw) = grads.dw_ih {
        gemm_rm(
            faer,
            4 * h,
            tokens,
            i,
            &dz,
            true,
            input.x,
            false,
            dw,
            false,
            true,
        )?;
    }
    if let Some(dw) = grads.dw_hh {
        gemm_rm(
            faer,
            4 * h,
            tokens,
            h,
            &dz,
            true,
            &h_prev,
            false,
            dw,
            false,
            true,
        )?;
    }
    if let Some(db) = grads.db {
        db.fill(T::zero_val());
        for row in dz.chunks_exact(4 * h) {
            for (d, &v) in db.iter_mut().zip(row) {
                *d += v;
            }
        }
    }
    Ok(())
}

/// The input as `f32`, if `T` is `f32` and the AVX2 engine can run here.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn native_input<'a, T: KernelFloat>(p: &LstmInput<'a, T>) -> Option<LstmInput<'a, f32>> {
    use crate::rnn::native_slice;
    Some(LstmInput {
        x: native_slice(p.x)?,
        batch_sizes: p.batch_sizes,
        h_0: native_slice(p.h_0)?,
        c_0: native_slice(p.c_0)?,
        w_ih: native_slice(p.w_ih)?,
        w_hh: native_slice(p.w_hh)?,
        b_ih: p.b_ih.and_then(native_slice),
        b_hh: p.b_hh.and_then(native_slice),
        input_size: p.input_size,
        hidden_size: p.hidden_size,
    })
}
