// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed one-layer GRU, forward and backward.
//!
//! Weights use PyTorch's layout: `w_ih` is `[3H, I]`, `w_hh` is `[3H, H]` and both biases `[3H]`,
//! with the gates in the order reset, update, new. `f32` runs on the AVX2 engine where the CPU has
//! one; everything else uses the portable kernels below.

use crate::activations::{gru_row_grad_scalar, gru_row_scalar};
use crate::error::{AlRustError, Result};
use crate::gemm::{GemmBackend, KernelFloat, gemm_rm};
use crate::lstm::check;
use crate::rnn::validate_batch_sizes;

const FAER: GemmBackend = GemmBackend::Faer;

/// Inputs and weights of one call. `batch_sizes` is non-increasing, as in a `PackedSequence`.
#[derive(Debug, Clone, Copy)]
pub struct GruInput<'a, T> {
    pub x: &'a [T], // [total_tokens, I]
    pub batch_sizes: &'a [usize],
    pub h_0: &'a [T],  // [B, H]
    pub w_ih: &'a [T], // [3H, I]
    pub w_hh: &'a [T], // [3H, H]
    pub b_ih: Option<&'a [T]>,
    pub b_hh: Option<&'a [T]>,
    pub input_size: usize,
    pub hidden_size: usize,
}

/// What the backward pass needs from the forward pass.
#[derive(Debug, Clone, Copy)]
pub struct GruTape<'a, T> {
    pub y: &'a [T],     // [total_tokens, H]
    pub gates: &'a [T], // [total_tokens, 4H]: r, z, n, W_hn h + b_hn
}

/// Gradients to compute; `None` skips that output.
#[derive(Debug)]
pub struct GruGradsMut<'a, T> {
    pub dx: Option<&'a mut [T]>,
    pub dh_0: Option<&'a mut [T]>,
    pub dw_ih: Option<&'a mut [T]>,
    pub dw_hh: Option<&'a mut [T]>,
    pub db_ih: Option<&'a mut [T]>,
    pub db_hh: Option<&'a mut [T]>,
}

impl<T: KernelFloat> GruInput<'_, T> {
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
        check("w_ih", self.w_ih.len(), 3 * h * i)?;
        check("w_hh", self.w_hh.len(), 3 * h * h)?;
        for (name, bias) in [("b_ih", self.b_ih), ("b_hh", self.b_hh)] {
            check(name, bias.map_or(3 * h, <[T]>::len), 3 * h)?;
        }
        validate_batch_sizes(self.batch_sizes, tokens, batch)?;
        Ok((tokens, batch))
    }
}

/// Forward pass. Writes `y` (`[total_tokens, H]`), `h_n` (`[B, H]`) and, if a backward pass will
/// follow, the `gates` of [`GruTape`].
pub fn packed_gru_forward_into<T: KernelFloat>(
    input: &GruInput<'_, T>,
    y: &mut [T],
    h_n: &mut [T],
    mut tape: Option<&mut [T]>,
) -> Result<()> {
    let (tokens, batch) = input.validate()?;
    let (i, h) = (input.input_size, input.hidden_size);
    check("y", y.len(), tokens * h)?;
    check("h_n", h_n.len(), batch * h)?;
    if let Some(gates) = &tape {
        check("gates", gates.len(), tokens * 4 * h)?;
    }
    if tokens == 0 {
        return Ok(());
    }
    let zeros = vec![T::zero_val(); 3 * h];
    let bias = (input.b_ih.unwrap_or(&zeros), input.b_hh.unwrap_or(&zeros));

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        use crate::rnn::{native_slice, native_slice_mut};
        if let (Some(p), Some(b_ih), Some(b_hh)) = (
            native_input(input),
            native_slice(bias.0),
            native_slice(bias.1),
        ) {
            let expect = "T is f32 here";
            crate::native_gru::forward(
                &p,
                (b_ih, b_hh),
                native_slice_mut(y).expect(expect),
                native_slice_mut(h_n).expect(expect),
                tape.map(|gates| native_slice_mut(gates).expect(expect)),
            );
            return Ok(());
        }
    }

    h_n.copy_from_slice(input.h_0);
    let mut zx = vec![T::zero_val(); tokens * 3 * h];
    let mut zh = vec![T::zero_val(); batch * 3 * h];
    gemm_rm(
        FAER,
        tokens,
        i,
        3 * h,
        input.x,
        false,
        input.w_ih,
        true,
        &mut zx,
        false,
        true,
    )?;
    let mut offset = 0;
    for &bt in input.batch_sizes {
        let zx_t = &mut zx[offset * 3 * h..][..bt * 3 * h];
        let zh_t = &mut zh[..bt * 3 * h];
        gemm_rm(
            FAER,
            bt,
            h,
            3 * h,
            h_n,
            false,
            input.w_hh,
            true,
            zh_t,
            false,
            true,
        )?;
        let y_t = &mut y[offset * h..][..bt * h];
        for r in 0..bt {
            let (zx_row, zh_row) = (
                &mut zx_t[r * 3 * h..][..3 * h],
                &mut zh_t[r * 3 * h..][..3 * h],
            );
            let y_row = &mut y_t[r * h..][..h];
            gru_row_scalar(zx_row, zh_row, bias, &h_n[r * h..][..h], y_row, 0);
            if let Some(gates) = &mut tape {
                let out = &mut gates[(offset + r) * 4 * h..][..4 * h];
                out[..3 * h].copy_from_slice(zx_row);
                out[3 * h..].copy_from_slice(&zh_row[2 * h..]);
            }
        }
        h_n[..bt * h].copy_from_slice(y_t);
        offset += bt;
    }
    Ok(())
}

/// Backward pass, computing only the requested gradients.
pub fn packed_gru_backward_into<T: KernelFloat>(
    input: &GruInput<'_, T>,
    tape: &GruTape<'_, T>,
    grad_y: &[T],
    grad_h_n: &[T],
    mut grads: GruGradsMut<'_, T>,
) -> Result<()> {
    let (tokens, batch) = input.validate()?;
    let (i, h) = (input.input_size, input.hidden_size);
    check("y", tape.y.len(), tokens * h)?;
    check("gates", tape.gates.len(), tokens * 4 * h)?;
    check("grad_y", grad_y.len(), tokens * h)?;
    check("grad_h_n", grad_h_n.len(), batch * h)?;
    for (name, grad, len) in [
        ("dx", &grads.dx, tokens * i),
        ("dh_0", &grads.dh_0, batch * h),
        ("dw_ih", &grads.dw_ih, 3 * h * i),
        ("dw_hh", &grads.dw_hh, 3 * h * h),
        ("db_ih", &grads.db_ih, 3 * h),
        ("db_hh", &grads.db_hh, 3 * h),
    ] {
        check(name, grad.as_ref().map_or(len, |g| g.len()), len)?;
    }
    if tokens == 0 {
        for grad in [
            &mut grads.dw_ih,
            &mut grads.dw_hh,
            &mut grads.db_ih,
            &mut grads.db_hh,
        ]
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
            let tape = GruTape {
                y: get(tape.y),
                gates: get(tape.gates),
            };
            let grads = GruGradsMut {
                dx: grads.dx.and_then(native_slice_mut),
                dh_0: grads.dh_0.and_then(native_slice_mut),
                dw_ih: grads.dw_ih.and_then(native_slice_mut),
                dw_hh: grads.dw_hh.and_then(native_slice_mut),
                db_ih: grads.db_ih.and_then(native_slice_mut),
                db_hh: grads.db_hh.and_then(native_slice_mut),
            };
            crate::native_gru::backward(&p, &tape, get(grad_y), get(grad_h_n), grads);
            return Ok(());
        }
    }

    let mut dzx = vec![T::zero_val(); tokens * 3 * h];
    let mut dzh = vec![T::zero_val(); tokens * 3 * h];
    let mut h_prev = vec![T::zero_val(); tokens * h];
    let mut dh = grad_h_n.to_vec();
    let mut end = tokens;
    for (t, &bt) in input.batch_sizes.iter().enumerate().rev() {
        let at = end - bt;
        let before = if t == 0 {
            input.h_0
        } else {
            &tape.y[(at - input.batch_sizes[t - 1]) * h..]
        };
        h_prev[at * h..end * h].copy_from_slice(&before[..bt * h]);
        for r in 0..bt {
            let token = at + r;
            gru_row_grad_scalar(
                &tape.gates[token * 4 * h..][..4 * h],
                &before[r * h..][..h],
                &grad_y[token * h..][..h],
                &mut dh[r * h..][..h],
                &mut dzx[token * 3 * h..][..3 * h],
                &mut dzh[token * 3 * h..][..3 * h],
                0,
            );
        }
        let dzh_t = &dzh[at * 3 * h..end * 3 * h];
        gemm_rm(
            FAER,
            bt,
            3 * h,
            h,
            dzh_t,
            false,
            input.w_hh,
            false,
            &mut dh,
            true,
            true,
        )?;
        end = at;
    }

    if let Some(out) = grads.dh_0 {
        out.copy_from_slice(&dh);
    }
    if let Some(dx) = grads.dx {
        gemm_rm(
            FAER,
            tokens,
            3 * h,
            i,
            &dzx,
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
            FAER,
            3 * h,
            tokens,
            i,
            &dzx,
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
            FAER,
            3 * h,
            tokens,
            h,
            &dzh,
            true,
            &h_prev,
            false,
            dw,
            false,
            true,
        )?;
    }
    for (db, dz) in [(grads.db_ih, &dzx), (grads.db_hh, &dzh)] {
        if let Some(db) = db {
            db.fill(T::zero_val());
            for row in dz.chunks_exact(3 * h) {
                for (d, &v) in db.iter_mut().zip(row) {
                    *d += v;
                }
            }
        }
    }
    Ok(())
}

/// The input as `f32`, if `T` is `f32` and the AVX2 engine can run here.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn native_input<'a, T: KernelFloat>(p: &GruInput<'a, T>) -> Option<GruInput<'a, f32>> {
    use crate::rnn::native_slice;
    Some(GruInput {
        x: native_slice(p.x)?,
        batch_sizes: p.batch_sizes,
        h_0: native_slice(p.h_0)?,
        w_ih: native_slice(p.w_ih)?,
        w_hh: native_slice(p.w_hh)?,
        b_ih: p.b_ih.and_then(native_slice),
        b_hh: p.b_hh.and_then(native_slice),
        input_size: p.input_size,
        hidden_size: p.hidden_size,
    })
}
