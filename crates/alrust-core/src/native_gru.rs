// SPDX-License-Identifier: MIT OR Apache-2.0
//! AVX2+FMA `f32` engine for the packed one-layer GRU. Same plan as [`crate::native_lstm`]: each
//! thread runs its sequences through all steps and projects their inputs a window at a time.
//!
//! The reset gate scales `W_hn h + b_hn` before it meets the input, so the projections of `x` and
//! `h` stay separate, and so do their gradients.

use crate::activations::{gru_row_f32, gru_row_grad_f32};
use crate::gru::{GruGradsMut, GruInput, GruTape};
use crate::native::{
    PackedB, add_to, for_each_task, mul_packed, mul_transposed_add, mul_unpacked, split_rows,
    split_steps, threads_for, weight_grads,
};
use crate::native_lstm::{UNPACKED_MAX_TOKENS, WINDOW, step_offsets};

/// Forward pass. Shapes are validated by the caller; there is at least one token.
/// `tape` receives `r, z, n, W_hn h + b_hn` (`[tokens, 4h]`).
pub(crate) fn forward(
    p: &GruInput<'_, f32>,
    bias: (&[f32], &[f32]),
    y: &mut [f32],
    h_n: &mut [f32],
    tape: Option<&mut [f32]>,
) {
    let (i, h) = (p.input_size, p.hidden_size);
    let (sizes, tokens) = (p.batch_sizes, p.x.len() / i);
    let packed = (tokens > UNPACKED_MAX_TOKENS).then(|| {
        (
            PackedB::from_transposed(i, 3 * h, p.w_ih),
            PackedB::from_transposed(h, 3 * h, p.w_hh),
        )
    });
    let (w_ih, w_hh) = packed.as_ref().map(|(a, b)| (a, b)).unzip();
    // `z = a * w^T`
    let project = |a: &[f32], k: usize, w: &[f32], packed: Option<&PackedB>, z: &mut [f32]| {
        if let Some(w) = packed {
            mul_packed(a.len() / k, a, w, z, false);
        } else {
            z.fill(0.0);
            mul_transposed_add(a.len() / k, a, w, k, z);
        }
    };

    let parts = threads_for(tokens.saturating_mul(3 * h).saturating_mul(i + h));
    let ranges = split_rows(sizes, tokens, parts);
    let offsets = step_offsets(sizes);
    let mut gates = tape.map(|g| split_steps(g, sizes, &ranges, 4 * h).into_iter());
    let mut h_rest = h_n;
    let mut tasks = Vec::with_capacity(ranges.len());
    for (&(start, end), ys) in ranges.iter().zip(split_steps(y, sizes, &ranges, h)) {
        let (h_part, rest) = h_rest.split_at_mut((end - start) * h);
        h_rest = rest;
        let gates = gates.as_mut().and_then(Iterator::next);
        tasks.push((start, ys, h_part, gates));
    }

    for_each_task(tasks, |(start, mut ys, h_n, mut gates)| {
        let rows: Vec<usize> = ys.iter().map(|y_t| y_t.len() / h).collect();
        let (mut zx, mut zh, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        let mut prev: &[f32] = &p.h_0[start * h..][..rows[0] * h];
        let (mut window_end, mut at) = (0, 0);
        for (t, y_t) in ys.iter_mut().enumerate() {
            let len = rows[t];
            if t == window_end {
                inputs.clear();
                while window_end < rows.len()
                    && (inputs.is_empty() || inputs.len() / i + rows[window_end] <= WINDOW)
                {
                    let first = (offsets[window_end] + start) * i;
                    inputs.extend_from_slice(&p.x[first..][..rows[window_end] * i]);
                    window_end += 1;
                }
                zx.resize(inputs.len() / i * 3 * h, 0.0);
                project(&inputs, i, p.w_ih, w_ih, &mut zx);
                at = 0;
            }
            let zx_t = &mut zx[at * 3 * h..][..len * 3 * h];
            at += len;
            zh.resize(len * 3 * h, 0.0);
            project(&prev[..len * h], h, p.w_hh, w_hh, &mut zh);
            for (((zx_row, zh_row), prev_row), y_row) in zx_t
                .chunks_exact_mut(3 * h)
                .zip(zh.chunks_exact_mut(3 * h))
                .zip(prev.chunks_exact(h))
                .zip(y_t.chunks_exact_mut(h))
            {
                gru_row_f32(zx_row, zh_row, bias, prev_row, y_row);
            }
            if let Some(gates) = &mut gates {
                for (r, out) in gates[t].chunks_exact_mut(4 * h).enumerate() {
                    out[..3 * h].copy_from_slice(&zx_t[r * 3 * h..][..3 * h]);
                    out[3 * h..].copy_from_slice(&zh[(r * 3 + 2) * h..][..h]);
                }
            }
            prev = y_t;
        }
        // Later steps hold fewer rows, so writing them in order leaves each row's last state.
        for y_t in &ys {
            h_n[..y_t.len()].copy_from_slice(y_t);
        }
    });
}

/// Backward pass. Shapes are validated by the caller; there is at least one token.
pub(crate) fn backward(
    p: &GruInput<'_, f32>,
    tape: &GruTape<'_, f32>,
    grad_y: &[f32],
    grad_h_n: &[f32],
    grads: GruGradsMut<'_, f32>,
) {
    let (i, h) = (p.input_size, p.hidden_size);
    let (sizes, tokens) = (p.batch_sizes, p.x.len() / i);
    let offsets = step_offsets(sizes);
    let pack = tokens > UNPACKED_MAX_TOKENS;

    // 1. Through time
    let mut dzx = vec![0.0f32; tokens * 3 * h];
    let mut dzh = vec![0.0f32; tokens * 3 * h];
    let mut dh = grad_h_n.to_vec();
    {
        let need_dh_0 = grads.dh_0.is_some();
        let w_hh = (pack && (sizes.len() > 1 || need_dh_0))
            .then(|| PackedB::from_rows(3 * h, h, |r| &p.w_hh[r * h..][..h]));
        let parts = threads_for(tokens.saturating_mul(3 * h).saturating_mul(h));
        let ranges = split_rows(sizes, tokens, parts);
        let xs = split_steps(&mut dzx, sizes, &ranges, 3 * h);
        let hs = split_steps(&mut dzh, sizes, &ranges, 3 * h);
        let mut dh_rest = dh.as_mut_slice();
        let mut tasks = Vec::with_capacity(ranges.len());
        for ((&(start, end), xs), hs) in ranges.iter().zip(xs).zip(hs) {
            let (dh_part, rest) = dh_rest.split_at_mut((end - start) * h);
            dh_rest = rest;
            tasks.push((start, xs, hs, dh_part));
        }
        for_each_task(tasks, |(start, mut xs, mut hs, dh)| {
            for (t, (dzx_t, dzh_t)) in xs.iter_mut().zip(&mut hs).enumerate().rev() {
                let rows = dzx_t.len() / (3 * h);
                for (r, (dzx_row, dzh_row)) in dzx_t
                    .chunks_exact_mut(3 * h)
                    .zip(dzh_t.chunks_exact_mut(3 * h))
                    .enumerate()
                {
                    let token = offsets[t] + start + r;
                    let prev = if t == 0 {
                        &p.h_0[(start + r) * h..][..h]
                    } else {
                        &tape.y[(offsets[t - 1] + start + r) * h..][..h]
                    };
                    gru_row_grad_f32(
                        &tape.gates[token * 4 * h..][..4 * h],
                        prev,
                        &grad_y[token * h..][..h],
                        &mut dh[r * h..][..h],
                        dzx_row,
                        dzh_row,
                    );
                }
                if t > 0 || need_dh_0 {
                    let dh = &mut dh[..rows * h];
                    match &w_hh {
                        Some(w) => mul_packed(rows, dzh_t, w, dh, true),
                        None => mul_unpacked(rows, dzh_t, 3 * h, p.w_hh, h, dh, true),
                    }
                }
            }
        });
    }
    if let Some(out) = grads.dh_0 {
        out.copy_from_slice(&dh);
    }

    // 2. Input gradient
    if let Some(out) = grads.dx {
        let w_ih = pack.then(|| PackedB::from_rows(3 * h, i, |r| &p.w_ih[r * i..][..i]));
        let rows = tokens.div_ceil(threads_for(tokens.saturating_mul(3 * h).saturating_mul(i)));
        let tasks = dzx.chunks(rows * 3 * h).zip(out.chunks_mut(rows * i));
        for_each_task(tasks.collect(), |(dz, out)| match &w_ih {
            Some(w) => mul_packed(dz.len() / (3 * h), dz, w, out, false),
            None => mul_unpacked(dz.len() / (3 * h), dz, 3 * h, p.w_ih, i, out, false),
        });
    }
    // 3. Weight gradients
    let (y, h_0) = (tape.y, p.h_0);
    for (dz, dw_ih, dw_hh) in [(&dzx, grads.dw_ih, None), (&dzh, None, grads.dw_hh)] {
        weight_grads(
            dz,
            3 * h,
            p.x,
            i,
            y,
            h,
            h_0,
            sizes,
            &offsets,
            true,
            dw_ih,
            dw_hh,
        );
    }
    for (db, dz) in [(grads.db_ih, &dzx), (grads.db_hh, &dzh)] {
        if let Some(db) = db {
            db.fill(0.0);
            for row in dz.chunks_exact(3 * h) {
                add_to(db, row);
            }
        }
    }
}
