// SPDX-License-Identifier: MIT OR Apache-2.0
//! AVX2+FMA `f32` engine for the packed one-layer LSTM, built from the parts of [`crate::native`].
//!
//! Each thread runs its share of the batch through the whole sequence. Input projections are
//! computed for a window of steps at a time: enough rows to reuse each weight panel, few enough
//! that the projected gates are still in the L2 cache when the recurrence needs them.

use crate::activations::{lstm_row_f32, lstm_row_grad_f32};
use crate::lstm::{LstmGradsMut, LstmInput, LstmTape};
use crate::native::{
    PackedB, add_to, for_each_task, mul_packed, mul_transposed_add, mul_unpacked, split_rows,
    split_steps, threads_for, weight_grads,
};

/// Tokens projected at once by each thread.
pub(crate) const WINDOW: usize = 48;
/// Up to this many tokens, weights are used where they are instead of being packed first.
pub(crate) const UNPACKED_MAX_TOKENS: usize = 128;

/// Forward pass. Shapes are validated by the caller; there is at least one token.
/// `tape` receives the gates (`[tokens, 4h]`) and cell states (`[tokens, h]`).
pub(crate) fn forward(
    p: &LstmInput<'_, f32>,
    bias: &[f32],
    y: &mut [f32],
    h_n: &mut [f32],
    c_n: &mut [f32],
    tape: Option<(&mut [f32], &mut [f32])>,
) {
    let (i, h) = (p.input_size, p.hidden_size);
    let (sizes, tokens) = (p.batch_sizes, p.x.len() / i);
    #[cfg(feature = "rayon")]
    if tape.is_none() && crate::native_split::forward(p, bias, y, h_n, c_n) {
        return;
    }
    c_n.copy_from_slice(p.c_0);

    let packed = (tokens > UNPACKED_MAX_TOKENS).then(|| {
        (
            PackedB::from_transposed(i, 4 * h, p.w_ih),
            PackedB::from_transposed(h, 4 * h, p.w_hh),
        )
    });
    // `z = x * w_ih^T`
    let project = |x: &[f32], z: &mut [f32]| match &packed {
        Some((w_ih, _)) => mul_packed(x.len() / i, x, w_ih, z, false),
        None => {
            z.fill(0.0);
            mul_transposed_add(x.len() / i, x, p.w_ih, i, z);
        }
    };
    let parts = threads_for(tokens.saturating_mul(4 * h).saturating_mul(i + h));
    let ranges = split_rows(sizes, tokens, parts);
    let offsets = step_offsets(sizes);

    // With fewer sequences than threads, spread the projection of all tokens over the threads
    // first. Otherwise each thread projects its own sequences, window by window.
    let mut projected = Vec::new();
    if parts > ranges.len() {
        projected = vec![0.0f32; tokens * 4 * h];
        let rows = tokens.div_ceil(parts);
        let tasks = p.x.chunks(rows * i).zip(projected.chunks_mut(rows * 4 * h));
        for_each_task(tasks.collect(), |(x, z)| project(x, z));
    }
    let mut projected =
        (!projected.is_empty()).then(|| split_steps(&mut projected, sizes, &ranges, 4 * h));

    let ys = split_steps(y, sizes, &ranges, h);
    let (gates, cells) = tape.unzip();
    let mut gates = gates.map(|g| split_steps(g, sizes, &ranges, 4 * h).into_iter());
    let mut cells = cells.map(|c| split_steps(c, sizes, &ranges, h).into_iter());
    let (mut h_rest, mut c_rest) = (h_n, c_n);
    let mut tasks = Vec::with_capacity(ranges.len());
    for (&(start, end), ys) in ranges.iter().zip(ys) {
        let (h_part, rest) = h_rest.split_at_mut((end - start) * h);
        h_rest = rest;
        let (c_part, rest) = c_rest.split_at_mut((end - start) * h);
        c_rest = rest;
        let tape = gates
            .as_mut()
            .and_then(Iterator::next)
            .zip(cells.as_mut().and_then(Iterator::next));
        tasks.push((start, ys, h_part, c_part, tape));
    }
    let zs: Vec<_> = match &mut projected {
        Some(zs) => zs.drain(..).map(Some).collect(),
        None => ranges.iter().map(|_| None).collect(),
    };

    for_each_task(tasks.into_iter().zip(zs).collect(), |(task, mut zs)| {
        let (start, mut ys, h_n, c, mut tape) = task;
        let rows: Vec<usize> = ys.iter().map(|y_t| y_t.len() / h).collect();
        let whole = start == 0 && rows[0] == sizes[0];
        let (mut z, mut gathered) = (Vec::new(), Vec::new());
        let mut prev: &[f32] = &p.h_0[start * h..][..rows[0] * h];
        let (mut window_end, mut at) = (0, 0);
        for (t, y_t) in ys.iter_mut().enumerate() {
            let len = rows[t];
            let z_t = if let Some(zs) = &mut zs {
                &mut *zs[t]
            } else {
                if t == window_end {
                    let mut held = 0;
                    while window_end < rows.len()
                        && (held == 0 || held + rows[window_end] <= WINDOW)
                    {
                        held += rows[window_end];
                        window_end += 1;
                    }
                    z.resize(held * 4 * h, 0.0);
                    at = 0;
                    if whole {
                        project(&p.x[offsets[t] * i..][..held * i], &mut z);
                    } else {
                        gathered.clear();
                        for s in t..window_end {
                            let first = (offsets[s] + start) * i;
                            gathered.extend_from_slice(&p.x[first..][..rows[s] * i]);
                        }
                        project(&gathered, &mut z);
                    }
                }
                at += len;
                &mut z[(at - len) * 4 * h..][..len * 4 * h]
            };
            match &packed {
                Some((_, w_hh)) => mul_packed(len, prev, w_hh, z_t, true),
                None => mul_transposed_add(len, prev, p.w_hh, h, z_t),
            }
            for ((z_row, c_row), y_row) in z_t
                .chunks_exact_mut(4 * h)
                .zip(c.chunks_exact_mut(h))
                .zip(y_t.chunks_exact_mut(h))
            {
                lstm_row_f32(z_row, bias, c_row, y_row);
            }
            if let Some((gates, cells)) = &mut tape {
                gates[t].copy_from_slice(z_t);
                cells[t].copy_from_slice(&c[..len * h]);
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
    p: &LstmInput<'_, f32>,
    tape: &LstmTape<'_, f32>,
    grad_y: &[f32],
    grad_h_n: &[f32],
    grad_c_n: &[f32],
    grads: LstmGradsMut<'_, f32>,
) {
    let (i, h) = (p.input_size, p.hidden_size);
    let (sizes, tokens) = (p.batch_sizes, p.x.len() / i);
    let offsets = step_offsets(sizes);

    // 1. Through time
    let mut dz = vec![0.0f32; tokens * 4 * h];
    let (mut dh, mut dc) = (grad_h_n.to_vec(), grad_c_n.to_vec());
    {
        let need_dh_0 = grads.dh_0.is_some();
        let w_hh = (tokens > UNPACKED_MAX_TOKENS && (sizes.len() > 1 || need_dh_0))
            .then(|| PackedB::from_rows(4 * h, h, |r| &p.w_hh[r * h..][..h]));
        let parts = threads_for(tokens.saturating_mul(4 * h).saturating_mul(h));
        let ranges = split_rows(sizes, tokens, parts);
        let steps = split_steps(&mut dz, sizes, &ranges, 4 * h);
        let (mut dh_rest, mut dc_rest) = (dh.as_mut_slice(), dc.as_mut_slice());
        let mut tasks = Vec::with_capacity(ranges.len());
        for (&(start, end), steps) in ranges.iter().zip(steps) {
            let (dh_part, rest) = dh_rest.split_at_mut((end - start) * h);
            dh_rest = rest;
            let (dc_part, rest) = dc_rest.split_at_mut((end - start) * h);
            dc_rest = rest;
            tasks.push((start, steps, dh_part, dc_part));
        }
        for_each_task(tasks, |(start, mut steps, dh, dc)| {
            for (t, dz_t) in steps.iter_mut().enumerate().rev() {
                let rows = dz_t.len() / (4 * h);
                for (r, dz_row) in dz_t.chunks_exact_mut(4 * h).enumerate() {
                    let token = offsets[t] + start + r;
                    let c_prev = if t == 0 {
                        &p.c_0[(start + r) * h..][..h]
                    } else {
                        &tape.cells[(offsets[t - 1] + start + r) * h..][..h]
                    };
                    lstm_row_grad_f32(
                        &tape.gates[token * 4 * h..][..4 * h],
                        &tape.cells[token * h..][..h],
                        c_prev,
                        &grad_y[token * h..][..h],
                        &dh[r * h..][..h],
                        &mut dc[r * h..][..h],
                        dz_row,
                    );
                }
                if t > 0 || need_dh_0 {
                    let dh = &mut dh[..rows * h];
                    match &w_hh {
                        Some(w) => mul_packed(rows, dz_t, w, dh, false),
                        None => mul_unpacked(rows, dz_t, 4 * h, p.w_hh, h, dh, false),
                    }
                }
            }
        });
    }
    for (out, value) in [(grads.dh_0, &dh), (grads.dc_0, &dc)] {
        if let Some(out) = out {
            out.copy_from_slice(value);
        }
    }

    // 2. Input gradient, 3. weight gradients
    if let Some(out) = grads.dx {
        let w_ih = (tokens > UNPACKED_MAX_TOKENS)
            .then(|| PackedB::from_rows(4 * h, i, |r| &p.w_ih[r * i..][..i]));
        let parts = threads_for(tokens.saturating_mul(4 * h).saturating_mul(i));
        let rows = tokens.div_ceil(parts);
        let tasks = dz.chunks(rows * 4 * h).zip(out.chunks_mut(rows * i));
        for_each_task(tasks.collect(), |(dz, out)| match &w_ih {
            Some(w) => mul_packed(dz.len() / (4 * h), dz, w, out, false),
            None => mul_unpacked(dz.len() / (4 * h), dz, 4 * h, p.w_ih, i, out, false),
        });
    }
    weight_grads(
        &dz,
        4 * h,
        p.x,
        i,
        tape.y,
        h,
        p.h_0,
        sizes,
        &offsets,
        true,
        grads.dw_ih,
        grads.dw_hh,
    );
    if let Some(out) = grads.db {
        out.fill(0.0);
        for row in dz.chunks_exact(4 * h) {
            add_to(out, row);
        }
    }
}

/// First token of every step.
pub(crate) fn step_offsets(batch_sizes: &[usize]) -> Vec<usize> {
    let mut next = 0;
    batch_sizes
        .iter()
        .map(|&bt| {
            next += bt;
            next - bt
        })
        .collect()
}
