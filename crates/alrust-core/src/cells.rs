// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fused recurrent cells with an element-wise time loop: gates, recurrence and output in one pass.
//!
//! The caller computes `u = x W^T + b` for all steps with one matrix product. Each kernel then reads
//! `u` once and writes the state once per value, where a PyTorch implementation makes several passes
//! (one per gate operation) before its time loop even starts. Rows follow the layout of
//! [`crate::scan`]; `u` has `K` blocks of `width` values per row.
//!
//! | Kind | `K` | Recurrence (`p` is the previous state) | Output |
//! | :--- | :---: | :--- | :--- |
//! | minGRU | 2 | `z = σ(u0)`, `s = (1 - z) p + z u1` | `s` |
//! | minLSTM | 3 | `f, i = σ(u0), σ(u1)`, `s = (f p + i u2) / (f + i)` | `s` |
//! | QRNN | 3 | `z, f = tanh(u0), σ(u1)`, `s = f p + (1 - f) z` | `σ(u2) s` |
//! | RG-LRU | 2 | `r, i = σ(u0), σ(u1)`, `a = exp(L r)`, `s = a p + sqrt(1 - a²) i x` | `s` |
//! | IndRNN | 1 | `s = act(u0 + v p)` | `s` |
//! | SRU | 3 | `f, r = σ(u1 + v_f p), σ(u2 + v_r p)`, `s = f p + (1 - f) u0` | `r s + (1 - r) x` |
//!
//! `L = -c softplus(-Λ)` for RG-LRU. Parameters with one value per column (`v`, `v_f`, `v_r`, `Λ`) get
//! one gradient per lane, summed over the steps; the caller adds the rows of all sequences.
//!
//! The loops are written so that they vectorize: per-column values come in as slices of exactly
//! one row segment, and the equations select instead of branching. On x86-64 CPUs with AVX2 and FMA
//! (checked at run time) the same loops are compiled for those instructions.

use crate::error::{AlRustError, Result};
use crate::gemm::KernelFloat;
use crate::scan::{Lanes, Shared, for_lane_ranges};

#[inline(always)]
fn sigmoid<T: KernelFloat>(x: T) -> T {
    T::one_val() / (T::one_val() + (-x).exp_fast())
}

#[inline(always)]
fn tanh<T: KernelFloat>(x: T) -> T {
    let two = T::from_f64(2.0);
    T::one_val() - two / ((two * x).exp_fast() + T::one_val())
}

/// Gradients of one value, from [`Cell::backward`].
#[derive(Clone, Copy)]
pub struct Back<T> {
    pub prev: T,
    pub x: T,
    pub p1: T,
    pub p2: T,
}

/// One element-wise recurrence. `u` holds the `K` gate inputs of one value, `q` the per-column
/// values of its column (see [`Cell::columns`]).
pub trait Cell<T: KernelFloat>: Sync {
    const K: usize;
    /// True if the output differs from the state.
    const OUTPUT: bool;
    /// True if the cell reads `x`, a second `(tokens, width)` input.
    const X: bool;
    /// Number of per-column parameters with a gradient, 0 to 2.
    const PARAMS: usize;
    /// Number of per-column value slices that [`Cell::columns`] returns, 0 to 2.
    const COLUMNS: usize;

    /// Per-column values the equations read (`width` each, or empty): the parameters, or values
    /// derived from them.
    fn columns(&self) -> (&[T], &[T]) {
        (&[], &[])
    }

    /// `(state, output)`.
    fn forward(&self, q: [T; 2], u: [T; 3], x: T, prev: T) -> (T, T);

    /// `g_state` reaches the state from later steps, `g_out` is the gradient of the output (zero
    /// unless [`Cell::OUTPUT`]). Writes the gradients of `u` into `g_u`.
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        q: [T; 2],
        u: [T; 3],
        x: T,
        prev: T,
        state: T,
        g_state: T,
        g_out: T,
        g_u: &mut [T; 3],
    ) -> Back<T>;
}

fn back<T: KernelFloat>(prev: T) -> Back<T> {
    let z = T::zero_val();
    Back {
        prev,
        x: z,
        p1: z,
        p2: z,
    }
}

/// `minGRU` of Feng et al. (2024).
pub struct MinGru;

impl<T: KernelFloat> Cell<T> for MinGru {
    const K: usize = 2;
    const OUTPUT: bool = false;
    const X: bool = false;
    const PARAMS: usize = 0;
    const COLUMNS: usize = 0;

    #[inline(always)]
    fn forward(&self, _: [T; 2], u: [T; 3], _: T, p: T) -> (T, T) {
        let z = sigmoid(u[0]);
        let s = p + z * (u[1] - p);
        (s, s)
    }

    #[inline(always)]
    fn backward(
        &self,
        _: [T; 2],
        u: [T; 3],
        _: T,
        p: T,
        _: T,
        g: T,
        _: T,
        g_u: &mut [T; 3],
    ) -> Back<T> {
        let one = T::one_val();
        let z = sigmoid(u[0]);
        g_u[0] = g * (u[1] - p) * z * (one - z);
        g_u[1] = g * z;
        back(g * (one - z))
    }
}

/// `minLSTM` of Feng et al. (2024), with normalized gates.
pub struct MinLstm;

impl<T: KernelFloat> Cell<T> for MinLstm {
    const K: usize = 3;
    const OUTPUT: bool = false;
    const X: bool = false;
    const PARAMS: usize = 0;
    const COLUMNS: usize = 0;

    #[inline(always)]
    fn forward(&self, _: [T; 2], u: [T; 3], _: T, p: T) -> (T, T) {
        let (f, i) = (sigmoid(u[0]), sigmoid(u[1]));
        let s = (f * p + i * u[2]) / (f + i);
        (s, s)
    }

    #[inline(always)]
    fn backward(
        &self,
        _: [T; 2],
        u: [T; 3],
        _: T,
        p: T,
        s: T,
        g: T,
        _: T,
        g_u: &mut [T; 3],
    ) -> Back<T> {
        let one = T::one_val();
        let (f, i) = (sigmoid(u[0]), sigmoid(u[1]));
        let gd = g / (f + i);
        g_u[0] = gd * (p - s) * f * (one - f);
        g_u[1] = gd * (u[2] - s) * i * (one - i);
        g_u[2] = gd * i;
        back(gd * f)
    }
}

/// QRNN of Bradbury et al. (2017), fo-pooling. The state is the cell `c`.
pub struct Qrnn;

impl<T: KernelFloat> Cell<T> for Qrnn {
    const K: usize = 3;
    const OUTPUT: bool = true;
    const X: bool = false;
    const PARAMS: usize = 0;
    const COLUMNS: usize = 0;

    #[inline(always)]
    fn forward(&self, _: [T; 2], u: [T; 3], _: T, p: T) -> (T, T) {
        let (z, f, o) = (tanh(u[0]), sigmoid(u[1]), sigmoid(u[2]));
        let c = z + f * (p - z);
        (c, o * c)
    }

    #[inline(always)]
    fn backward(
        &self,
        _: [T; 2],
        u: [T; 3],
        _: T,
        p: T,
        c: T,
        g_state: T,
        g_out: T,
        g_u: &mut [T; 3],
    ) -> Back<T> {
        let one = T::one_val();
        let (z, f, o) = (tanh(u[0]), sigmoid(u[1]), sigmoid(u[2]));
        let gc = g_state + g_out * o;
        g_u[0] = gc * (one - f) * (one - z * z);
        g_u[1] = gc * (p - z) * f * (one - f);
        g_u[2] = g_out * c * o * (one - o);
        back(gc * f)
    }
}

/// RG-LRU of De et al. (2024). Column values: `log_a = -c softplus(-Λ)` and its derivative in `Λ`.
pub struct RgLru<T> {
    log_a: Vec<T>,
    dlog_a: Vec<T>,
}

/// Smallest value of `1 - a²` before its square root, as in `alrust.cells.RGLRU`.
const MIN_GAIN: f64 = 1e-12;

impl<T: KernelFloat> RgLru<T> {
    pub fn new(lambda: &[T], c: T) -> Self {
        let one = T::one_val();
        // softplus(-λ) = ln(1 + exp(-λ)) without overflow; its derivative in λ is -σ(-λ).
        let softplus = |v: T| v.max_val(T::zero_val()) + (-v.abs_val()).exp_val().ln_1p_val();
        Self {
            log_a: lambda.iter().map(|&l| -(c * softplus(-l))).collect(),
            dlog_a: lambda
                .iter()
                .map(|&l| c * (one / (one + l.exp_val())))
                .collect(),
        }
    }

    /// `(sqrt(max(1 - a², floor)), clamped)` from `2 log a`; selects instead of branching.
    #[inline(always)]
    fn gain(two_la: T) -> (T, bool) {
        let m2 = -two_la.exp_m1_fast();
        let floor = T::from_f64(MIN_GAIN);
        let clamped = m2 < floor;
        ((if clamped { floor } else { m2 }).sqrt_val(), clamped)
    }
}

impl<T: KernelFloat> Cell<T> for RgLru<T> {
    const K: usize = 2;
    const OUTPUT: bool = false;
    const X: bool = true;
    const PARAMS: usize = 1;
    const COLUMNS: usize = 2;

    fn columns(&self) -> (&[T], &[T]) {
        (&self.log_a, &self.dlog_a)
    }

    #[inline(always)]
    fn forward(&self, q: [T; 2], u: [T; 3], x: T, p: T) -> (T, T) {
        let (r, i) = (sigmoid(u[0]), sigmoid(u[1]));
        let la = q[0] * r;
        let a = la.exp_fast();
        let (m, _) = Self::gain(la + la);
        let s = a * p + m * i * x;
        (s, s)
    }

    #[inline(always)]
    fn backward(
        &self,
        q: [T; 2],
        u: [T; 3],
        x: T,
        p: T,
        _: T,
        g: T,
        _: T,
        g_u: &mut [T; 3],
    ) -> Back<T> {
        let one = T::one_val();
        let (r, i) = (sigmoid(u[0]), sigmoid(u[1]));
        let la = q[0] * r;
        let a = la.exp_fast();
        let (m, clamped) = Self::gain(la + la);
        // ds/dlog_a = a p - a² i x / m: a = exp(log_a), m = sqrt(-expm1(2 log_a)).
        let dm = if clamped { T::zero_val() } else { a * a / m };
        let g_la = g * (a * p - dm * i * x);
        g_u[0] = g_la * q[0] * r * (one - r);
        g_u[1] = g * m * x * i * (one - i);
        Back {
            prev: g * a,
            x: g * m * i,
            p1: g_la * r * q[1],
            p2: T::zero_val(),
        }
    }
}

/// IndRNN of Li et al. (2018); `v` is the recurrent weight of each column.
pub struct IndRnn<T> {
    pub v: Vec<T>,
    pub relu: bool,
}

impl<T: KernelFloat> Cell<T> for IndRnn<T> {
    const K: usize = 1;
    const OUTPUT: bool = false;
    const X: bool = false;
    const PARAMS: usize = 1;
    const COLUMNS: usize = 1;

    fn columns(&self) -> (&[T], &[T]) {
        (&self.v, &[])
    }

    #[inline(always)]
    fn forward(&self, q: [T; 2], u: [T; 3], _: T, p: T) -> (T, T) {
        let pre = u[0] + q[0] * p;
        let s = if self.relu {
            pre.max_val(T::zero_val())
        } else {
            tanh(pre)
        };
        (s, s)
    }

    #[inline(always)]
    fn backward(
        &self,
        q: [T; 2],
        _: [T; 3],
        _: T,
        p: T,
        s: T,
        g: T,
        _: T,
        g_u: &mut [T; 3],
    ) -> Back<T> {
        let zero = T::zero_val();
        let d = if self.relu {
            if s > zero { g } else { zero }
        } else {
            g * (T::one_val() - s * s)
        };
        g_u[0] = d;
        Back {
            prev: d * q[0],
            x: zero,
            p1: d * p,
            p2: zero,
        }
    }
}

/// SRU of Lei et al. (2018), equations 3 to 7. The state is the cell `c`, `x` the highway input.
pub struct Sru<T> {
    pub v_f: Vec<T>,
    pub v_r: Vec<T>,
}

impl<T: KernelFloat> Cell<T> for Sru<T> {
    const K: usize = 3;
    const OUTPUT: bool = true;
    const X: bool = true;
    const PARAMS: usize = 2;
    const COLUMNS: usize = 2;

    fn columns(&self) -> (&[T], &[T]) {
        (&self.v_f, &self.v_r)
    }

    #[inline(always)]
    fn forward(&self, q: [T; 2], u: [T; 3], x: T, p: T) -> (T, T) {
        let f = sigmoid(u[1] + q[0] * p);
        let r = sigmoid(u[2] + q[1] * p);
        let c = u[0] + f * (p - u[0]);
        (c, x + r * (c - x))
    }

    #[inline(always)]
    fn backward(
        &self,
        q: [T; 2],
        u: [T; 3],
        x: T,
        p: T,
        c: T,
        g_state: T,
        g_out: T,
        g_u: &mut [T; 3],
    ) -> Back<T> {
        let one = T::one_val();
        let f = sigmoid(u[1] + q[0] * p);
        let r = sigmoid(u[2] + q[1] * p);
        let gc = g_state + g_out * r;
        let gpr = g_out * (c - x) * r * (one - r);
        let gpf = gc * (p - u[0]) * f * (one - f);
        g_u[0] = gc * (one - f);
        g_u[1] = gpf;
        g_u[2] = gpr;
        Back {
            prev: gc * f + gpf * q[0] + gpr * q[1],
            x: g_out * (one - r),
            p1: gpf * p,
            p2: gpr * p,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------------------------

/// Row, first column and length of the row piece that starts at lane `l` and ends by `end`.
#[inline(always)]
fn next_piece(l: usize, end: usize, w: usize) -> (usize, usize, usize) {
    let (b, j0) = (l / w, l % w);
    (b, j0, (end - l).min(w - j0))
}

/// Read-only slices of one row piece: per-column values, gate inputs, `x`. Passing them, and the
/// mutable ones, as separate arguments tells the compiler that they do not overlap, which it needs
/// to vectorize the loops.
struct RowIn<'a, T> {
    q: [&'a [T]; 2],
    u: [&'a [T]; 3],
    x: &'a [T],
}

/// `&c[..n]` if `present`, else `c` (empty). `present` is a constant of the cell, so the choice
/// costs nothing inside the loops.
#[inline(always)]
fn fit<T>(present: bool, c: &[T], n: usize) -> &[T] {
    if present { &c[..n] } else { c }
}

#[inline(always)]
fn fit_mut<T>(present: bool, c: &mut [T], n: usize) -> &mut [T] {
    if present { &mut c[..n] } else { c }
}

/// `c[k]` if `present`, else zero.
#[inline(always)]
fn get<T: KernelFloat>(present: bool, c: &[T], k: usize) -> T {
    if present { c[k] } else { T::zero_val() }
}

#[inline(always)]
fn forward_row<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    i: RowIn<'_, T>,
    st: &mut [T],
    ds: &mut [T],
    dy: &mut [T],
) {
    let n = st.len();
    let (u0, u1, u2) = (&i.u[0][..n], &i.u[1][..n], &i.u[2][..n]);
    let x = fit(C::X, i.x, n);
    let (q0, q1) = (
        fit(C::COLUMNS >= 1, i.q[0], n),
        fit(C::COLUMNS >= 2, i.q[1], n),
    );
    let (ds, dy) = (&mut ds[..n], fit_mut(C::OUTPUT, dy, n));
    for k in 0..n {
        let q = [get(C::COLUMNS >= 1, q0, k), get(C::COLUMNS >= 2, q1, k)];
        let (sv, yv) = cell.forward(q, [u0[k], u1[k], u2[k]], get(C::X, x, k), st[k]);
        st[k] = sv;
        ds[k] = sv;
        if C::OUTPUT {
            dy[k] = yv;
        }
    }
}

/// Mutable slices of one row piece in the backward pass.
struct RowGrads<'a, T> {
    u: [&'a mut [T]; 3],
    x: &'a mut [T],
    carry: &'a mut [T],
    acc: [&'a mut [T]; 2],
}

/// Read-only tape of one row piece in the backward pass: previous and current state, gradient of
/// the output.
struct RowTape<'a, T> {
    prev: &'a [T],
    cur: &'a [T],
    g_y: &'a [T],
}

#[inline(always)]
fn backward_row<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    i: RowIn<'_, T>,
    tape: RowTape<'_, T>,
    g: RowGrads<'_, T>,
) {
    let n = g.carry.len();
    let (u0, u1, u2) = (&i.u[0][..n], &i.u[1][..n], &i.u[2][..n]);
    let x = fit(C::X, i.x, n);
    let (q0, q1) = (
        fit(C::COLUMNS >= 1, i.q[0], n),
        fit(C::COLUMNS >= 2, i.q[1], n),
    );
    let (prev, cur, gys) = (&tape.prev[..n], &tape.cur[..n], &tape.g_y[..n]);
    let [gu0, gu1, gu2] = g.u;
    let (gu0, gu1, gu2) = (
        &mut gu0[..n],
        fit_mut(C::K > 1, gu1, n),
        fit_mut(C::K > 2, gu2, n),
    );
    let gx = fit_mut(C::X, g.x, n);
    let [a1, a2] = g.acc;
    let (a1, a2) = (
        fit_mut(C::PARAMS >= 1, a1, n),
        fit_mut(C::PARAMS >= 2, a2, n),
    );
    let carry = g.carry;
    for k in 0..n {
        let q = [get(C::COLUMNS >= 1, q0, k), get(C::COLUMNS >= 2, q1, k)];
        let (g_state, g_out) = if C::OUTPUT {
            (carry[k], gys[k])
        } else {
            (carry[k] + gys[k], T::zero_val())
        };
        let mut gk = [T::zero_val(); 3];
        let b = cell.backward(
            q,
            [u0[k], u1[k], u2[k]],
            get(C::X, x, k),
            prev[k],
            cur[k],
            g_state,
            g_out,
            &mut gk,
        );
        gu0[k] = gk[0];
        if C::K > 1 {
            gu1[k] = gk[1];
        }
        if C::K > 2 {
            gu2[k] = gk[2];
        }
        if C::X {
            gx[k] = b.x;
        }
        if C::PARAMS >= 1 {
            a1[k] += b.p1;
        }
        if C::PARAMS >= 2 {
            a2[k] += b.p2;
        }
        carry[k] = b.prev;
    }
}

/// `len` values of a per-column slice from column `j0`, or an empty slice if it has none.
#[inline(always)]
fn cols<T>(c: &[T], j0: usize, len: usize) -> &[T] {
    if c.is_empty() { c } else { &c[j0..j0 + len] }
}

/// Inputs shared by both drivers.
pub struct CellInput<'a, T> {
    /// `(tokens, K * width)`.
    pub u: &'a [T],
    /// `(tokens, width)`, or empty for cells that do not read it.
    pub x: &'a [T],
    /// `(batch, width)`.
    pub s_0: &'a [T],
}

fn check<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: &CellInput<'_, T>,
) -> Result<(usize, usize)> {
    let (n, s, w) = (
        lanes.tokens() * lanes.width(),
        lanes.batch() * lanes.width(),
        lanes.width(),
    );
    let want_x = if C::X { n } else { 0 };
    let (c0, c1) = cell.columns();
    for (name, len, want) in [
        ("u", input.u.len(), C::K * n),
        ("x", input.x.len(), want_x),
        ("s_0", input.s_0.len(), s),
    ] {
        check_len(name, len, want)?;
    }
    for (name, c) in [("first column values", c0), ("second column values", c1)] {
        if !c.is_empty() {
            check_len(name, c.len(), w)?;
        }
    }
    Ok((n, s))
}

fn check_len(name: &str, len: usize, want: usize) -> Result<()> {
    if len == want {
        Ok(())
    } else {
        Err(AlRustError::InvalidShape(format!(
            "{name} has {len} values, expected {want}"
        )))
    }
}

/// Work, in rough units of one simple arithmetic operation per value, below which the B2
/// backfill kernels stay on the calling thread. Handing a call to the thread pool cost 10 to 20
/// microseconds in a Rust test program on the 2-core trial server and more inside Python (a
/// 256 x 256 LayerNorm took 50 microseconds threaded, 22 on one thread), so two threads only pay
/// off on calls that take tens of microseconds alone. With the norms' weight of 2 this is the
/// same 2^18 values at which the B2 RMSNorm kernel starts threads.
pub const PAR_WORK: usize = 1 << 19;

/// Whether `values` values at about `cost` operations each are worth the thread pool. Decided
/// from the shape only, so results never depend on it beyond the task partition, which is
/// shape-only too.
#[inline]
pub fn worth_threads(values: usize, cost: usize) -> bool {
    values.saturating_mul(cost) >= PAR_WORK
}

/// True if this CPU runs the AVX2 and FMA versions of the loops.
pub(crate) fn use_avx2() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        false
    }
}

/// Outputs of the forward pass, shared between threads.
#[derive(Clone, Copy)]
struct ForwardOut<T> {
    s: Shared<T>,
    y: Shared<T>,
    s_n: Shared<T>,
}

/// The forward pass for the lanes `lo..hi`.
///
/// # Safety
/// No other thread may use the outputs of these lanes while it runs.
#[inline(always)]
unsafe fn forward_range<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: &CellInput<'_, T>,
    out: ForwardOut<T>,
    (lo, hi): (usize, usize),
) {
    let w = lanes.width();
    let (c0, c1) = cell.columns();
    let u = input.u;
    let mut state = input.s_0[lo..hi].to_vec();
    for t in 0..lanes.steps() {
        let end = lanes.active(t).min(hi);
        if end <= lo {
            break;
        }
        let (off, base) = (lanes.offset(t), lanes.offset(t) * w);
        let mut l = lo;
        while l < end {
            let (b, j0, len) = next_piece(l, end, w);
            let row = off + b;
            let block = |m: usize| &u[(row * C::K + m) * w + j0..][..len];
            let rin = RowIn {
                q: [cols(c0, j0, len), cols(c1, j0, len)],
                u: [block(0), block(C::K.min(2) - 1), block(C::K - 1)],
                x: if C::X {
                    &input.x[base + l..][..len]
                } else {
                    &[][..]
                },
            };
            // SAFETY: lanes `l..l + len` of this step belong to this range only.
            let ds = unsafe { out.s.slice(base + l, len) };
            let dy = if C::OUTPUT {
                // SAFETY: as above, for the output.
                unsafe { out.y.slice(base + l, len) }
            } else {
                &mut [][..]
            };
            forward_row(cell, rin, &mut state[l - lo..l - lo + len], ds, dy);
            l += len;
        }
        for l in lanes.active(t + 1).max(lo)..end {
            // SAFETY: as above; the sequence of lane `l` ends at step `t`.
            unsafe { out.s_n.set(l, state[l - lo]) };
        }
    }
}

/// [`forward_range`] compiled for AVX2 and FMA.
///
/// # Safety
/// As [`forward_range`], and the CPU must have AVX2 and FMA.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn forward_range_avx2<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: &CellInput<'_, T>,
    out: ForwardOut<T>,
    range: (usize, usize),
) {
    // SAFETY: passed on from the caller.
    unsafe { forward_range(cell, lanes, input, out, range) }
}

/// Forward pass. `s` gets the state of every step, `y` the output if the cell has a separate one
/// (otherwise it must be empty), `s_n` the final state of every sequence.
pub fn cell_forward<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: CellInput<'_, T>,
    s: &mut [T],
    y: &mut [T],
    s_n: &mut [T],
) -> Result<()> {
    let (n, st) = check(cell, lanes, &input)?;
    check_len("s", s.len(), n)?;
    check_len("y", y.len(), if C::OUTPUT { n } else { 0 })?;
    check_len("s_n", s_n.len(), st)?;
    let out = ForwardOut {
        s: Shared::new(s),
        y: Shared::new(y),
        s_n: Shared::new(s_n),
    };
    let avx2 = use_avx2();
    for_lane_ranges(st, n * C::K, |lo, hi| {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if avx2 {
            // SAFETY: the lane ranges are disjoint; `use_avx2` checked the CPU.
            unsafe { forward_range_avx2(cell, lanes, &input, out, (lo, hi)) };
            return;
        }
        let _ = avx2;
        // SAFETY: the lane ranges are disjoint.
        unsafe { forward_range(cell, lanes, &input, out, (lo, hi)) }
    });
    Ok(())
}

/// Mutable gradients of [`cell_backward`]. `x`, `p1` and `p2` are empty for cells without them;
/// `p1` and `p2` are `(batch, width)`, summed over the steps.
pub struct CellGrads<'a, T> {
    pub u: &'a mut [T],
    pub x: &'a mut [T],
    pub p1: &'a mut [T],
    pub p2: &'a mut [T],
    pub s_0: &'a mut [T],
}

/// Gradients of the backward pass, shared between threads.
#[derive(Clone, Copy)]
struct BackwardOut<T> {
    u: Shared<T>,
    x: Shared<T>,
    p1: Shared<T>,
    p2: Shared<T>,
    s_0: Shared<T>,
}

/// Read-only inputs of the backward pass besides those of the forward pass.
struct BackwardIn<'a, T> {
    s: &'a [T],
    g_y: &'a [T],
    g_s_n: &'a [T],
}

/// The backward pass for the lanes `lo..hi`.
///
/// # Safety
/// No other thread may use the gradients of these lanes while it runs.
#[inline(always)]
unsafe fn backward_range<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: &CellInput<'_, T>,
    tape: &BackwardIn<'_, T>,
    out: BackwardOut<T>,
    (lo, hi): (usize, usize),
) {
    let w = lanes.width();
    let (c0, c1) = cell.columns();
    let (u, s, g_y) = (input.u, tape.s, tape.g_y);
    let mut carry = vec![T::zero_val(); hi - lo];
    let (mut acc1, mut acc2) = (vec![T::zero_val(); hi - lo], vec![T::zero_val(); hi - lo]);
    for t in (0..lanes.steps()).rev() {
        let end = lanes.active(t).min(hi);
        if end <= lo {
            continue;
        }
        // Lanes whose sequence ends at this step take the gradient of `s_n`.
        let split = lanes.active(t + 1).clamp(lo, end);
        carry[split - lo..end - lo].copy_from_slice(&tape.g_s_n[split..end]);
        let (off, base) = (lanes.offset(t), lanes.offset(t) * w);
        let prev_base = if t == 0 {
            None
        } else {
            Some(lanes.offset(t - 1) * w)
        };
        let mut l = lo;
        while l < end {
            let (b, j0, len) = next_piece(l, end, w);
            let row = off + b;
            let block = |m: usize| &u[(row * C::K + m) * w + j0..][..len];
            let rin = RowIn {
                q: [cols(c0, j0, len), cols(c1, j0, len)],
                u: [block(0), block(C::K.min(2) - 1), block(C::K - 1)],
                x: if C::X {
                    &input.x[base + l..][..len]
                } else {
                    &[][..]
                },
            };
            let row_tape = RowTape {
                prev: match prev_base {
                    None => &input.s_0[l..l + len],
                    Some(p) => &s[p + l..p + l + len],
                },
                cur: &s[base + l..][..len],
                g_y: &g_y[base + l..][..len],
            };
            let gblock = |m: usize| {
                // SAFETY: the gate gradients of lanes `l..l + len` of this step belong to this range.
                unsafe { out.u.slice((row * C::K + m) * w + j0, len) }
            };
            let k0 = l - lo;
            let grads = RowGrads {
                u: [
                    gblock(0),
                    if C::K > 1 { gblock(1) } else { &mut [][..] },
                    if C::K > 2 { gblock(2) } else { &mut [][..] },
                ],
                x: if C::X {
                    // SAFETY: as above, for the gradient of `x`.
                    unsafe { out.x.slice(base + l, len) }
                } else {
                    &mut [][..]
                },
                carry: &mut carry[k0..k0 + len],
                acc: [
                    if C::PARAMS >= 1 {
                        &mut acc1[k0..k0 + len]
                    } else {
                        &mut [][..]
                    },
                    if C::PARAMS >= 2 {
                        &mut acc2[k0..k0 + len]
                    } else {
                        &mut [][..]
                    },
                ],
            };
            backward_row(cell, rin, row_tape, grads);
            l += len;
        }
    }
    for k in 0..hi - lo {
        // SAFETY: lane `lo + k` belongs to this range only.
        unsafe {
            out.s_0.set(lo + k, carry[k]);
            if C::PARAMS >= 1 {
                out.p1.set(lo + k, acc1[k]);
            }
            if C::PARAMS >= 2 {
                out.p2.set(lo + k, acc2[k]);
            }
        }
    }
}

/// [`backward_range`] compiled for AVX2 and FMA.
///
/// # Safety
/// As [`backward_range`], and the CPU must have AVX2 and FMA.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn backward_range_avx2<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: &CellInput<'_, T>,
    tape: &BackwardIn<'_, T>,
    out: BackwardOut<T>,
    range: (usize, usize),
) {
    // SAFETY: passed on from the caller.
    unsafe { backward_range(cell, lanes, input, tape, out, range) }
}

/// Backward pass from the gradients of the outputs (`g_y`: of `y`, or of `s` for cells without
/// a separate output) and of `s_n`. `s` is the state written by [`cell_forward`].
pub fn cell_backward<T: KernelFloat, C: Cell<T>>(
    cell: &C,
    lanes: &Lanes,
    input: CellInput<'_, T>,
    s: &[T],
    g_y: &[T],
    g_s_n: &[T],
    grads: CellGrads<'_, T>,
) -> Result<()> {
    let (n, st) = check(cell, lanes, &input)?;
    check_len("s", s.len(), n)?;
    check_len("g_y", g_y.len(), n)?;
    check_len("g_s_n", g_s_n.len(), st)?;
    check_len("grad u", grads.u.len(), C::K * n)?;
    check_len("grad x", grads.x.len(), if C::X { n } else { 0 })?;
    check_len(
        "grad p1",
        grads.p1.len(),
        if C::PARAMS >= 1 { st } else { 0 },
    )?;
    check_len(
        "grad p2",
        grads.p2.len(),
        if C::PARAMS >= 2 { st } else { 0 },
    )?;
    check_len("grad s_0", grads.s_0.len(), st)?;
    let out = BackwardOut {
        u: Shared::new(grads.u),
        x: Shared::new(grads.x),
        p1: Shared::new(grads.p1),
        p2: Shared::new(grads.p2),
        s_0: Shared::new(grads.s_0),
    };
    let tape = BackwardIn { s, g_y, g_s_n };
    let avx2 = use_avx2();
    for_lane_ranges(st, n * C::K, |lo, hi| {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if avx2 {
            // SAFETY: the lane ranges are disjoint; `use_avx2` checked the CPU.
            unsafe { backward_range_avx2(cell, lanes, &input, &tape, out, (lo, hi)) };
            return;
        }
        let _ = avx2;
        // SAFETY: the lane ranges are disjoint.
        unsafe { backward_range(cell, lanes, &input, &tape, out, (lo, hi)) }
    });
    Ok(())
}
