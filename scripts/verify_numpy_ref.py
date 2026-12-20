# SPDX-License-Identifier: MIT OR Apache-2.0
"""Step 1 of Verification Ladder: Plain NumPy (float64) reference math & finite-difference checks.

Run before touching Rust or PyTorch bindings:
    python scripts/verify_numpy_ref.py
"""

from __future__ import annotations

import math

import numpy as np


def numerical_grad(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient for scalar-valued function fn(x)."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(x[idx])
        x[idx] = orig + eps
        f_pos = float(fn(x))
        x[idx] = orig - eps
        f_neg = float(fn(x))
        x[idx] = orig
        grad[idx] = (f_pos - f_neg) / (2.0 * eps)
        it.iternext()
    return grad


# ---------------------------------------------------------------------------
# 1. Packed Tanh RNN Reference (Forward + Backward)
# ---------------------------------------------------------------------------

def packed_tanh_rnn_forward(
    x_packed: np.ndarray,       # [total_tokens, I]
    batch_sizes: np.ndarray,    # [T_max] descending positive ints, sum == total_tokens
    h_0: np.ndarray,            # [B, H], B == batch_sizes[0]
    w_ih: np.ndarray,           # [H, I]
    w_hh: np.ndarray,           # [H, H]
    b_ih: np.ndarray | None,    # [H]
    b_hh: np.ndarray | None,    # [H]
) -> tuple[np.ndarray, np.ndarray]:
    T_max = len(batch_sizes)
    B, H = h_0.shape
    y_packed = np.empty((x_packed.shape[0], H), dtype=np.float64)
    x_proj = x_packed @ w_ih.T  # One big GEMM before the time loop

    bias = np.zeros(H, dtype=np.float64)
    if b_ih is not None:
        bias = bias + b_ih
    if b_hh is not None:
        bias = bias + b_hh

    h_prev = h_0.copy()
    h_n = np.empty((B, H), dtype=np.float64)
    offset = 0
    for t in range(T_max):
        bt = int(batch_sizes[t])
        hh = h_prev[:bt] @ w_hh.T
        h_t = np.tanh(x_proj[offset : offset + bt] + hh + bias)
        y_packed[offset : offset + bt] = h_t
        h_prev[:bt] = h_t
        h_n[:bt] = h_t
        offset += bt
    return y_packed, h_n


def packed_tanh_rnn_backward(
    grad_y_packed: np.ndarray,
    grad_h_n: np.ndarray,
    x_packed: np.ndarray,
    y_packed: np.ndarray,
    batch_sizes: np.ndarray,
    h_0: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T_max = len(batch_sizes)
    B, H = h_0.shape
    offsets = np.zeros(T_max, dtype=np.int64)
    acc = 0
    for t in range(T_max):
        offsets[t] = acc
        acc += int(batch_sizes[t])

    dh_next = grad_h_n.copy()
    dw_hh = np.zeros_like(w_hh)
    db_total = np.zeros(H, dtype=np.float64)
    d_x_proj = np.empty_like(y_packed)

    for t in range(T_max - 1, -1, -1):
        bt = int(batch_sizes[t])
        off = int(offsets[t])
        h_t = y_packed[off : off + bt]
        dh_tot = grad_y_packed[off : off + bt] + dh_next[:bt]
        dz = dh_tot * (1.0 - h_t * h_t)
        d_x_proj[off : off + bt] = dz
        db_total += dz.sum(axis=0)

        if t == 0:
            h_prev_t = h_0[:bt]
        else:
            prev_off = int(offsets[t - 1])
            h_prev_t = y_packed[prev_off : prev_off + bt]

        dw_hh += dz.T @ h_prev_t
        dh_next[:bt] = dz @ w_hh

    # Two big GEMMs outside the time loop
    dx_packed = d_x_proj @ w_ih
    dw_ih = d_x_proj.T @ x_packed
    dh_0 = dh_next
    return dx_packed, dh_0, dw_ih, dw_hh, db_total, db_total.copy()


def verify_rnn() -> None:
    rng = np.random.default_rng(42)
    batch_sizes = np.array([5, 4, 4, 2, 1], dtype=np.int64)
    total_tokens = int(batch_sizes.sum())
    B, in_dim, H = int(batch_sizes[0]), 6, 7

    x_packed = rng.normal(0.0, 0.5, size=(total_tokens, in_dim))
    h_0 = rng.normal(0.0, 0.5, size=(B, H))
    w_ih = rng.normal(0.0, 0.3, size=(H, in_dim))
    w_hh = rng.normal(0.0, 0.3, size=(H, H))
    b_ih = rng.normal(0.0, 0.2, size=(H,))
    b_hh = rng.normal(0.0, 0.2, size=(H,))

    w_y = rng.normal(0.0, 0.5, size=(total_tokens, H))
    w_hn = rng.normal(0.0, 0.5, size=(B, H))

    def loss_fn() -> float:
        y, hn = packed_tanh_rnn_forward(x_packed, batch_sizes, h_0, w_ih, w_hh, b_ih, b_hh)
        return float(np.sum(y * w_y) + np.sum(hn * w_hn))

    y, hn = packed_tanh_rnn_forward(x_packed, batch_sizes, h_0, w_ih, w_hh, b_ih, b_hh)
    dx, dh0, dw_ih, dw_hh, db_ih, db_hh = packed_tanh_rnn_backward(
        w_y, w_hn, x_packed, y, batch_sizes, h_0, w_ih, w_hh
    )

    checks = [
        ("dx_packed", dx, numerical_grad(lambda _: loss_fn(), x_packed)),
        ("dh_0", dh0, numerical_grad(lambda _: loss_fn(), h_0)),
        ("dw_ih", dw_ih, numerical_grad(lambda _: loss_fn(), w_ih)),
        ("dw_hh", dw_hh, numerical_grad(lambda _: loss_fn(), w_hh)),
        ("db_ih", db_ih, numerical_grad(lambda _: loss_fn(), b_ih)),
        ("db_hh", db_hh, numerical_grad(lambda _: loss_fn(), b_hh)),
    ]
    for name, analytic, numeric in checks:
        max_err = float(np.max(np.abs(analytic - numeric)))
        assert max_err < 1e-8, f"RNN {name} grad mismatch: {max_err}"
        print(f"  [PASS] RNN {name}: max_abs_err = {max_err:.3e}")


# ---------------------------------------------------------------------------
# 2. Custom Activations (GELU exact, GELU tanh, SiLU, Mish)
# ---------------------------------------------------------------------------

def gelu_exact_fwd_bwd(x: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    erf_term = np.vectorize(math.erf)(x * inv_sqrt2)
    cdf = 0.5 * (1.0 + erf_term)
    pdf = inv_sqrt2pi * np.exp(-0.5 * x * x)
    y = x * cdf
    dx = grad_out * (cdf + x * pdf)
    return y, dx


def gelu_tanh_fwd_bwd(x: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = math.sqrt(2.0 / math.pi)
    c = 0.044715
    inner = k * (x + c * x * x * x)
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    dinner_dx = k * (1.0 + 3.0 * c * x * x)
    y = 0.5 * x * (1.0 + t)
    dx = grad_out * (0.5 * (1.0 + t) + 0.5 * x * sech2 * dinner_dx)
    return y, dx


def silu_fwd_bwd(x: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = 1.0 / (1.0 + np.exp(-x))
    y = x * sig
    dx = grad_out * (sig * (1.0 + x * (1.0 - sig)))
    return y, dx


def mish_fwd_bwd(x: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Numerically stable softplus(x) = log1p(exp(-|x|)) + max(x, 0)
    sp = np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    tsp = np.tanh(sp)
    sig = 1.0 / (1.0 + np.exp(-x))
    y = x * tsp
    dx = grad_out * (tsp + x * (1.0 - tsp * tsp) * sig)
    return y, dx


def verify_activations() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 2.0, size=(32,))
    # Include extreme values for numerical stability verification
    x[:4] = np.array([-30.0, -10.0, 10.0, 30.0])
    w = rng.normal(0.0, 1.0, size=(32,))

    for name, fn in [
        ("gelu_exact", gelu_exact_fwd_bwd),
        ("gelu_tanh", gelu_tanh_fwd_bwd),
        ("silu", silu_fwd_bwd),
        ("mish", mish_fwd_bwd),
    ]:
        _, analytic = fn(x, w)
        numeric = numerical_grad(lambda arr, f=fn: float(np.sum(f(arr, w)[0] * w)), x)
        max_err = float(np.max(np.abs(analytic - numeric)))
        assert max_err < 1e-8, f"{name} grad mismatch: {max_err}"
        print(f"  [PASS] {name}: max_abs_err = {max_err:.3e}")


# ---------------------------------------------------------------------------
# 3. CSR Neighbor Sampling Reference
# ---------------------------------------------------------------------------

def csr_sample_neighbors_ref(
    indptr: np.ndarray,
    indices: np.ndarray,
    seeds: np.ndarray,
    fanout: int,
    replace: bool,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    out_indptr = np.zeros(len(seeds) + 1, dtype=np.int64)
    sampled_parts: list[np.ndarray] = []
    for i, u in enumerate(seeds):
        start, end = int(indptr[u]), int(indptr[u + 1])
        deg = end - start
        if deg == 0 or fanout == 0:
            chosen = np.empty(0, dtype=np.int64)
        elif not replace:
            if deg <= fanout:
                chosen = indices[start:end].copy()
            else:
                chosen = rng.choice(indices[start:end], size=fanout, replace=False)
        else:
            chosen = rng.choice(indices[start:end], size=fanout, replace=True)
        sampled_parts.append(chosen)
        out_indptr[i + 1] = out_indptr[i] + len(chosen)
    out_neighbors = np.concatenate(sampled_parts) if sampled_parts else np.empty(0, dtype=np.int64)
    return out_indptr, out_neighbors


def verify_csr_sampling() -> None:
    # Degs: 0=[], 1=[1, 2], 2=[0, 1, 2, 3], 3=[0, 1, 2]
    indptr = np.array([0, 0, 2, 6, 9], dtype=np.int64)
    indices = np.array([1, 2, 0, 1, 2, 3, 0, 1, 2], dtype=np.int64)
    seeds = np.array([0, 1, 2, 3], dtype=np.int64)
    out_indptr, out_nbrs = csr_sample_neighbors_ref(
        indptr, indices, seeds, fanout=3, replace=False, seed=123
    )
    assert list(out_indptr) == [0, 0, 2, 5, 8]
    for i, u in enumerate(seeds):
        row = out_nbrs[out_indptr[i] : out_indptr[i + 1]]
        valid_pool = set(indices[indptr[u] : indptr[u + 1]].tolist())
        assert set(row.tolist()).issubset(valid_pool)
        assert len(row) == len(set(row.tolist()))
    print("  [PASS] CSR neighbor sampling reference invariants verified")


# ---------------------------------------------------------------------------
# 4. Packed one-layer LSTM Reference (Forward + Backward)
# ---------------------------------------------------------------------------


def packed_lstm_forward(
    x: np.ndarray,            # [total_tokens, I]
    batch_sizes: list[int],   # non-increasing
    h_0: np.ndarray,          # [B, H]
    c_0: np.ndarray,          # [B, H]
    w_ih: np.ndarray,         # [4H, I], gates in PyTorch's order: input, forget, cell, output
    w_hh: np.ndarray,         # [4H, H]
    bias: np.ndarray,         # [4H], b_ih + b_hh
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    h, c = h_0.copy(), c_0.copy()
    ys, tape, offset = [], [], 0
    for bt in batch_sizes:
        x_t = x[offset : offset + bt]
        h_prev, c_prev = h[:bt].copy(), c[:bt].copy()
        zi, zf, zg, zo = np.split(x_t @ w_ih.T + h_prev @ w_hh.T + bias, 4, axis=1)
        i, f, o = (1 / (1 + np.exp(-z)) for z in (zi, zf, zo))
        g = np.tanh(zg)
        c[:bt] = f * c_prev + i * g
        h[:bt] = o * np.tanh(c[:bt])
        ys.append(h[:bt].copy())
        tape.append((x_t, h_prev, c_prev, i, f, g, o, c[:bt].copy()))
        offset += bt
    return np.concatenate(ys), h, c, tape


def packed_lstm_backward(
    grad_y: np.ndarray,
    grad_h_n: np.ndarray,
    grad_c_n: np.ndarray,
    tape: list,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
) -> dict[str, np.ndarray]:
    dh, dc = grad_h_n.copy(), grad_c_n.copy()
    dw_ih, dw_hh, db = np.zeros_like(w_ih), np.zeros_like(w_hh), np.zeros(len(w_ih))
    dxs, end = [], len(grad_y)
    for x_t, h_prev, c_prev, i, f, g, o, c in reversed(tape):
        bt = len(x_t)
        dh_t = dh[:bt] + grad_y[end - bt : end]
        tc = np.tanh(c)
        dc_t = dc[:bt] + dh_t * o * (1 - tc**2)
        dz = np.concatenate(
            [
                dc_t * g * i * (1 - i),
                dc_t * c_prev * f * (1 - f),
                dc_t * i * (1 - g**2),
                dh_t * tc * o * (1 - o),
            ],
            axis=1,
        )
        dw_ih += dz.T @ x_t
        dw_hh += dz.T @ h_prev
        db += dz.sum(0)
        dxs.append(dz @ w_ih)
        dh[:bt], dc[:bt] = dz @ w_hh, dc_t * f
        end -= bt
    return {
        "x": np.concatenate(dxs[::-1]), "h_0": dh, "c_0": dc,
        "w_ih": dw_ih, "w_hh": dw_hh, "bias": db,
    }


def verify_lstm() -> None:
    rng = np.random.default_rng(3)
    for batch_sizes, n_in, n_h in (([3, 3, 2, 1], 4, 5), ([1], 2, 1), ([2, 1, 1], 1, 3)):
        tokens, batch = sum(batch_sizes), batch_sizes[0]
        args = {
            "x": rng.normal(size=(tokens, n_in)),
            "h_0": rng.normal(size=(batch, n_h)),
            "c_0": rng.normal(size=(batch, n_h)),
            "w_ih": rng.normal(size=(4 * n_h, n_in)),
            "w_hh": rng.normal(size=(4 * n_h, n_h)),
            "bias": rng.normal(size=4 * n_h),
        }
        gy, gh, gc = rng.normal(size=(tokens, n_h)), rng.normal(size=(batch, n_h)), rng.normal(
            size=(batch, n_h)
        )

        def loss(args: dict, gy=gy, gh=gh, gc=gc, batch_sizes=batch_sizes) -> float:
            y, h_n, c_n, _ = packed_lstm_forward(args["x"], batch_sizes, *list(args.values())[1:])
            return float((y * gy).sum() + (h_n * gh).sum() + (c_n * gc).sum())

        tape = packed_lstm_forward(args["x"], batch_sizes, *list(args.values())[1:])[3]
        grads = packed_lstm_backward(gy, gh, gc, tape, args["w_ih"], args["w_hh"])
        for name, value in args.items():
            num = numerical_grad(lambda v, name=name, args=args: loss({**args, name: v}), value)
            err = np.abs(num - grads[name]).max()
            assert err < 1e-7, f"LSTM {name} grad mismatch: {err}"
    print("  [PASS] Packed LSTM forward + backward matches finite differences")


# ---------------------------------------------------------------------------
# 5. Packed one-layer GRU Reference (Forward + Backward)
# ---------------------------------------------------------------------------


def packed_gru_forward(
    x: np.ndarray,            # [total_tokens, I]
    batch_sizes: list[int],   # non-increasing
    h_0: np.ndarray,          # [B, H]
    w_ih: np.ndarray,         # [3H, I], gates in PyTorch's order: reset, update, new
    w_hh: np.ndarray,         # [3H, H]
    b_ih: np.ndarray,         # [3H]
    b_hh: np.ndarray,         # [3H]; its "new" part is scaled by the reset gate, so not summable
) -> tuple[np.ndarray, np.ndarray, list]:
    h = h_0.copy()
    ys, tape, offset = [], [], 0
    for bt in batch_sizes:
        x_t, h_prev = x[offset : offset + bt], h[:bt].copy()
        ir, iz, in_ = np.split(x_t @ w_ih.T + b_ih, 3, axis=1)
        hr, hz, q = np.split(h_prev @ w_hh.T + b_hh, 3, axis=1)
        r, z = 1 / (1 + np.exp(-(ir + hr))), 1 / (1 + np.exp(-(iz + hz)))
        n = np.tanh(in_ + r * q)
        h[:bt] = (1 - z) * n + z * h_prev
        ys.append(h[:bt].copy())
        tape.append((x_t, h_prev, r, z, n, q))
        offset += bt
    return np.concatenate(ys), h, tape


def packed_gru_backward(
    grad_y: np.ndarray, grad_h_n: np.ndarray, tape: list, w_ih: np.ndarray, w_hh: np.ndarray
) -> dict[str, np.ndarray]:
    dh = grad_h_n.copy()
    dw_ih, dw_hh = np.zeros_like(w_ih), np.zeros_like(w_hh)
    db_ih, db_hh = np.zeros(len(w_ih)), np.zeros(len(w_ih))
    dxs, end = [], len(grad_y)
    for x_t, h_prev, r, z, n, q in reversed(tape):
        bt = len(x_t)
        d = dh[:bt] + grad_y[end - bt : end]
        dn = d * (1 - z) * (1 - n**2)
        dz = d * (h_prev - n) * z * (1 - z)
        dr = dn * q * r * (1 - r)
        from_x = np.concatenate([dr, dz, dn], axis=1)
        from_h = np.concatenate([dr, dz, dn * r], axis=1)
        dw_ih += from_x.T @ x_t
        dw_hh += from_h.T @ h_prev
        db_ih += from_x.sum(0)
        db_hh += from_h.sum(0)
        dxs.append(from_x @ w_ih)
        dh[:bt] = d * z + from_h @ w_hh
        end -= bt
    return {
        "x": np.concatenate(dxs[::-1]), "h_0": dh,
        "w_ih": dw_ih, "w_hh": dw_hh, "b_ih": db_ih, "b_hh": db_hh,
    }


def verify_gru() -> None:
    rng = np.random.default_rng(4)
    for batch_sizes, n_in, n_h in (([3, 3, 2, 1], 4, 5), ([1], 2, 1), ([2, 1, 1], 1, 3)):
        tokens, batch = sum(batch_sizes), batch_sizes[0]
        args = {
            "x": rng.normal(size=(tokens, n_in)),
            "h_0": rng.normal(size=(batch, n_h)),
            "w_ih": rng.normal(size=(3 * n_h, n_in)),
            "w_hh": rng.normal(size=(3 * n_h, n_h)),
            "b_ih": rng.normal(size=3 * n_h),
            "b_hh": rng.normal(size=3 * n_h),
        }
        gy, gh = rng.normal(size=(tokens, n_h)), rng.normal(size=(batch, n_h))

        def loss(args: dict, gy=gy, gh=gh, batch_sizes=batch_sizes) -> float:
            y, h_n, _ = packed_gru_forward(args["x"], batch_sizes, *list(args.values())[1:])
            return float((y * gy).sum() + (h_n * gh).sum())

        tape = packed_gru_forward(args["x"], batch_sizes, *list(args.values())[1:])[2]
        grads = packed_gru_backward(gy, gh, tape, args["w_ih"], args["w_hh"])
        for name, value in args.items():
            num = numerical_grad(lambda v, name=name, args=args: loss({**args, name: v}), value)
            err = np.abs(num - grads[name]).max()
            assert err < 1e-7, f"GRU {name} grad mismatch: {err}"
    print("  [PASS] Packed GRU forward + backward matches finite differences")


# ---------------------------------------------------------------------------
# 6. Stacked Bidirectional GRU Reference (Forward + Backward)
# ---------------------------------------------------------------------------


def reversed_rows(batch_sizes: list[int]) -> np.ndarray:
    """Row of a packed batch that takes the place of each row when every sequence is reversed."""
    rows = [(b, t) for t, size in enumerate(batch_sizes) for b in range(size)]
    length = [sum(size > b for size in batch_sizes) for b in range(batch_sizes[0])]
    return np.array([rows.index((b, length[b] - 1 - t)) for b, t in rows])


def stacked_gru_forward(
    x: np.ndarray, batch_sizes: list[int], cells: list[list[np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, list]:
    """``cells`` are ``(h_0, w_ih, w_hh, b_ih, b_hh)`` per layer, forward direction first."""
    rows, finals, tapes = reversed_rows(batch_sizes), [], []
    for k in range(0, len(cells), 2):
        y_f, h_f, tape_f = packed_gru_forward(x, batch_sizes, *cells[k])
        y_b, h_b, tape_b = packed_gru_forward(x[rows], batch_sizes, *cells[k + 1])
        x = np.concatenate([y_f, y_b[rows]], axis=1)
        finals += [h_f, h_b]
        tapes += [tape_f, tape_b]
    return x, np.stack(finals), tapes


def verify_stacked_gru() -> None:
    rng = np.random.default_rng(5)
    batch_sizes, n_in, n_h, names = [3, 2, 2, 1], 2, 3, ("h_0", "w_ih", "w_hh", "b_ih", "b_hh")
    rows = reversed_rows(batch_sizes)
    assert (rows[rows] == np.arange(len(rows))).all(), "reversing twice must change nothing"
    x = rng.normal(size=(sum(batch_sizes), n_in))
    cells = []
    for width in (n_in, n_in, 2 * n_h, 2 * n_h):
        sizes = ((3, n_h), (3 * n_h, width), (3 * n_h, n_h), (3 * n_h,), (3 * n_h,))
        cells.append([rng.normal(size=size) for size in sizes])
    gy, gh = rng.normal(size=(len(x), 2 * n_h)), rng.normal(size=(4, 3, n_h))

    def loss(x: np.ndarray, cells: list[list[np.ndarray]]) -> float:
        y, h_n, _ = stacked_gru_forward(x, batch_sizes, cells)
        return float((y * gy).sum() + (h_n * gh).sum())

    tapes = stacked_gru_forward(x, batch_sizes, cells)[2]
    grad, grads = gy, {}
    for k in (2, 0):
        w_f, w_b = cells[k][1:3], cells[k + 1][1:3]
        grads[k] = packed_gru_backward(grad[:, :n_h], gh[k], tapes[k], *w_f)
        grads[k + 1] = packed_gru_backward(grad[rows][:, n_h:], gh[k + 1], tapes[k + 1], *w_b)
        grad = grads[k]["x"] + grads[k + 1]["x"][rows]
    assert np.abs(numerical_grad(lambda v: loss(v, cells), x) - grad).max() < 1e-7, "x"
    for k, cell in enumerate(cells):
        for j, name in enumerate(names):
            def moved(v: np.ndarray, k: int = k, j: int = j) -> float:
                new = [list(c) for c in cells]
                new[k][j] = v
                return loss(x, new)

            err = np.abs(numerical_grad(moved, cell[j]) - grads[k][name]).max()
            assert err < 1e-7, f"stacked GRU cell {k} {name} grad mismatch: {err}"
    print("  [PASS] Stacked bidirectional GRU forward + backward matches finite differences")


if __name__ == "__main__":
    print("=== Step 1: Plain NumPy (float64) Reference & Finite-Difference Checks ===")
    verify_rnn()
    verify_activations()
    verify_csr_sampling()
    verify_lstm()
    verify_gru()
    verify_stacked_gru()
    print("=== All Step 1 NumPy Checks PASSED ===")
