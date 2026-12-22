# SPDX-License-Identifier: MIT OR Apache-2.0
"""PyTorch autograd functions and drop-in nn.Module wrappers backed by alrust."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.nn.utils.rnn import PackedSequence

from . import _alrust_rs, _raw, router
from ._device import resolve_device_mode
from .gru import AlRustGRU
from .lstm import AlRustLSTM

GemmBackend = Literal["auto", "faer", "matrixmultiply"]
ActivationApprox = Literal["none", "tanh"]


def _to_numpy_cpu(t: torch.Tensor) -> np.ndarray:
    """Zero-copy NumPy view for contiguous CPU float32/float64 tensors."""
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"alrust supports float32 and float64 tensors, got {t.dtype}")
    return t.detach().contiguous().numpy()


def _packed_rnn_pytorch_ref(
    x_packed: torch.Tensor,
    batch_sizes: torch.Tensor,
    h_0: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor | None,
    b_hh: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch fallback matching packed tanh RNN semantics on any device."""
    t_max = int(batch_sizes.numel())
    B, H = h_0.shape
    if t_max == 0:
        return x_packed.new_empty((0, H)), h_0.new_empty((0, H))

    x_proj = F.linear(x_packed, w_ih, b_ih)
    h_prev = h_0
    y_chunks: list[torch.Tensor] = []
    h_n_parts: list[torch.Tensor | None] = [None] * B
    offset = 0
    bs_list = [int(v) for v in batch_sizes.tolist()]
    for t_idx, bt in enumerate(bs_list):
        next_bt = bs_list[t_idx + 1] if t_idx + 1 < t_max else 0
        h_t = torch.tanh(x_proj[offset : offset + bt] + F.linear(h_prev[:bt], w_hh, b_hh))
        y_chunks.append(h_t)
        if bt > next_bt:
            for row in range(next_bt, bt):
                h_n_parts[row] = h_t[row]
        h_prev = h_t
        offset += bt
    h_n = torch.stack([p for p in h_n_parts if p is not None], dim=0)
    return torch.cat(y_chunks, dim=0), h_n


def _native_rnn_tanh(
    data: torch.Tensor,
    batch_sizes: torch.Tensor,
    h_0: torch.Tensor,
    weights: list[torch.Tensor],
    has_bias: bool,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch's own fused tanh RNN (cuDNN on CUDA) on packed data; what ``nn.RNN`` calls."""
    y, h_n = torch._VF.rnn_tanh(  # type: ignore[attr-defined]
        data, batch_sizes, h_0.unsqueeze(0), weights, has_bias, 1, 0.0, training, False
    )
    return y, h_n.squeeze(0)


class _PackedTanhRNNFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        x_packed: torch.Tensor,
        batch_sizes: torch.Tensor,
        h_0: torch.Tensor,
        w_ih: torch.Tensor,
        w_hh: torch.Tensor,
        b_ih: torch.Tensor | None,
        b_hh: torch.Tensor | None,
        backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs_cpu = batch_sizes.detach().to(device="cpu", dtype=torch.int64).contiguous()
        x, h0, wih, whh = (_raw.plain(t) for t in (x_packed, h_0, w_ih, w_hh))
        bih, bhh = (None if b is None else _raw.plain(b) for b in (b_ih, b_hh))
        _raw.require_direct(x, h0, wih, whh, bih, bhh)
        y_packed, h_n = _raw.rnn_forward(x, bs_cpu, h0, wih, whh, bih, bhh, backend)

        ctx.backend = backend  # type: ignore[attr-defined]
        ctx.save_for_backward(x_packed, y_packed, bs_cpu, h_0, w_ih, w_hh)
        return y_packed, h_n

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator]
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_y_packed: torch.Tensor | None,
        grad_h_n: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor | None,
        None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
    ]:
        x_packed, y_packed, bs_cpu, h_0, w_ih, w_hh = ctx.saved_tensors  # type: ignore[attr-defined]
        gy = grad_y_packed if grad_y_packed is not None else torch.zeros_like(y_packed)
        ghn = grad_h_n if grad_h_n is not None else torch.zeros_like(h_0)

        needs = ctx.needs_input_grad
        tensors = [_raw.plain(t) for t in (gy, ghn, x_packed, y_packed, h_0, w_ih, w_hh)]
        _raw.require_direct(*tensors)
        dx, dh0, dw_ih, dw_hh, db = _raw.rnn_backward(
            *tensors[:4],
            bs_cpu,
            *tensors[4:],
            (needs[0], needs[2], needs[3], needs[4], needs[5] or needs[6]),
            ctx.backend,  # type: ignore[attr-defined]
        )
        db_ih = db if needs[5] else None
        # Both biases have the same gradient; they must not share memory.
        db_hh = None if db is None or not needs[6] else (db.clone() if needs[5] else db)
        return dx, None, dh0, dw_ih, dw_hh, db_ih, db_hh, None


def packed_tanh_rnn(
    x_packed: torch.Tensor,
    batch_sizes: torch.Tensor,
    h_0: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_ih: torch.Tensor | None = None,
    b_hh: torch.Tensor | None = None,
    backend: GemmBackend = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run packed variable-length tanh RNN with PyTorch autograd support."""
    mode, orig_device = resolve_device_mode(
        (x_packed, h_0, w_ih, w_hh, b_ih, b_hh), "packed_tanh_rnn"
    )
    if mode == "fallback":
        return _packed_rnn_pytorch_ref(x_packed, batch_sizes, h_0, w_ih, w_hh, b_ih, b_hh)
    if mode == "copy_to_cpu":
        y, hn = _PackedTanhRNNFn.apply(
            x_packed.cpu(),
            batch_sizes.cpu(),
            h_0.cpu(),
            w_ih.cpu(),
            w_hh.cpu(),
            b_ih.cpu() if b_ih is not None else None,
            b_hh.cpu() if b_hh is not None else None,
            backend,
        )
        return y.to(orig_device), hn.to(orig_device)
    return _PackedTanhRNNFn.apply(x_packed, batch_sizes, h_0, w_ih, w_hh, b_ih, b_hh, backend)  # type: ignore[return-value]


class _ActivationFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        kind: str,
    ) -> torch.Tensor:
        ctx.kind = kind  # type: ignore[attr-defined]
        ctx.save_for_backward(x)
        x = _raw.plain(x)
        _raw.require_direct(x)
        return _raw.activation_forward(kind, x)

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator]
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None]:
        (x,) = ctx.saved_tensors  # type: ignore[attr-defined]
        if grad_out is None or not ctx.needs_input_grad[0]:
            return None, None
        x, grad_out = _raw.plain(x), _raw.plain(grad_out)
        _raw.require_direct(x, grad_out)
        return _raw.activation_backward(ctx.kind, x, grad_out), None  # type: ignore[attr-defined]


ActivationPolicy = Literal["auto", "rust"]

_activation_policy: ActivationPolicy = "auto"


def set_activation_policy(policy: ActivationPolicy) -> None:
    """Choose how GELU, SiLU and Mish run on CPU.

    - ``"auto"`` (default): Rust where it is at least 1.3x faster than PyTorch, the PyTorch op
      elsewhere; see :mod:`alrust.router`.
    - ``"rust"``: always the Rust kernel (for benchmarks and tests).
    """
    global _activation_policy
    if policy not in ("auto", "rust"):
        raise ValueError(f"invalid activation policy {policy!r}; expected 'auto' or 'rust'")
    _activation_policy = policy


def get_activation_policy() -> ActivationPolicy:
    """Return the active activation policy."""
    return _activation_policy


def rust_activation(x: torch.Tensor, kind: str) -> torch.Tensor:
    """Activation ``kind`` in Rust, whatever the routing says. Used by the router's calibration."""
    if x.requires_grad and torch.is_grad_enabled():
        return _ActivationFn.apply(x, kind)  # type: ignore[no-any-return, no-untyped-call]
    return _raw.activation_forward(kind, _raw.plain(x))


def _run_activation(
    x: torch.Tensor, kind: str, torch_fallback: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    needs_grad = x.requires_grad and torch.is_grad_enabled()
    if (
        _activation_policy == "auto"
        and x.is_cpu
        and not router.use_rust_activation(kind, x.numel(), needs_grad)
    ):
        return torch_fallback(x)
    if not needs_grad and _raw.direct(x):
        return _raw.activation_forward(kind, x)
    mode, orig_device = resolve_device_mode((x,), f"alrust.{kind}")
    if mode == "fallback":
        return torch_fallback(x)
    if mode == "copy_to_cpu":
        out = _ActivationFn.apply(x.cpu(), kind)
        return out.to(orig_device)
    return _ActivationFn.apply(x, kind)  # type: ignore[return-value]


def gelu(x: torch.Tensor, approximate: ActivationApprox = "none") -> torch.Tensor:
    """GELU activation (`approximate='none'` or `'tanh'`)."""
    if approximate == "none":
        return _run_activation(x, "gelu_exact", lambda t: F.gelu(t, approximate="none"))
    if approximate == "tanh":
        return _run_activation(x, "gelu_tanh", lambda t: F.gelu(t, approximate="tanh"))
    raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU (Swish) activation."""
    return _run_activation(x, "silu", F.silu)


def mish(x: torch.Tensor) -> torch.Tensor:
    """Mish activation."""
    return _run_activation(x, "mish", F.mish)


class AlRustGELU(nn.Module):
    """Drop-in replacement for ``torch.nn.GELU``."""

    def __init__(self, approximate: ActivationApprox = "none") -> None:
        super().__init__()
        if approximate not in ("none", "tanh"):
            raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")
        self.approximate = approximate

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return gelu(input, approximate=self.approximate)


class AlRustSiLU(nn.Module):
    """Drop-in replacement for ``torch.nn.SiLU``."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return silu(input)


class AlRustMish(nn.Module):
    """Drop-in replacement for ``torch.nn.Mish``."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return mish(input)


def _batch_sizes_tensor(steps: tuple[int, int] | torch.Tensor) -> torch.Tensor:
    if isinstance(steps, torch.Tensor):
        return steps
    return torch.full((steps[0],), steps[1], dtype=torch.int64)


class AlRustRNN(nn.Module):
    """Drop-in replacement for single-layer unidirectional tanh ``torch.nn.RNN``."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        nonlinearity: Literal["tanh", "relu"] = "tanh",
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: GemmBackend = "auto",
    ) -> None:
        super().__init__()
        if num_layers != 1 or bidirectional or nonlinearity != "tanh":
            raise NotImplementedError(
                "Phase 1 AlRustRNN supports num_layers=1, bidirectional=False, nonlinearity='tanh' "
                "(multi-layer/bidirectional planned for Phase 2)."
            )
        if dropout != 0.0:
            raise ValueError("dropout is not applied on num_layers=1")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.nonlinearity = nonlinearity
        self.bias = bias
        self.batch_first = batch_first
        self.dropout = float(dropout)
        self.bidirectional = bidirectional
        self.backend = backend

        self.weight_ih_l0 = nn.Parameter(torch.empty((hidden_size, input_size), **factory_kwargs))
        self.weight_hh_l0 = nn.Parameter(torch.empty((hidden_size, hidden_size), **factory_kwargs))
        if bias:
            self.bias_ih_l0 = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
            self.bias_hh_l0 = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        else:
            self.register_parameter("bias_ih_l0", None)
            self.register_parameter("bias_hh_l0", None)

        self._prepared_cache: _alrust_rs.PreparedRnn | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.hidden_size) if self.hidden_size > 0 else 0.0
        for param in self.parameters():
            nn.init.uniform_(param, -stdv, stdv)
        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._prepared_cache = None

    def __getstate__(self) -> dict[str, Any]:
        # The cache is a native object that cannot be pickled; it is rebuilt on the next call.
        # This is what makes copy.deepcopy, torch.save(module) and DataLoader workers safe.
        state = self.__dict__.copy()
        state["_prepared_cache"] = None
        return state

    def _get_prepared(self) -> _alrust_rs.PreparedRnn:
        # Validity is checked by value: PyTorch's version counter does not see writes made
        # through `param.data`, dtype changes via `.double()`, or tensors made in inference_mode.
        weights = (
            _to_numpy_cpu(self.weight_ih_l0),
            _to_numpy_cpu(self.weight_hh_l0),
            _to_numpy_cpu(self.bias_ih_l0) if self.bias_ih_l0 is not None else None,
            _to_numpy_cpu(self.bias_hh_l0) if self.bias_hh_l0 is not None else None,
        )
        cache = self._prepared_cache
        if cache is None or not cache.matches(*weights):
            cache = _alrust_rs.PreparedRnn(*weights)
            self._prepared_cache = cache
        return cache

    def _check_input_size(self, x: torch.Tensor) -> None:
        if x.shape[-1] != self.input_size:
            raise ValueError(f"expected input_size {self.input_size}, got {x.shape[-1]}")

    def _check_hx(self, hx: torch.Tensor, batch: int) -> torch.Tensor:
        expected = (1, batch, self.hidden_size)
        if tuple(hx.shape) != expected:
            raise ValueError(f"expected hx of shape {expected}, got {tuple(hx.shape)}")
        return hx.squeeze(0)

    def _run_packed(
        self,
        x_data: torch.Tensor,
        steps: tuple[int, int] | torch.Tensor,
        h_0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run packed data. ``steps`` is ``(T, B)`` or packed batch sizes; ``h_0=None`` is zero."""
        w_ih, w_hh = self.weight_ih_l0, self.weight_hh_l0
        b_ih, b_hh = self.bias_ih_l0, self.bias_hh_l0

        if (
            isinstance(steps, tuple)
            and self.backend == "auto"
            and x_data.is_cpu
            and x_data.dtype == w_ih.dtype
            and not router.use_rust_rnn(
                *steps, self.hidden_size, torch.is_grad_enabled() and self._any_grad(x_data, h_0)
            )
        ):
            if h_0 is None:
                h_0 = x_data.new_zeros((steps[1], self.hidden_size))
            return _native_rnn_tanh(
                x_data,
                _batch_sizes_tensor(steps),
                h_0,
                list(self.parameters()),
                self.bias,
                self.training,
            )

        # Inference on ordinary CPU tensors goes straight to the kernel.
        if not torch.is_grad_enabled() and _raw.all_direct(x_data, h_0, w_ih, w_hh, b_ih, b_hh):
            if self.backend == "auto":
                return _raw.rnn_forward(x_data, steps, h_0, w_ih, w_hh, b_ih, b_hh, self.backend)
            return self._run_prepared(x_data, steps, h_0)

        batch_sizes = _batch_sizes_tensor(steps)
        if h_0 is None:
            h_0 = x_data.new_zeros((int(batch_sizes[0]), self.hidden_size))
        weights: list[torch.Tensor] = [w_ih, w_hh]
        if b_ih is not None and b_hh is not None:
            weights += [b_ih, b_hh]
        if all(t.device.type == "cpu" for t in (x_data, h_0, *weights)):
            if x_data.dtype != w_ih.dtype:
                raise TypeError(
                    f"input dtype {x_data.dtype} does not match module dtype {w_ih.dtype}"
                )
        else:
            mode, _ = resolve_device_mode((x_data, h_0, *weights), "AlRustRNN")
            if mode == "fallback":
                return _native_rnn_tanh(
                    x_data, batch_sizes, h_0, weights, len(weights) == 4, self.training
                )
        return packed_tanh_rnn(
            x_data, batch_sizes, h_0, w_ih, w_hh, b_ih, b_hh, backend=self.backend
        )

    def _any_grad(self, *inputs: torch.Tensor | None) -> bool:
        return any(t is not None and t.requires_grad for t in (*inputs, *self.parameters()))

    def forward_jagged(
        self, values: torch.Tensor, lengths: torch.Tensor, hx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run variable-length sequences without padding them or building a ``PackedSequence``.

        ``values`` is ``[sum(lengths), input_size]``: the sequences one after another, in any order
        (the layout of ``torch.cat(sequences)`` and of a jagged ``torch.nested`` tensor).
        Returns the outputs in the same layout and ``h_n`` of shape
        ``[1, len(lengths), hidden_size]`` in the order of ``lengths``.
        """
        if values.dim() != 2 or lengths.dim() != 1:
            raise ValueError("expected values of shape [tokens, input_size] and 1D lengths")
        self._check_input_size(values)
        lengths = lengths.detach().to(device="cpu", dtype=torch.int64).contiguous()
        n = lengths.numel()
        if n == 0 or int(lengths.sum()) != values.shape[0]:
            raise ValueError(
                f"lengths must be non-empty and sum to {values.shape[0]}, the rows of values"
            )
        h_0 = None if hx is None else self._check_hx(hx, n)
        weights = (self.weight_ih_l0, self.weight_hh_l0, self.bias_ih_l0, self.bias_hh_l0)
        if not torch.is_grad_enabled() and _raw.all_direct(values, h_0, *weights):
            y, h_n = _raw.rnn_forward_jagged(values, lengths, h_0, *weights, self.backend)
            return y, h_n.unsqueeze(0)

        gather, scatter, batch_sizes, order = _raw.jagged_layout(lengths)
        dev = values.device
        x_data = values.index_select(0, gather.to(dev))
        if h_0 is not None:
            h_0 = h_0.index_select(0, order.to(dev))
        y_packed, h_n_packed = self._run_packed(x_data, batch_sizes, h_0)
        h_n = h_n_packed.index_select(0, torch.argsort(order).to(dev))
        return y_packed.index_select(0, scatter.to(dev)), h_n.unsqueeze(0)

    def _run_prepared(
        self,
        x_data: torch.Tensor,
        steps: tuple[int, int] | torch.Tensor,
        h_0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference with cached pre-transposed weights (explicit ``backend`` choices only)."""
        batch_sizes = _batch_sizes_tensor(steps)
        if h_0 is None:
            h_0 = x_data.new_zeros((int(batch_sizes[0]), self.hidden_size))
        if x_data.dtype != self.weight_ih_l0.dtype:
            raise TypeError("input dtype does not match module dtype")
        y_np, hn_np = self._get_prepared().forward(
            _to_numpy_cpu(x_data), batch_sizes.numpy(), _to_numpy_cpu(h_0), self.backend
        )
        return torch.from_numpy(y_np), torch.from_numpy(hn_np)

    def load_from_torch(self, torch_rnn: nn.RNN) -> AlRustRNN:
        """Copy parameters from a compatible ``torch.nn.RNN`` module."""
        self.load_state_dict(torch_rnn.state_dict(), strict=True)
        self._invalidate_cache()
        return self

    @classmethod
    def from_torch(cls, torch_rnn: nn.RNN, backend: GemmBackend = "auto") -> AlRustRNN:
        """Construct an ``AlRustRNN`` initialized from an existing ``torch.nn.RNN``."""
        has_bias = hasattr(torch_rnn, "bias_ih_l0") and torch_rnn.bias_ih_l0 is not None
        inst = cls(
            input_size=torch_rnn.input_size,
            hidden_size=torch_rnn.hidden_size,
            num_layers=torch_rnn.num_layers,
            nonlinearity=torch_rnn.nonlinearity,  # type: ignore[arg-type]
            bias=has_bias,
            batch_first=torch_rnn.batch_first,
            dropout=torch_rnn.dropout,
            bidirectional=torch_rnn.bidirectional,
            device=torch_rnn.weight_ih_l0.device,
            dtype=torch_rnn.weight_ih_l0.dtype,
            backend=backend,
        )
        return inst.load_from_torch(torch_rnn)

    def forward(
        self,
        input: torch.Tensor | PackedSequence,
        hx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | PackedSequence, torch.Tensor]:
        if isinstance(input, PackedSequence):
            x_data, batch_sizes, sorted_indices, unsorted_indices = input
            self._check_input_size(x_data)
            B = int(batch_sizes[0])
            h_0 = None
            if hx is not None:
                h_0 = self._check_hx(hx, B)
                if sorted_indices is not None:
                    h_0 = h_0.index_select(0, sorted_indices.to(h_0.device))
            y_data, h_n_2d = self._run_packed(x_data, batch_sizes, h_0)
            if unsorted_indices is not None:
                h_n_2d = h_n_2d.index_select(0, unsorted_indices.to(h_n_2d.device))
            out_packed = PackedSequence(y_data, batch_sizes, sorted_indices, unsorted_indices)
            return out_packed, h_n_2d.unsqueeze(0)

        if input.dim() == 2:
            # Unbatched [T, I] input, as in nn.RNN: run as a batch of one, then drop that axis.
            batch_dim = 0 if self.batch_first else 1
            hx_b = None if hx is None else hx.unsqueeze(1)
            out_b, h_n_b = self.forward(input.unsqueeze(batch_dim), hx_b)
            assert isinstance(out_b, torch.Tensor)
            return out_b.squeeze(batch_dim), h_n_b.squeeze(1)
        if input.dim() != 3:
            raise ValueError(f"expected 2D or 3D input tensor, got {tuple(input.shape)}")
        self._check_input_size(input)
        x_tb = input.transpose(0, 1) if self.batch_first else input
        T, B, in_dim = x_tb.shape
        if T == 0:
            raise ValueError("expected sequence length > 0")
        x_data = x_tb.reshape(T * B, in_dim)
        h_0 = None if hx is None else self._check_hx(hx, B)
        if B == 0:
            y_data = F.linear(x_data, self.weight_ih_l0)
            h_n_2d = x_data.new_zeros((0, self.hidden_size)) if h_0 is None else h_0
        else:
            y_data, h_n_2d = self._run_packed(x_data, (T, B), h_0)

        y_tb = y_data.reshape(T, B, self.hidden_size)
        out = y_tb.transpose(0, 1).contiguous() if self.batch_first else y_tb
        return out, h_n_2d.unsqueeze(0)


# The same classes under PyTorch's names: ``alrust.nn.LSTM`` is ``alrust.AlRustLSTM``.
GELU = AlRustGELU
GRU = AlRustGRU
LSTM = AlRustLSTM
Mish = AlRustMish
RNN = AlRustRNN
SiLU = AlRustSiLU

# Layers PyTorch does not have (alrust/cells.py).
from .activation import CELU as CELU  # noqa: E402
from .activation import ELU as ELU  # noqa: E402
from .activation import SELU as SELU  # noqa: E402
from .activation import GumbelSoftmax as GumbelSoftmax  # noqa: E402
from .activation import Hardsigmoid as Hardsigmoid  # noqa: E402
from .activation import Hardswish as Hardswish  # noqa: E402
from .activation import LeakyReLU as LeakyReLU  # noqa: E402
from .activation import LogSigmoid as LogSigmoid  # noqa: E402
from .activation import LogSoftmax as LogSoftmax  # noqa: E402
from .activation import PReLU as PReLU  # noqa: E402
from .activation import ReLU as ReLU  # noqa: E402
from .activation import Sigmoid as Sigmoid  # noqa: E402
from .activation import Softmax as Softmax  # noqa: E402
from .activation import Softplus as Softplus  # noqa: E402
from .activation import Softsign as Softsign  # noqa: E402
from .activation import Tanh as Tanh  # noqa: E402
from .activation import celu as celu  # noqa: E402
from .activation import elu as elu  # noqa: E402
from .activation import gumbel_softmax as gumbel_softmax  # noqa: E402
from .activation import hardsigmoid as hardsigmoid  # noqa: E402
from .activation import hardswish as hardswish  # noqa: E402
from .activation import leaky_relu as leaky_relu  # noqa: E402
from .activation import log_softmax as log_softmax  # noqa: E402
from .activation import logsigmoid as logsigmoid  # noqa: E402
from .activation import prelu as prelu  # noqa: E402
from .activation import relu as relu  # noqa: E402
from .activation import selu as selu  # noqa: E402
from .activation import sigmoid as sigmoid  # noqa: E402
from .activation import softmax as softmax  # noqa: E402
from .activation import softplus as softplus  # noqa: E402
from .activation import softsign as softsign  # noqa: E402
from .activation import tanh as tanh  # noqa: E402
from .cells import LRU as LRU  # noqa: E402
from .cells import QRNN as QRNN  # noqa: E402
from .cells import RGLRU as RGLRU  # noqa: E402
from .cells import SRU as SRU  # noqa: E402
from .cells import IndRNN as IndRNN  # noqa: E402
from .cells import MinGRU as MinGRU  # noqa: E402
from .cells import MinLSTM as MinLSTM  # noqa: E402
from .glu import GLU as GLU  # noqa: E402
from .glu import GeGLU as GeGLU  # noqa: E402
from .glu import ReGLU as ReGLU  # noqa: E402
from .glu import SwiGLU as SwiGLU  # noqa: E402
from .glu import geglu as geglu  # noqa: E402
from .glu import glu as glu  # noqa: E402
from .glu import reglu as reglu  # noqa: E402
from .glu import swiglu as swiglu  # noqa: E402
from .loss import BarlowTwinsLoss as BarlowTwinsLoss  # noqa: E402
from .loss import BCELoss as BCELoss  # noqa: E402
from .loss import BCEWithLogitsLoss as BCEWithLogitsLoss  # noqa: E402
from .loss import CosineEmbeddingLoss as CosineEmbeddingLoss  # noqa: E402
from .loss import CrossEntropyLoss as CrossEntropyLoss  # noqa: E402
from .loss import CTCLoss as CTCLoss  # noqa: E402
from .loss import DiceLoss as DiceLoss  # noqa: E402
from .loss import DINOLoss as DINOLoss  # noqa: E402
from .loss import FocalLoss as FocalLoss  # noqa: E402
from .loss import GaussianNLLLoss as GaussianNLLLoss  # noqa: E402
from .loss import HingeEmbeddingLoss as HingeEmbeddingLoss  # noqa: E402
from .loss import HuberLoss as HuberLoss  # noqa: E402
from .loss import InfoNCELoss as InfoNCELoss  # noqa: E402
from .loss import IoULoss as IoULoss  # noqa: E402
from .loss import JaccardLoss as JaccardLoss  # noqa: E402
from .loss import KLDivLoss as KLDivLoss  # noqa: E402
from .loss import L1Loss as L1Loss  # noqa: E402
from .loss import MarginRankingLoss as MarginRankingLoss  # noqa: E402
from .loss import MSELoss as MSELoss  # noqa: E402
from .loss import MultiLabelSoftMarginLoss as MultiLabelSoftMarginLoss  # noqa: E402
from .loss import MultiMarginLoss as MultiMarginLoss  # noqa: E402
from .loss import NLLLoss as NLLLoss  # noqa: E402
from .loss import PoissonNLLLoss as PoissonNLLLoss  # noqa: E402
from .loss import QuantileLoss as QuantileLoss  # noqa: E402
from .loss import SmoothL1Loss as SmoothL1Loss  # noqa: E402
from .loss import TripletMarginLoss as TripletMarginLoss  # noqa: E402
from .loss import TverskyLoss as TverskyLoss  # noqa: E402
from .loss import VICRegLoss as VICRegLoss  # noqa: E402
from .loss import barlow_twins_loss as barlow_twins_loss  # noqa: E402
from .loss import binary_cross_entropy as binary_cross_entropy  # noqa: E402
from .loss import binary_cross_entropy_with_logits as binary_cross_entropy_with_logits  # noqa: E402
from .loss import cosine_embedding_loss as cosine_embedding_loss  # noqa: E402
from .loss import cross_entropy as cross_entropy  # noqa: E402
from .loss import ctc_loss as ctc_loss  # noqa: E402
from .loss import dice_loss as dice_loss  # noqa: E402
from .loss import dino_center_update as dino_center_update  # noqa: E402
from .loss import dino_loss as dino_loss  # noqa: E402
from .loss import focal_loss as focal_loss  # noqa: E402
from .loss import gaussian_nll_loss as gaussian_nll_loss  # noqa: E402
from .loss import hinge_embedding_loss as hinge_embedding_loss  # noqa: E402
from .loss import huber_loss as huber_loss  # noqa: E402
from .loss import info_nce_loss as info_nce_loss  # noqa: E402
from .loss import iou_loss as iou_loss  # noqa: E402
from .loss import jaccard_loss as jaccard_loss  # noqa: E402
from .loss import kl_div as kl_div  # noqa: E402
from .loss import l1_loss as l1_loss  # noqa: E402
from .loss import margin_ranking_loss as margin_ranking_loss  # noqa: E402
from .loss import mse_loss as mse_loss  # noqa: E402
from .loss import multi_margin_loss as multi_margin_loss  # noqa: E402
from .loss import multilabel_soft_margin_loss as multilabel_soft_margin_loss  # noqa: E402
from .loss import nll_loss as nll_loss  # noqa: E402
from .loss import pinball_loss as pinball_loss  # noqa: E402
from .loss import poisson_nll_loss as poisson_nll_loss  # noqa: E402
from .loss import quantile_loss as quantile_loss  # noqa: E402
from .loss import sigmoid_focal_loss as sigmoid_focal_loss  # noqa: E402
from .loss import smooth_l1_loss as smooth_l1_loss  # noqa: E402
from .loss import triplet_margin_loss as triplet_margin_loss  # noqa: E402
from .loss import tversky_loss as tversky_loss  # noqa: E402
from .loss import vicreg_loss as vicreg_loss  # noqa: E402
from .norm import BatchNorm1d as BatchNorm1d  # noqa: E402
from .norm import BatchNorm2d as BatchNorm2d  # noqa: E402
from .norm import BatchNorm3d as BatchNorm3d  # noqa: E402
from .norm import Dropout as Dropout  # noqa: E402
from .norm import DropPath as DropPath  # noqa: E402
from .norm import GroupNorm as GroupNorm  # noqa: E402
from .norm import InstanceNorm1d as InstanceNorm1d  # noqa: E402
from .norm import InstanceNorm2d as InstanceNorm2d  # noqa: E402
from .norm import InstanceNorm3d as InstanceNorm3d  # noqa: E402
from .norm import LayerNorm as LayerNorm  # noqa: E402
from .norm import LocalResponseNorm as LocalResponseNorm  # noqa: E402
from .norm import StochasticDepth as StochasticDepth  # noqa: E402
from .norm import batch_norm as batch_norm  # noqa: E402
from .norm import drop_path as drop_path  # noqa: E402
from .norm import dropout as dropout  # noqa: E402
from .norm import group_norm as group_norm  # noqa: E402
from .norm import instance_norm as instance_norm  # noqa: E402
from .norm import layer_norm as layer_norm  # noqa: E402
from .norm import local_response_norm as local_response_norm  # noqa: E402
from .norm import spectral_norm as spectral_norm  # noqa: E402
from .norm import spectral_norm_weight as spectral_norm_weight  # noqa: E402
from .norm import stochastic_depth as stochastic_depth  # noqa: E402
from .norm import weight_norm as weight_norm  # noqa: E402
from .norm import weight_norm_weight as weight_norm_weight  # noqa: E402
from .rms_norm import RMSNorm as RMSNorm  # noqa: E402
from .rms_norm import rms_norm as rms_norm  # noqa: E402
from .sparsemax import Sparsemax as Sparsemax  # noqa: E402
from .sparsemax import sparsemax as sparsemax  # noqa: E402
