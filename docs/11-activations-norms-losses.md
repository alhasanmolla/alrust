# 11. Activations, normalizations and losses

**You need:** an activation, normalization, dropout variant or loss of a model, with the same call as PyTorch.

alrust has every activation, normalization and loss of its research list (section 2.13) in three modules, and all of
them in `alrust.nn` too:

| Module | What is in it |
| :--- | :--- |
| `alrust.activation` | `relu`, `leaky_relu`, `prelu`, `elu`, `selu`, `celu`, `hardswish`, `hardsigmoid`, `softplus`, `softsign`, `tanh`, `sigmoid`, `logsigmoid`, `softmax`, `log_softmax`, `gumbel_softmax`, and a module for each (`ReLU`, `PReLU`, `Softmax`, ...) |
| `alrust.norm` | `layer_norm`, `batch_norm`, `group_norm`, `instance_norm`, `local_response_norm`, `weight_norm`, `spectral_norm`, `dropout`, `drop_path`, `stochastic_depth`, and the modules `LayerNorm`, `BatchNorm1d/2d/3d`, `GroupNorm`, `InstanceNorm1d/2d/3d`, `LocalResponseNorm`, `Dropout`, `DropPath`, `StochasticDepth` |
| `alrust.loss` | `cross_entropy`, `nll_loss`, `kl_div`, `binary_cross_entropy` (and `_with_logits`), `mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `focal_loss`, `sigmoid_focal_loss`, `dice_loss`, `jaccard_loss` (`iou_loss`), `tversky_loss`, `info_nce_loss`, `triplet_margin_loss`, `margin_ranking_loss`, `cosine_embedding_loss`, `ctc_loss`, `quantile_loss` (`pinball_loss`), `hinge_embedding_loss`, `multi_margin_loss`, `multilabel_soft_margin_loss`, `poisson_nll_loss`, `gaussian_nll_loss`, `vicreg_loss`, `barlow_twins_loss`, `dino_loss`, and a module for each |

Where PyTorch has the operation, alrust's takes the same arguments and gives the same result. The others follow the paper
or library named in their help text (`help(alrust.loss.dice_loss)`).

```python
import torch
import torch.nn.functional as F

import alrust

torch.manual_seed(0)
logits = torch.randn(8, 5, requires_grad=True)
target = torch.randint(0, 5, (8,))
loss = alrust.loss.cross_entropy(logits, target, label_smoothing=0.1)
want = F.cross_entropy(logits, target, label_smoothing=0.1)
print(torch.allclose(loss, want))
```

```text
True
```

The modules keep PyTorch's parameters and buffers, so a `state_dict` moves between the two:

```python
norm = alrust.nn.BatchNorm2d(3)
norm.load_state_dict(torch.nn.BatchNorm2d(3).state_dict())
print(sorted(norm.state_dict()))
```

```text
['bias', 'num_batches_tracked', 'running_mean', 'running_var', 'weight']
```

## Losses PyTorch does not have

```python
p = torch.rand(2, 1, 4, 4)
t = (torch.rand(2, 1, 4, 4) > 0.5).float()
print(round(float(alrust.loss.dice_loss(p, t)), 4) >= 0.0)
za, zb = torch.randn(16, 8), torch.randn(16, 8)
print(alrust.loss.vicreg_loss(za, zb).shape, alrust.loss.barlow_twins_loss(za, zb).shape)
```

```text
True
torch.Size([]) torch.Size([])
```

## Where the Rust kernels run

Every item has a Rust kernel, forward and backward, for `float32` and `float64`. The Rust kernel runs only where the
speed gate on the reference machine (Ryzen 7 5800X, AVX2) found it faster than PyTorch: `float32` on an AVX2 CPU, and only
for the operations and shapes that the gate opened (DECISIONS.md, "B2 backfill, routing"; for example DINO at most sizes,
Dropout from 256 x 256 up, the ELU family and Softplus at around a million values). Everywhere else, and on any other
CPU, the call runs PyTorch's operation. Each module says so with `backend = "rust+torch"`. Results agree with PyTorch up
to rounding either way.

Two differences are by design:

- `alrust.norm.dropout` draws its own random masks in Rust. A run repeats under `torch.manual_seed`, but the masks are not
  the ones `torch.nn.functional.dropout` would draw.
- `alrust.loss.ctc_loss` returns, like PyTorch's, the gradient with respect to the logits behind `log_softmax`.
