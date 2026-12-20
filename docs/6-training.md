# 6. Activations and training

**Goal:** you train a small model that uses alrust.

## Training works as always

alrust's modules are normal PyTorch modules. Optimizers, `backward()` and saving work as you know them.

This model learns to tell whether the numbers of a sequence add up to more than zero. The sequences have different lengths.

```python
import torch
from torch.nn.utils.rnn import pack_sequence

import alrust

torch.manual_seed(0)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = alrust.nn.GRU(1, 32)
        self.answer = torch.nn.Linear(32, 1)

    def forward(self, sequences):
        _, memory = self.gru(pack_sequence(sequences, enforce_sorted=False))
        return self.answer(memory[0])[:, 0]


def make_batch(size=64):
    lengths = torch.randint(5, 30, (size,)).tolist()
    sequences = [torch.randn(n, 1) for n in lengths]
    targets = torch.stack([(s.sum() > 0).float() for s in sequences])
    return sequences, targets


model = Model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(150):
    sequences, targets = make_batch()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(sequences), targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

sequences, targets = make_batch(1000)
with torch.no_grad():
    right = ((model(sequences) > 0) == (targets > 0)).float().mean()
print("more than 85 % right:", bool(right > 0.85))
```

```text
more than 85 % right: True
```

## Activations

An *activation* is a small curve that a network applies to every number. alrust has three: GELU, SiLU and Mish.

```python
x = torch.linspace(-3, 3, 10_000)

print(torch.allclose(alrust.mish(x), torch.nn.functional.mish(x), atol=1e-6))
print(torch.allclose(alrust.nn.GELU()(x), torch.nn.functional.gelu(x), atol=1e-6))
```

```text
True
True
```

For each size, alrust uses Rust only where that was faster in a test, and PyTorch otherwise. On the test computer Mish on the
CPU gained most: about 4 to 13 times as fast from about 4,000 numbers.

## Tune it for your computer

The built-in limits for activations and the RNN come from one test computer. You can measure your own, which takes about 15
seconds:

```text
alrust.router.calibrate()
alrust.router.save("router.json")     # next time: alrust.router.load("router.json")
```

## Common mistakes

- **Gradients of gradients**, for example for a gradient penalty. alrust does not have them and stops with an error. Use the
  PyTorch module there.

Next: [Problems and questions](7-problems.md)
