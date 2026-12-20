# 2. First steps

**Goal:** you run your first fast RNN and your first graph sample.

**You need:** [alrust installed](1-install.md).

## A few words first

| Word | Meaning |
| :--- | :--- |
| **Tensor** | A box of numbers with a shape. A list is one row of numbers, a table has rows and columns |
| **Sequence** | Things in an order: the words of a sentence, the prices of a week |
| **Step** | One item of a sequence, for example one word |
| **RNN** | A small program that reads a sequence step by step and remembers what it has read |
| **LSTM, GRU** | RNNs with a better memory |
| **Hidden size** | How many numbers the memory holds |
| **Batch** | Several sequences handled together |
| **Training** | Showing examples to a model so that it improves |
| **Inference** | Using a model without changing it |

## Your first RNN

Save this as `first.py` and run `python first.py`:

```python
import torch

import alrust

rnn = alrust.nn.RNN(input_size=3, hidden_size=5)

sentences = torch.randn(7, 2, 3)  # 7 steps, 2 sequences, 3 numbers per step
output, memory = rnn(sentences)

print(output.shape)
print(memory.shape)
```

```text
torch.Size([7, 2, 5])
torch.Size([1, 2, 5])
```

What happened?

- The RNN read 2 sequences, each with 7 steps.
- `output` holds its memory after **every** step: 7 steps, 2 sequences, 5 numbers.
- `memory` holds only the memory after the **last** step.

`torch.nn.RNN` works in exactly the same way. That is the idea: the same use, with a faster inside where that is possible.

## Your first graph sample

A graph is made of points (*nodes*) and lines between them. Think of people and their friends. With millions of people you
cannot look at everybody, so you pick a few friends of each person. That is *neighbor sampling*.

```python
# Person 0 knows 1 and 2. Person 1 knows 0. Person 2 knows 0 and 1.
start = torch.tensor([0, 2, 3, 5])
friends = torch.tensor([1, 2, 0, 0, 1])

# For person 2, pick up to 10 friends. There are only two, so we get both.
_, picked, _ = alrust.sample_neighbors(start, friends, torch.tensor([2]), fanout=10)

print(sorted(picked.tolist()))
```

```text
[0, 1]
```

The page [Graphs](5-graphs.md) explains `start` and `friends`.

Next: [Replace nn.LSTM](3-replace-nn-lstm.md)
