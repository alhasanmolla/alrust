# 4. Sequences of different lengths

**Goal:** you stop paying for empty steps.

## The problem

Sentences do not all have the same length. The usual trick is *padding*: fill the short ones with zeros until all are equal.

```text
with padding (15 steps of work)      only the real steps (9)

I     like  red   apples today       I     like  red   apples today
Hello .     .     .      .           Hello
Good  night dear  .      .           Good  night dear
```

Every dot is work for nothing. With one long sentence and many short ones, most of the work is dots.

## The solution for LSTM and GRU: PackedSequence

PyTorch has a format for this, `PackedSequence`. It keeps only the real steps. PyTorch itself is slow with it on the CPU, and
this is where alrust helps most.

```python
import torch
from torch.nn.utils.rnn import pack_sequence, pad_packed_sequence

import alrust

# 20 "sentences" with 1 to 60 steps, and 32 numbers per step
lengths = [60, 1, 5, 33, 12, 7, 48, 20, 3, 9, 15, 2, 27, 8, 40, 6, 11, 4, 18, 30]
sentences = [torch.randn(n, 32) for n in lengths]

gru = alrust.nn.GRU(32, 64)
packed = pack_sequence(sentences, enforce_sorted=False)
output, memory = gru(packed)

print(memory.shape)  # the memory after the last REAL step of each sentence
```

```text
torch.Size([1, 20, 64])
```

Do you need a normal tensor afterwards? Unpack it:

```python
table, real_lengths = pad_packed_sequence(output)
print(table.shape)
print(real_lengths.tolist() == lengths)
```

```text
torch.Size([60, 20, 64])
True
```

## The solution for the tanh RNN: forward_jagged

`alrust.nn.RNN` has a method that needs no packing at all. Put the sequences one after another and say how long each one is:

```python
rnn = alrust.nn.RNN(32, 64)

values = torch.cat(sentences)  # all steps in one long list
output, memory = rnn.forward_jagged(values, torch.tensor(lengths))

print(values.shape)
print(output.shape)
```

```text
torch.Size([359, 32])
torch.Size([359, 64])
```

## Is it always faster?

No. If your sequences have almost the same length, there are hardly any dots, and a padded `torch.nn.LSTM` can be faster than
alrust. Measure both with your own data. The GRU was faster than padding in every case that was measured.

| On the test computer | Compared with PyTorch's `PackedSequence` | Compared with padding |
| :--- | :--- | :--- |
| GRU | 1.5 to 61 times as fast, usually 4 to 6 | 1.5 times as fast or more |
| LSTM | 1.4 to 53 times as fast, usually 4 to 5 | 0.6 to 5.4: sometimes slower |

The biggest numbers come from one long sequence among many short ones.

## Common mistakes

- **Fewer than 16 sequences.** Then a `PackedSequence` runs in PyTorch, which is correct but not faster.
- **Forgetting `enforce_sorted=False`.** Without it PyTorch wants the longest sequence first.

Next: [Graphs](5-graphs.md)
