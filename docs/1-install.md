# 1. Install it

**Goal:** alrust works on your computer.

**You need:**

- Windows (64-bit Intel or AMD), Linux (64-bit Intel or AMD) or a Mac with Apple Silicon (M1 or newer)
- Python 3.11 or newer
- About 2 GB of free space, mostly for PyTorch

## Step 1: check Python

Open a terminal. On Windows, press the Windows key, type `cmd` and press Enter. Then type:

```text
python --version
```

You should see `Python 3.11` or a higher number. If not, install Python from [python.org](https://www.python.org/downloads/).
On Windows, tick **Add python.exe to PATH** in the installer. On Linux and Mac the command may be `python3`.

## Step 2: make a clean box for the project

A *virtual environment* is a separate box for the packages of one project. What you do in it cannot break other projects.

Windows:

```text
python -m venv myenv
myenv\Scripts\activate
```

Linux and Mac:

```text
python3 -m venv myenv
source myenv/bin/activate
```

Your terminal line now starts with `(myenv)`.

## Step 3: install

For the latest published release, install from [PyPI](https://pypi.org/project/alrust/):

```text
python -m pip install --upgrade alrust
```

To try a release candidate or the latest package uploaded for testing, install from
[TestPyPI](https://test.pypi.org/project/alrust/):

```text
python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ alrust
```

If no compatible wheel is available for your platform, install directly from the repository. This builds alrust on
your computer, so you need [Git](https://git-scm.com/downloads) and [Rust](https://rustup.rs), and on Windows the C++
build tools that the Rust installer offers. It takes a few minutes:

```text
python -m pip install git+https://github.com/alhasanmolla/alrust
```

This also installs PyTorch if you do not have it yet. If you want PyTorch for an NVIDIA graphics card, install it first with
the command from [pytorch.org](https://pytorch.org/get-started/locally/), then install alrust.

## Step 4: check that it works

```python
import alrust

print(alrust.__version__)
```

```text
0.1.0
```

## Common mistakes

| You see | Do this |
| :--- | :--- |
| `No module named alrust` | Activate the box from step 2 again. Every new terminal needs it |
| `pip` starts to compile something and fails | There is no ready-made package for your system. See the list at the top of this page |
| `python` is not found | Try `python3`, or install Python again with the PATH box ticked |

## Graphics cards

The normal package runs on the processor (CPU). Tensors on a graphics card still work: alrust passes them to PyTorch. Graph
sampling can also run on an NVIDIA card, but for that you must build alrust yourself. The
[README](https://github.com/alhasanmolla/alrust#readme) explains how.

Next: [First steps](2-first-steps.md)
