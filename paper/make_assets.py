# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write every number, table and figure of the paper from the result files in ``paper/data``.

    python paper/make_assets.py            # write paper/generated
    python paper/make_assets.py --check    # fail if paper/generated is out of date

No measured value is typed into the LaTeX sources: they use the macros written here. The figures
need matplotlib.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # only the figures need it, not --check
    pass

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
GATE = 1.3
PEAK_GFLOPS = 8 * 32 * 4.7  # cores x float32 operations per cycle x maximum boost clock in GHz
VRAM_GBPS = 360.0  # RTX 3060 12 GB, manufacturer's figure
BLUE, ORANGE, GREY, INK = "#257de0", "#c2500f", "#8a8a8a", "#333333"


def load(name: str) -> Any:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def x(value: float) -> str:
    """A speedup with three significant digits. Gates are always decided on the unrounded value."""
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def targets(name: str, model: str) -> list[dict[str, Any]]:
    return [r for r in load(name)[model]["rows"] if r["target"]]


def hidden(row: dict[str, Any]) -> int:
    match = re.search(r"H=(\d+)", row["shape"])
    assert match
    return int(match[1])


def spread(values: list[float]) -> tuple[str, str, str]:
    return x(min(values)), x(statistics.median(values)), x(max(values))


def tabular(
    columns: str, head: list[str], rows: list[list[str]], rules: tuple[int, ...] = ()
) -> str:
    lines = [
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        if i in rules:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def gate_table() -> str:
    def status(passed: int, total: int) -> str:
        return r"\pass" if passed == total else r"\fail"

    old = load("earlier_gates")["rows"]
    rows = []
    for r in old:
        rows.append(
            [
                r["gate"],
                f"{r['passed']}/{r['rows']}",
                x(r["low"]),
                "--",
                "--",
                status(r["passed"], r["rows"]),
            ]
        )
    final = [
        ("LSTM, packed, one layer", [r["speedup"] for r in targets("gated", "LSTM")]),
        ("GRU, packed, one layer", [r["speedup"] for r in targets("gated", "GRU")]),
        ("LSTM, packed, deeper models", [r["speedup"] for r in targets("stacked", "LSTM")]),
        ("GRU, packed, deeper models", [r["speedup"] for r in targets("stacked", "GRU")]),
    ]
    dense = [r["speedup"] for r in load("dense")["rows"] if r["status"] in ("target", "after op")]
    final.append(("LSTM, 1--4 dense seq., $H\\le256$", dense))
    for name, values in final:
        good = sum(v >= GATE for v in values)
        rows.append([name, f"{good}/{len(values)}", *spread(values), status(good, len(values))])
    return tabular(
        "@{}lrrrrl@{}", ["Gate", "Rows", "Min", "Med.", "Max", "Result"], rows, (len(old),)
    )


def padded_table() -> str:
    rows = []
    for model in ("LSTM", "GRU"):
        for label, low, high in (("$\\rho<1.05$", 0, 1.05), ("$\\rho\\ge1.4$", 1.05, 99)):
            part = [r for r in targets("gated", model) if low <= r["padding"] < high]
            values = [r["over_padded"] for r in part]
            kappa = [r["over_padded"] / r["padding"] for r in part]
            rows.append(
                [
                    model,
                    label,
                    str(len(part)),
                    *spread(values),
                    str(sum(v >= GATE for v in values)),
                    str(sum(v < 1 for v in values)),
                    x(statistics.median(kappa)),
                ]
            )
    head = [
        "Model",
        "Padding",
        "$n$",
        "Min",
        "Med.",
        "Max",
        "$\\ge1.3$",
        "$<1$",
        "Med.\\ $\\kappa$",
    ]
    return tabular("@{}llrrrrrrr@{}", head, rows, (2,))


def cell(text: str) -> str:
    return float_of(text).__format__(".2f")


def float_of(text: str) -> float:
    return float(text.split()[0].rstrip("x"))


def sampling_table() -> str:
    rows = []
    names = {
        "V=100k": "$10^5$ nodes, 512 seeds, $[10,10]$",
        "V=1000k": "$10^6$ nodes, 1024 seeds, $[15,10,5]$",
    }
    for row in load("ideas")["rows"]:
        if row[0].startswith("H2") and "gain from" not in row[1]:
            graph = names[row[1].split()[0]]
            threads = "1" if "one alrust thread" in row[1] else "8"
            torch_ms = cell(row[6].split()[-1]) if "top-k" in row[6] else "--"
            rows.append(
                [
                    "CPU",
                    graph,
                    threads,
                    cell(row[2]),
                    cell(row[3]),
                    torch_ms,
                    x(float_of(row[3]) / float_of(row[2])),
                ]
            )
    for name, shape, ours, torch_ms, _, _ in load("phase1_gpu")["rows"]:
        if name == "Subgraph":
            graph = names[shape.split()[0]]
            rows.append(
                ["GPU", graph, "--", f"{ours:.2f}", "--", f"{torch_ms:.2f}", x(torch_ms / ours)]
            )
    head = ["Device", "Graph and fanouts", "Thr.", "Ours", "PyG", "PyTorch ops", "Speedup"]
    return tabular("@{}llrrrrr@{}", head, rows, (4,))


def framework_table() -> str:
    rows = []
    for r in load("competitors")["rows"]:
        regime = (
            r["regime"].replace("len 128,8x15", "(one 128, fifteen 8)").replace("10-128", "10--128")
        )
        rows.append(
            [
                r["op"],
                regime,
                *(f"{r[k]:.3f}" for k in ("alrust", "candle", "burn")),
                x(r["speedup"]),
            ]
        )
    head = ["Op", "Shape", "Ours", "Candle", "Burn", "Over best"]
    return tabular("@{}llrrrr@{}", head, rows, (6, 9, 12))


def dense_flops(row: dict[str, Any]) -> float:
    """Floating-point operations of the matrix products, with I = H. Training counts three times."""
    found = re.search(r"B=(\d+) T=(\d+) H=(\d+)", row["shape"])
    assert found
    b, t, h = map(int, found.groups())
    return 2 * t * b * 4 * h * 2 * h * (3 if row["mode"] == "training" else 1)


def bound_table() -> str:
    rows = []
    for name, shape, ours, torch_ms, _, _ in load("phase1_gpu")["rows"]:
        if name == "Mish":
            n = int(shape.split()[0])
            low = 8 * n / (VRAM_GBPS * 1e9) * 1e3
            best = torch_ms / low
            verdict = r"\bound" if best < GATE else r"\notadopted"
            size = {4096: "$2^{12}$", 1048576: "$2^{20}$", 16777216: "$2^{24}$"}[n]
            limit = x(best) if best < 10 else "--"
            share = f"{100 / best:.0f}\\%"
            rows.append(
                [f"Mish, GPU, {size}", f"{torch_ms:.4f}", x(torch_ms / ours), share, limit, verdict]
            )
    for r in load("phase2_lstm")["rows"]:
        if (
            r["shape"] in ("B=1 T=32 H=256", "B=4 T=32 H=256", "B=64 T=64 H=256")
            and r["mode"] == "inference"
        ):
            base = min(v for k, v in r["ms"].items() if k != "alrust")
            used = dense_flops(r) / (base * 1e-3) / 1e9 / PEAK_GFLOPS
            shape = re.sub(r"([BTH])=", r"$\1{=}$", r["shape"])
            rows.append(
                [
                    f"LSTM, {shape}",
                    f"{base:.3f}",
                    x(r["speedup"]),
                    f"{100 * used:.0f}\\%",
                    x(1 / used),
                    r"\open",
                ]
            )
    head = ["Kernel", "PyTorch", "Ours", "Of limit", "Possible", "Verdict"]
    return tabular("@{}lrrrrl@{}", head, rows, (3,))


def memory_table() -> str:
    rows = []
    for kind, name, ours, torch_mb, ratio in load("memory")["rows"]:
        label = name.replace("training step, ", "").replace("sequences", "seq")
        label = (
            label.replace("Multi-hop sampling, ", "Sampling, ")
            .replace("V=1000k", "$10^6$ nodes")
            .replace("16-128", "16--128")
        )
        rows.append([label, kind, ours, torch_mb, ratio.rstrip("x")])
    return tabular("@{}llrrr@{}", ["Workload", "Kind", "Ours (MB)", "PyTorch (MB)", "Ratio"], rows)


def criterion() -> dict[str, float]:
    return {r["name"]: r["median_us"] for r in load("criterion_server")["rows"]}


def backend_table() -> str:
    data = criterion()
    rows = []
    for key in ("B1_T32_H64", "B1_T32_H256", "B16_T32_H128", "B64_T64_H256"):
        shape = re.sub(r"([BTH])(\d+)_?", r"$\1{=}\2$ ", key).strip()
        us = [
            data[f"rnn_gemm_backend/{b}/{key}"]
            for b in ("auto", "faer_raw", "faer_prepared", "matrixmultiply_raw")
        ]
        rows.append([shape, *(f"{v:.1f}" for v in us), x(min(us[1:]) / us[0])])
    head = ["Shape", "Own AVX2", "faer", "faer, prep.", "matrixmult.", "Over best"]
    return tabular("@{}lrrrrr@{}", head, rows)


def row_split() -> dict[tuple[int, int], float]:
    """Speedup over one thread by (hidden size, threads), from the row-split experiment."""
    found = {}
    for line in (DATA / "row_split.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s+(\d+)\s+panels\s+(\d+)\s+[\d.]+\s+\(([\d.]+)x\)", line)
        if match:
            found[int(match[1]), int(match[2])] = float(match[3])
    return found


def refetched(row: dict[str, Any]) -> float:
    """Simulated L2 read misses per step, as a share of the cache lines of the recurrent weights."""
    return row["l2_read_misses"] / row["steps"] / (row["weight_bytes"] / 64)


def numbers() -> str:
    """One macro per measured number that the text quotes."""
    values: dict[str, str] = {}

    def add(prefix: str, data: list[float]) -> None:
        values[prefix + "Min"], values[prefix + "Med"], values[prefix + "Max"] = spread(data)

    for source, part in (("gated", ""), ("stacked", "Stacked")):
        for model in ("LSTM", "GRU"):
            rows = targets(source, model)
            add(model + part, [r["speedup"] for r in rows])
            add(model + part + "Pad", [r["over_padded"] for r in rows])
    little = [r for r in targets("gated", "LSTM") if r["padding"] < 1.05]
    values["LittleRows"] = str(len(little))
    values["LittlePass"] = str(sum(r["over_padded"] >= GATE for r in little))
    values["LittleSlower"] = str(sum(r["over_padded"] < 1 for r in little))
    for model in ("LSTM", "GRU"):
        kappa = [
            r["over_padded"] / r["padding"] for r in targets("gated", model) if hidden(r) >= 64
        ]
        values[model + "Kappa"] = x(statistics.median(kappa))
    dense = [r["speedup"] for r in load("dense")["rows"] if r["status"] == "target"]
    add("Dense", dense)
    values["DenseRows"] = str(len(dense))
    add("AfterOp", [r["speedup"] for r in load("dense")["rows"] if r["status"] == "after op"])
    split = row_split()
    for h, name in ((128, "Small"), (256, "Mid"), (512, "Large")):
        for threads, word in ((2, "Two"), (4, "Four"), (8, "Eight")):
            values[f"Split{name}{word}"] = f"{split[h, threads]:.2f}"
    for r in load("callgrind")["rows"]:
        name = {"lstm": "Lstm", "gru": "Gru"}[r["kernel"]]
        for h, word in ((176, "Below"), (192, "Near"), (224, "Beyond"), (256, "Above")):
            if r["hidden"] == h:
                values[f"Miss{name}{word}"] = f"{refetched(r):.2f}"
    top = next(r for r in load("callgrind")["rows"] if r["kernel"] == "lstm" and r["hidden"] == 256)
    values["MissTotal"] = f"{top['l2_read_misses'] / 1e6:.2f}"
    values["MissPredicted"] = f"{top['steps'] * top['weight_bytes'] / 64 / 1e6:.2f}"
    ideas = load("ideas")["rows"]
    over_pyg = [float_of(r[4]) for r in ideas if "PyG" in r[3]]
    add("Pyg", over_pyg)
    values["FuseHopSmall"], values["FuseHopLarge"] = (
        x(float_of(r[4])) for r in ideas if "gain from fusing" in r[1]
    )
    add("FuseJagged", [float_of(r[4]) for r in ideas if "gain over our packed path" in r[1]])
    add("Jagged", [float_of(r[4]) for r in ideas if r[0].startswith("H1") and "gain" not in r[1]])
    routing = "\n".join(load("ideas")["routing"])
    for label, name in (
        ("Always PyTorch", "Torch"),
        ("Always Rust", "Rust"),
        ("Built-in table", "Table"),
    ):
        found = re.search(rf"\| {label} \| ([\d.]+) \|", routing)
        assert found
        values["Route" + name] = found[1]
    threads = load("threads")
    shape = "B=64 T=64 H=256"
    for key, name in (("default", "Spin"), ("0 ms", "NoSpin")):
        both = threads["results"][key]["8"][shape]
        values[name + "Alone"], values[name + "After"] = (
            f"{both['alone']:.2f}",
            f"{both['after torch']:.2f}",
        )
    small = "exp, 40k elements"
    values["NoSpinCost"] = x(
        threads["torch_only"]["0 ms"][small] / threads["torch_only"]["default"][small]
    )
    add("Rivals", [r["speedup"] for r in load("competitors")["rows"]])
    rnn = [r["speedup"] for r in load("phase1_cpu")["rows"] if r["module"] == "RNN"]
    add("Rnn", rnn)
    one_hop = [r[3] / r[2] for r in load("phase1_gpu")["rows"] if r[0] == "CSR sample"]
    add("GpuHop", one_hop)
    mish = next(r for r in load("phase1_gpu")["rows"] if r[1].startswith("16777216"))
    low = 8 * 16777216 / (VRAM_GBPS * 1e9) * 1e3
    values["MishLow"], values["MishTorch"] = f"{low:.3f}", f"{mish[3]:.3f}"
    values["MishBest"], values["MishShare"] = x(mish[3] / low), f"{100 * low / mish[3]:.0f}"
    values["PeakGflops"] = f"{PEAK_GFLOPS:.0f}"
    lines = ["% Written by make_assets.py from paper/data. Do not edit."]
    return "\n".join(
        [*lines, *(rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in sorted(values.items())), ""]
    )


def style() -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titlelocation": "left",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def ratio_axis(ax: Any, ticks: tuple[float, ...], axis: str = "x") -> None:
    which = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    which.set_major_locator(mpl.ticker.FixedLocator(ticks))
    which.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    which.set_minor_locator(mpl.ticker.NullLocator())


def figure_overview() -> Any:
    """Every gated row: one dot per benchmark, median as a tick."""
    groups: list[tuple[str, list[float], str]] = []
    for label, source, model, key in (
        ("LSTM / packed", "gated", "LSTM", "speedup"),
        ("LSTM, stacked / packed", "stacked", "LSTM", "speedup"),
        ("GRU / packed", "gated", "GRU", "speedup"),
        ("GRU, stacked / packed", "stacked", "GRU", "speedup"),
    ):
        groups.append((label, [r[key] for r in targets(source, model)], BLUE))
    dense = [r["speedup"] for r in load("dense")["rows"] if r["status"] in ("target", "after op")]
    groups.append(("LSTM, 1–4 seq. / dense", dense, BLUE))
    groups.append(("LSTM / padded", [r["over_padded"] for r in targets("gated", "LSTM")], ORANGE))
    groups.append(("GRU / padded", [r["over_padded"] for r in targets("gated", "GRU")], ORANGE))
    fig, ax = plt.subplots(figsize=(2.95, 2.35))
    for y, (_, values, color) in enumerate(groups):
        offsets = [((i * 0.618034) % 1 - 0.5) * 0.5 for i in range(len(values))]
        marker = "o" if color == BLUE else "D"
        ax.scatter(
            values, [y + o for o in offsets], s=7, color=color, alpha=0.55, lw=0, marker=marker
        )
        mid = statistics.median(values)
        ax.plot([mid, mid], [y - 0.36, y + 0.36], color="black", lw=1.6, solid_capstyle="butt")
    ratio_axis(ax, (0.5, 1, 1.3, 3, 10, 30, 100))
    ax.axvline(1, color=INK, lw=0.6)
    ax.axvline(GATE, color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(len(groups) - 0.45, -0.6)
    ax.set_xlim(0.5, 110)
    ax.axhline(4.5, color=GREY, lw=0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Speedup over the PyTorch route named after the slash")
    # 1x and 1.3x are too close for two centred labels
    labels = ax.get_xticklabels()
    labels[1].set_ha("right")
    labels[2].set_ha("left")
    return fig


def figure_padding() -> Any:
    """Speedup over padding against the padding ratio, with the line the cost model predicts."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.45), sharey=True)
    for ax, model in zip(axes, ("LSTM", "GRU"), strict=True):
        rows = targets("gated", model)
        for mode, color, marker in (("inference", BLUE, "o"), ("training", ORANGE, "^")):
            part = [r for r in rows if r["mode"] == mode]
            ax.scatter(
                [r["padding"] for r in part],
                [r["over_padded"] for r in part],
                s=15,
                color=color,
                marker=marker,
                alpha=0.75,
                lw=0,
                label=mode,
            )
        edge = [0.95, 12]
        ax.plot(edge, edge, color=INK, lw=0.9)
        ax.axhline(GATE, color=INK, lw=0.8, ls=(0, (4, 2)))
        ratio_axis(ax, (1, 1.5, 2, 3, 5, 10))
        ratio_axis(ax, (0.7, 1.3, 3, 10, 30, 80), "y")
        ax.set_xlim(0.95, 12)
        ax.set_ylim(0.6, 110)
        ax.set_title(model)
        ax.set_xlabel(r"Padding ratio $\rho$ (padded over real time steps)")
        ax.annotate(r"$S=\rho$", (5, 5), xytext=(4.6, 7.4), ha="right", va="center")
    axes[0].text(11.8, GATE * 0.93, "gate, 1.3×", ha="right", va="top", fontsize=7.5)
    axes[0].set_ylabel("Speedup over padded PyTorch")
    axes[0].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    fig.subplots_adjust(wspace=0.08)
    return fig


def figure_cache() -> Any:
    """Left: simulated misses by size of the weights. Right: sharing a step between cores."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.45))
    for kernel, color, marker in (("lstm", BLUE, "o"), ("gru", ORANGE, "^")):
        rows = [r for r in load("callgrind")["rows"] if r["kernel"] == kernel]
        left.plot(
            [r["weight_bytes"] / 1024 for r in rows],
            [refetched(r) for r in rows],
            color=color,
            marker=marker,
            ms=4.5,
            lw=1.2,
            label=kernel.upper(),
        )
    left.axvline(512, color=INK, lw=0.8, ls=(0, (4, 2)))
    left.text(528, 0.12, "L2 cache, 512 KB", ha="left", va="center", fontsize=7.5)
    left.set_xticks([0, 256, 512, 768, 1024])
    left.set_xlim(0, 1080)
    left.set_ylim(0, 1.35)
    left.set_xlabel("Recurrent weights (KB)")
    left.set_ylabel("L2 misses per step\n(share of weight lines)")
    left.legend(loc="upper left", borderaxespad=0.1)
    left.set_title("a   Misses, simulated, one thread")
    split = row_split()
    styles = (
        (128, GREY, "s", "H=128, 256 KB"),
        (256, BLUE, "o", "H=256, 1 MB"),
        (512, ORANGE, "^", "H=512, 4 MB"),
    )
    for h, color, marker, label in styles:
        threads = sorted(t for (size, t) in split if size == h)
        right.plot(
            threads,
            [split[h, t] for t in threads],
            color=color,
            marker=marker,
            ms=4.5,
            lw=1.2,
            label=label,
        )
    right.plot([1, 8], [1, 8], color=INK, lw=0.8, ls=(0, (1, 1.5)))
    right.text(5.9, 6.4, "ideal", ha="right", va="bottom")
    right.set_xticks([1, 2, 4, 8])
    right.set_ylim(0, 8.4)
    right.set_xlabel("Threads sharing each time step")
    right.set_ylabel("Speedup over one thread")
    right.legend(loc="upper left", borderaxespad=0.1)
    right.set_title("b   Recurrence of one sequence, Ryzen 7 5800X")
    fig.subplots_adjust(wspace=0.3)
    return fig


FIGURES = {"overview": figure_overview, "padding": figure_padding, "cache": figure_cache}
TEXTS = {
    "numbers": numbers,
    "table_gates": gate_table,
    "table_padded": padded_table,
    "table_sampling": sampling_table,
    "table_frameworks": framework_table,
    "table_bounds": bound_table,
    "table_memory": memory_table,
    "table_backends": backend_table,
}


def write(folder: Path, figures: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in TEXTS.items():
        (folder / f"{name}.tex").write_text(text(), encoding="utf-8", newline="\n")
    style()
    for name, draw in FIGURES.items() if figures else ():
        fig = draw()
        fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="compare numbers and tables, write nothing"
    )
    if not parser.parse_args().check:
        write(HERE / "generated")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp), figures=False)
        stale = [
            n
            for n in TEXTS
            if Path(tmp, f"{n}.tex").read_bytes() != (HERE / f"generated/{n}.tex").read_bytes()
        ]
    print(
        "paper: out of date: " + ", ".join(stale)
        if stale
        else "paper: every number and table matches paper/data"
    )
    return bool(stale)


if __name__ == "__main__":
    sys.exit(main())
