# SPDX-License-Identifier: MIT OR Apache-2.0
"""The tiered speed gate (DECISIONS.md, "Batch B1, tiered gate"), shared by gates from B2 on.

``bench_b1_scan.py`` keeps its own copy of these functions, as it ran on the reference machine;
the numbers and rules here are the same.
"""

from __future__ import annotations

import math
import time

import numpy as np
from _common import SPIN_S, Fn

RUNS = 50  # timed runs per contender and row
ROUNDS = 5  # the runs are split into rounds so that drift hits every contender
RUN_MIN_S = 0.002  # one run repeats the call until it lasts at least this long
BOOTSTRAP = 2000  # resamples for the one-sided test
HERO, ADOPT, LOW = 1.30, 1.15, 1.02
TIERS = ("HERO", "ADOPT", "CANDIDATE_LOW_MARGIN", "DELEGATE", "INCOMPLETE")


def time_runs(fns: dict[str, Fn]) -> dict[str, list[float]]:
    """``RUNS`` timings (ms per call) for each contender; the first contender is ours."""
    inner: dict[str, int] = {}
    for name, fn in fns.items():
        for _ in range(5):
            fn()
        t0 = time.perf_counter()
        fn()
        once = max(time.perf_counter() - t0, 1e-7)
        inner[name] = max(1, math.ceil(RUN_MIN_S / once))
    samples: dict[str, list[float]] = {name: [] for name in fns}
    ours = next(iter(fns))
    for _ in range(ROUNDS):
        for name, fn in fns.items():
            if name == ours:
                time.sleep(SPIN_S)
            fn()
            for _ in range(RUNS // ROUNDS):
                t0 = time.perf_counter()
                for _ in range(inner[name]):
                    fn()
                samples[name].append((time.perf_counter() - t0) * 1e3 / inner[name])
    return samples


def speedups(samples: dict[str, list[float]], seed: int) -> dict[str, float]:
    """p50 and p95 speedups over the fastest baseline, and their one-sided 95 % lower bounds."""
    ours = np.asarray(samples["alrust"])
    others = [np.asarray(v) for k, v in samples.items() if k != "alrust"]
    out: dict[str, float] = {}
    rng = np.random.default_rng(seed)
    for q in (50, 95):
        out[f"p{q}x"] = min(float(np.percentile(o, q)) for o in others) / float(
            np.percentile(ours, q)
        )
        mine = np.percentile(rng.choice(ours, (BOOTSTRAP, ours.size)), q, axis=1)
        best = np.min(
            [np.percentile(rng.choice(o, (BOOTSTRAP, o.size)), q, axis=1) for o in others], axis=0
        )
        out[f"p{q}x_low"] = float(np.percentile(best / mine, 5))
    return out


def tier(stats: dict[str, float], checks_ok: bool, baseline_complete: bool) -> str:
    """The row's tier. ``baseline_complete`` is false when a required baseline did not run."""
    if not baseline_complete:
        return "INCOMPLETE"
    s = min(stats["p50x"], stats["p95x"])
    significant = stats["p50x_low"] > 1.0 and stats["p95x_low"] > 1.0
    if not checks_ok or not significant or s < LOW:
        return "DELEGATE"
    return "HERO" if s >= HERO else "ADOPT" if s >= ADOPT else "CANDIDATE_LOW_MARGIN"
