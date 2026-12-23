# SPDX-License-Identifier: MIT OR Apache-2.0
"""B2 routing table; do not edit.

Written by ``python/benchmarks/b2_routes.py`` from
b2_gate.json, a full gate run on AVX2. For each operation
and mode (training or not): the router rows and widths that the gate
measured, and the points open to Rust (every gate row that maps there is
HERO or ADOPT). Rule: DECISIONS.md, Batch B2, routing.
"""

Entry = tuple[tuple[int, ...], tuple[int, ...], frozenset[tuple[int, int]]]

TABLE: dict[tuple[str, bool], Entry] = {
    ("geglu", False): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (1, 256),
                (1, 1024),
                (1, 4096),
                (16, 256),
                (16, 1024),
                (256, 1024),
                (256, 4096),
            }
        ),
    ),
    ("geglu", True): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (1, 1024),
                (1, 4096),
                (16, 1024),
                (256, 4096),
                (4096, 256),
            }
        ),
    ),
    ("glu", False): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (256, 4096),
            }
        ),
    ),
    ("glu", True): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (4096, 1024),
            }
        ),
    ),
    ("reglu", False): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (16, 4096),
                (256, 256),
            }
        ),
    ),
    ("reglu", True): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(),
    ),
    ("rms_norm", False): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (1, 256),
                (1, 1024),
                (1, 4096),
                (16, 256),
                (16, 1024),
                (16, 4096),
                (256, 256),
                (256, 4096),
                (4096, 256),
            }
        ),
    ),
    ("rms_norm", True): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (1, 1024),
                (1, 4096),
                (16, 256),
                (16, 1024),
                (16, 4096),
                (256, 256),
                (256, 4096),
                (4096, 256),
                (4096, 1024),
                (4096, 4096),
            }
        ),
    ),
    ("sparsemax", False): (
        (1, 64, 1024, 8192),
        (16, 128, 1024),
        frozenset(
            {
                (1, 16),
                (1, 128),
                (64, 16),
                (64, 128),
                (64, 1024),
                (1024, 16),
                (1024, 128),
                (1024, 1024),
                (8192, 16),
                (8192, 128),
                (8192, 1024),
            }
        ),
    ),
    ("sparsemax", True): (
        (1, 64, 1024, 8192),
        (16, 128, 1024),
        frozenset(
            {
                (1, 16),
                (1, 128),
                (1, 1024),
                (64, 16),
                (64, 128),
                (64, 1024),
                (1024, 16),
                (1024, 128),
                (1024, 1024),
                (8192, 16),
                (8192, 128),
                (8192, 1024),
            }
        ),
    ),
    ("swiglu", False): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (16, 1024),
                (16, 4096),
                (256, 256),
                (256, 1024),
                (256, 4096),
            }
        ),
    ),
    ("swiglu", True): (
        (1, 16, 256, 4096),
        (256, 1024, 4096),
        frozenset(
            {
                (16, 1024),
                (256, 4096),
            }
        ),
    ),
}
