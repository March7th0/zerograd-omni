"""Multi-generation Loch Ericht-style Evolutionary Swarm for zero-training circuit synthesis.

Two genuine evolutionary tracks, each strictly separating `dev` (visible to agents) from a
held-out `test` split that is NEVER shown in any prompt and only logged per generation:

  * `byte_lm_evo`     - minimize mean `next_byte_bpb` over unseen dev byte streams.
  * `vision_ood_evo`  - maximize accuracy over hand-authored 12x12 ASCII bitmaps (dev set A),
                        tie-broken by fewer `nonzero_params`; held-out set B is independently drawn.

Every candidate is a pure-NumPy zero-training `build_circuit() -> OmniWeights` gated by
`audit.audit_source_code()` and evaluated inside a restricted subprocess.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zerograd_omni.audit import audit_source_code
from zerograd_omni.engine import BOS, IMG_END, IMG_START, VOCAB_SIZE, OmniWeights, forward
from zerograd_omni.evals import VISION_CLASSES, VISION_SIZE, build_eval_suites
from zerograd_omni.runner import McodeExecRunner, TurnResult, extract_python_code

__all__ = [
    "MAX_EVO_PARAMS",
    "TRACKS",
    "build_prompt",
    "build_vision_sets",
    "evaluate_candidate",
    "run_evolution",
    "seed_source",
]

TRACKS: tuple[str, ...] = ("byte_lm_evo", "vision_ood_evo")
MAX_EVO_PARAMS = 5_000_000
VISION_CLASS_TOKENS: tuple[int, ...] = (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 111, 113, 116, 120, 100)
_WORST_METRIC: dict[str, float] = {"byte_lm_evo": 99.0, "vision_ood_evo": -1.0}

# ---------------------------------------------------------------------------
# Data splits: dev (visible) vs held-out test (never shown to agents)
# ---------------------------------------------------------------------------
DEV_BYTE_STREAMS: tuple[tuple[str, str], ...] = (
    (
        "en_dev",
        "The quiet harbor keeps a steady rhythm; the quiet harbor keeps a steady watch.",
    ),
    (
        "py_dev",
        "def mul(x, y):\n    return x * y\ndef div(x, y):\n    return x / y\n",
    ),
    (
        "log_dev",
        "[WARN] node=07 queue=3 retry=2\n[WARN] node=07 queue=3 retry=1\n[WARN] node=07 queue=2 retry=0\n",
    ),
)


def heldout_byte_streams() -> list[tuple[str, str]]:
    """Held-out byte streams, taken verbatim from `evals.build_eval_suites('test')`."""
    return [(name, text) for name, text in build_eval_suites("test").byte_lm_texts]


_DEV_BITMAPS: dict[str, list[str]] = {
    "0": [
        "............", "...######...", "..#......#..", "..#......#..",
        ".#........#.", ".#........#.", ".#........#.", ".#........#.",
        "..#......#..", "..#......#..", "...######...", "............",
    ],
    "1": [
        "............", ".....#......", "....##......", "...#.#......",
        ".....#......", ".....#......", ".....#......", ".....#......",
        ".....#......", ".....#......", "...#####....", "............",
    ],
    "2": [
        "............", "..#######...", ".........#..", ".........#..",
        "........#...", ".......#....", ".....##.....", "....#.......",
        "...#........", "..#.........", ".#########..", "............",
    ],
    "3": [
        "............", "..#######...", ".........#..", ".........#..",
        "........#...", "...#####....", "........#...", ".........#..",
        ".........#..", ".........#..", "..#######...", "............",
    ],
    "4": [
        "............", ".......#....", "......##....", ".....#.#....",
        "....#..#....", "...#...#....", "..#....#....", ".#########..",
        ".......#....", ".......#....", ".......#....", "............",
    ],
    "5": [
        "............", ".########...", ".#..........", ".#..........",
        ".#######....", "........#...", ".........#..", ".........#..",
        ".........#..", ".........#..", "..#######...", "............",
    ],
    "6": [
        "............", "...######...", "..#.........", ".#..........",
        ".#..........", ".#######....", ".#.......#..", ".#.......#..",
        ".#.......#..", "..#.....#...", "...#####....", "............",
    ],
    "7": [
        "............", ".#########..", ".........#..", "........#...",
        "........#...", ".......#....", ".......#....", "......#.....",
        "......#.....", ".....#......", ".....#......", "............",
    ],
    "8": [
        "............", "...#####....", "..#.....#...", "..#.....#...",
        "..#.....#...", "...#####....", "..#.....#...", "..#.....#...",
        "..#.....#...", "..#.....#...", "...#####....", "............",
    ],
    "9": [
        "............", "...#####....", "..#.....#...", ".#.......#..",
        ".#.......#..", "..#.....#...", "...#######..", ".........#..",
        ".........#..", "........#...", "...#####....", "............",
    ],
    "circle": [
        "............", "....####....", "..##....##..", ".#........#.",
        ".#........#.", "#..........#", "#..........#", ".#........#.",
        ".#........#.", "..##....##..", "....####....", "............",
    ],
    "square": [
        "............", ".##########.", ".#........#.", ".#........#.",
        ".#........#.", ".#........#.", ".#........#.", ".#........#.",
        ".#........#.", ".#........#.", ".##########.", "............",
    ],
    "triangle": [
        "............", ".....##.....", ".....##.....", "....#..#....",
        "....#..#....", "...#....#...", "...#....#...", "..#......#..",
        "..#......#..", ".#........#.", ".##########.", "............",
    ],
    "cross": [
        "............", ".....##.....", ".....##.....", ".....##.....",
        ".....##.....", ".##########.", ".##########.", ".....##.....",
        ".....##.....", ".....##.....", ".....##.....", "............",
    ],
    "diamond": [
        "............", ".....##.....", "....#..#....", "...#....#...",
        "..#......#..", ".#........#.", ".#........#.", "..#......#..",
        "...#....#...", "....#..#....", ".....##.....", "............",
    ],
}

_TEST_BITMAPS: dict[str, list[str]] = {
    "0": [
        "............", "..########..", ".##......##.", ".##......##.",
        "##........##", "##........##", "##........##", "##........##",
        ".##......##.", ".##......##.", "..########..", "............",
    ],
    "1": [
        "............", "......##....", ".....###....", "....####....",
        "......##....", "......##....", "......##....", "......##....",
        "......##....", "......##....", "....######..", "............",
    ],
    "2": [
        "............", "..########..", ".##......##.", ".........##.",
        "........##..", ".......##...", "......##....", "....###.....",
        "...##.......", "..##........", ".##########.", "............",
    ],
    "3": [
        "............", "..########..", ".##......##.", ".........##.",
        ".........##.", "....#####...", ".........##.", ".........##.",
        ".........##.", ".##......##.", "..########..", "............",
    ],
    "4": [
        "............", "......###...", ".....####...", "....##.##...",
        "...##..##...", "..##...##...", ".##....##...", "###########.",
        ".......##...", ".......##...", ".......##...", "............",
    ],
    "5": [
        "............", ".#########..", ".##.........", ".##.........",
        ".########...", "........##..", ".........##.", ".........##.",
        ".........##.", ".##......##.", "..########..", "............",
    ],
    "6": [
        "............", "...#######..", "..##........", ".##.........",
        ".##.........", ".#########..", ".##......##.", ".##......##.",
        ".##......##.", "..##....##..", "...######...", "............",
    ],
    "7": [
        "............", ".##########.", ".##......##.", "........##..",
        ".......##...", "......##....", ".....##.....", ".....##.....",
        "....##......", "....##......", "....##......", "............",
    ],
    "8": [
        "............", "..########..", ".##......##.", ".##......##.",
        ".##......##.", "..########..", ".##......##.", ".##......##.",
        ".##......##.", ".##......##.", "..########..", "............",
    ],
    "9": [
        "............", "..########..", ".##......##.", ".##......##.",
        ".##......##.", "..#########.", ".........##.", ".........##.",
        "........##..", "......###...", "..#####.....", "............",
    ],
    "circle": [
        "............", "...######...", "..##....##..", ".##......##.",
        "##........##", "##........##", "##........##", "##........##",
        ".##......##.", "..##....##..", "...######...", "............",
    ],
    "square": [
        "............", "............", "..########..", "..##....##..",
        "..##....##..", "..##....##..", "..##....##..", "..##....##..",
        "..##....##..", "..########..", "............", "............",
    ],
    "triangle": [
        "............", "......##....", ".....####...", ".....####...",
        "....##..##..", "...##....##.", "...##....##.", "..##......##",
        ".##........#", ".##########.", "............", "............",
    ],
    "cross": [
        "............", "....####....", "....####....", "....####....",
        "###########.", "###########.", "###########.", "....####....",
        "....####....", "....####....", "....####....", "............",
    ],
    "diamond": [
        "............", "......##....", ".....####...", "....##..##..",
        "...##....##.", "..##......##", "...##....##.", "....##..##..",
        ".....####...", "......##....", "............", "............",
    ],
}


def _rows_to_array(rows: Sequence[str]) -> np.ndarray:
    arr = np.zeros((VISION_SIZE, VISION_SIZE), dtype=np.uint8)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == "#":
                arr[r, c] = 255
    return arr


def _shift_rows(rows: Sequence[str], dr: int, dc: int) -> list[str]:
    out = [["."] * VISION_SIZE for _ in range(VISION_SIZE)]
    for r in range(VISION_SIZE):
        for c in range(VISION_SIZE):
            sr, sc = r - dr, c - dc
            if 0 <= sr < VISION_SIZE and 0 <= sc < VISION_SIZE and rows[sr][sc] == "#":
                out[r][c] = "#"
    return ["".join(row) for row in out]


def _flip_one_bit(rows: Sequence[str]) -> list[str]:
    grid = [list(row) for row in rows]
    for r in range(VISION_SIZE):
        for c in range(VISION_SIZE):
            if grid[r][c] == "#":
                grid[r][c] = "."
                return ["".join(row) for row in grid]
    grid[0][0] = "#"
    return ["".join(row) for row in grid]


def build_vision_sets() -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    """Return `(dev_set_a, test_set_b)`: 45 hand-authored 12x12 ASCII bitmaps each, fully disjoint."""
    dev: list[tuple[str, list[str]]] = []
    test: list[tuple[str, list[str]]] = []
    for idx, label in enumerate(VISION_CLASSES):
        base = _DEV_BITMAPS[label]
        dev.append((label, list(base)))
        dev.append((label, _shift_rows(base, 1, 0) if idx % 2 == 0 else _shift_rows(base, 0, 1)))
        dev.append((label, _flip_one_bit(base)))
        other = _TEST_BITMAPS[label]
        test.append((label, list(other)))
        test.append((label, _shift_rows(other, 1, 0)))
        test.append((label, _shift_rows(other, 0, 1)))
    return dev, test


def _vision_key(rows: Sequence[str]) -> str:
    return "|".join(rows)


# ---------------------------------------------------------------------------
# Generation-0 ancestor circuits (clean, valid, genuinely weak baselines)
# ---------------------------------------------------------------------------
_BYTE_SEED = '''"""Generation-0 byte-LM ancestor: BOS-inverse position + uniform 1-gram context head."""

import numpy as np
from zerograd_omni.engine import BOS, VOCAB_SIZE, HeadWeights, LayerWeights, OmniWeights


def build_circuit() -> OmniWeights:
    d_model = 560
    W_E = np.zeros((VOCAB_SIZE, d_model))
    for tok in range(256):
        W_E[tok, tok] = 1.0
    W_E[BOS, 256] = 1.0

    h0_v = np.zeros((d_model, 1))
    h0_v[256, 0] = 1.0
    h0_o = np.zeros((1, d_model))
    h0_o[0, 257] = 1.0
    layer0 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=np.zeros((d_model, 1)),
        b1=np.zeros((1,)),
        W2=np.zeros((1, d_model)),
        b2=np.zeros((d_model,)),
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=h0_v,
                W_o=h0_o,
            ),
        ),
    )

    h1_q = np.zeros((d_model, 256))
    h1_k = np.zeros((d_model, 256))
    h1_v = np.zeros((d_model, 256))
    h1_o = np.zeros((256, d_model))
    for i in range(256):
        h1_v[i, i] = 1.0
        h1_o[i, 300 + i] = 1.0
    layer1 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=np.zeros((d_model, 1)),
        b1=np.zeros((1,)),
        W2=np.zeros((1, d_model)),
        b2=np.zeros((d_model,)),
        heads=(HeadWeights(W_q=h1_q, W_k=h1_k, W_v=h1_v, W_o=h1_o),),
    )

    W_U = np.zeros((d_model, VOCAB_SIZE))
    for tok in range(256):
        W_U[300 + tok, tok] = 5.0
    b_U = np.zeros((VOCAB_SIZE,))
    b_U[32] = 0.35
    b_U[10] = 0.3
    for code in range(97, 123):
        b_U[code] = 0.12
    for code in range(65, 91):
        b_U[code] = 0.05
    for code in range(48, 58):
        b_U[code] = 0.02
    return OmniWeights(W_E=W_E, layers=(layer0, layer1), W_U=W_U, b_U=b_U)
'''

_VISION_TEMPLATE = '''"""Generation-0 vision ancestor: BOS-inverse row-band features + L1 prototype head."""

import numpy as np
from zerograd_omni.engine import BOS, VOCAB_SIZE, HeadWeights, LayerWeights, OmniWeights

PROTO = __PROTO__
CLASS_TOKENS = (48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 111, 113, 116, 120, 100)


def build_circuit() -> OmniWeights:
    d_model = 48
    W_E = np.zeros((VOCAB_SIZE, d_model))
    for tok in range(128, 256):
        W_E[tok, 0] = 1.0
    W_E[BOS, 1] = 1.0

    h0_v = np.zeros((d_model, 1))
    h0_v[1, 0] = 1.0
    h0_o = np.zeros((1, d_model))
    h0_o[0, 2] = 1.0
    W1_0 = np.zeros((d_model, 6))
    b1_0 = np.zeros((6,))
    W2_0 = np.zeros((6, d_model))
    for f in range(6):
        W1_0[0, f] = 1.0
        W1_0[2, f] = float(27 + 24 * f)
        b1_0[f] = -2.0
        W2_0[f, 3 + f] = 1.0
    layer0 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1_0,
        b1=b1_0,
        W2=W2_0,
        b2=np.zeros((d_model,)),
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 1)),
                W_k=np.zeros((d_model, 1)),
                W_v=h0_v,
                W_o=h0_o,
            ),
        ),
    )

    h1_v = np.zeros((d_model, 6))
    h1_o = np.zeros((6, d_model))
    for f in range(6):
        h1_v[3 + f, f] = 1.0
        h1_o[f, 20 + f] = 1.0
    W1_1 = np.zeros((d_model, 180))
    b1_1 = np.zeros((180,))
    W2_1 = np.zeros((180, d_model))
__MLP_BODY__
    layer1 = LayerWeights(
        W_q=np.zeros((0, 0, 0)),
        W_k=np.zeros((0, 0, 0)),
        W_v=np.zeros((0, 0, 0)),
        W_o=np.zeros((0, 0, 0)),
        W1=W1_1,
        b1=b1_1,
        W2=W2_1,
        b2=np.zeros((d_model,)),
        heads=(
            HeadWeights(
                W_q=np.zeros((d_model, 6)),
                W_k=np.zeros((d_model, 6)),
                W_v=h1_v,
                W_o=h1_o,
            ),
        ),
    )

    W_U = np.zeros((d_model, VOCAB_SIZE))
__WU_BODY__
    return OmniWeights(W_E=W_E, layers=(layer0, layer1), W_U=W_U, b_U=np.zeros((VOCAB_SIZE,)))
'''

_VISION_MLP_BODY = """    for c in range(15):
        for f in range(6):
            idx = c * 12 + 2 * f
            W1_1[20 + f, idx] = 1.0
            b1_1[idx] = -PROTO[c][f]
            W2_1[idx, 30 + c] = -1.0
            W1_1[20 + f, idx + 1] = -1.0
            b1_1[idx + 1] = PROTO[c][f]
            W2_1[idx + 1, 30 + c] = -1.0
"""

_VISION_WU_BODY = """    for c in range(15):
        W_U[30 + c, CLASS_TOKENS[c]] = 1.0
"""

_VISION_WU_PROBE = """    for f in range(6):
        W_U[20 + f, 200 + f] = 1.0
"""

_VISION_SEED_CACHE: dict[str, str] = {}


def _vision_source(proto: list[list[float]], *, probe: bool) -> str:
    table = "[\n" + "".join(
        "    [" + ", ".join(f"{val:.6f}" for val in row) + "],\n" for row in proto
    ) + "]"
    return (
        _VISION_TEMPLATE.replace("__PROTO__", table)
        .replace("__MLP_BODY__", "" if probe else _VISION_MLP_BODY)
        .replace("__WU_BODY__", _VISION_WU_PROBE if probe else _VISION_WU_BODY)
    )


def _vision_prototypes() -> list[list[float]]:
    """Measure the ancestor's own row-band features on dev set A (dev is agent-visible)."""
    ns: dict[str, Any] = {
        "np": np,
        "math": math,
        "BOS": BOS,
        "IMG_START": IMG_START,
        "IMG_END": IMG_END,
        "VOCAB_SIZE": VOCAB_SIZE,
    }
    src = _vision_source([[0.0] * 6 for _ in range(15)], probe=True)
    exec(compile(src, "<vision_probe>", "exec"), ns)  # noqa: S102
    weights = ns["build_circuit"]()
    dev_set, _ = build_vision_sets()
    sums = [[0.0] * 6 for _ in range(15)]
    counts = [0] * 15
    for label, rows in dev_set:
        ids = [BOS, IMG_START]
        for row in rows:
            ids.extend(255 if ch == "#" else 0 for ch in row)
        ids.append(IMG_END)
        logits = forward(weights, ids)[-1]
        ci = VISION_CLASSES.index(label)
        counts[ci] += 1
        for f in range(6):
            sums[ci][f] += float(logits[200 + f])
    return [[sums[c][f] / max(1, counts[c]) for f in range(6)] for c in range(15)]


def seed_source(track: str) -> str:
    """Return the Generation-0 ancestor source for `track`."""
    if track == "byte_lm_evo":
        return _BYTE_SEED
    if track == "vision_ood_evo":
        if "src" not in _VISION_SEED_CACHE:
            _VISION_SEED_CACHE["src"] = _vision_source(_vision_prototypes(), probe=False)
        return _VISION_SEED_CACHE["src"]
    raise ValueError(f"unknown track: {track}")


# ---------------------------------------------------------------------------
# Restricted subprocess evaluation (mirrors swarm_bench SAFE_BUILTINS sandbox)
# ---------------------------------------------------------------------------
_HARNESS = r"""
import io, json, math, sys
from contextlib import redirect_stdout
import numpy as np
from zerograd_omni.engine import (
    BOS, EOS, IMG_START, IMG_END, VOCAB_SIZE,
    HeadWeights, LayerWeights, OmniWeights,
    count_parameters, forward, next_byte_bpb,
)
_SAFE_MODS = {"math": math, "numpy": np}
import zerograd_omni.engine as _zg_eng
_SAFE_MODS["zerograd_omni.engine"] = _zg_eng
_SAFE_MODS["zerograd_omni"] = sys.modules["zerograd_omni"]


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in _SAFE_MODS:
        return _SAFE_MODS[name]
    raise ImportError(f"disallowed import: {name}")


SAFE_BUILTINS = {
    "__import__": _safe_import, "__build_class__": __build_class__, "object": object,
    "range": range, "len": len, "int": int, "float": float, "str": str, "bool": bool,
    "list": list, "tuple": tuple, "dict": dict, "set": set, "enumerate": enumerate,
    "zip": zip, "sum": sum, "min": min, "max": max, "abs": abs, "round": round,
    "sorted": sorted, "reversed": reversed, "any": any, "all": all, "ord": ord, "chr": chr,
    "isinstance": isinstance, "ValueError": ValueError, "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
}
ns = {
    "__builtins__": SAFE_BUILTINS,
    "np": np, "math": math,
    "BOS": BOS, "EOS": EOS, "IMG_START": IMG_START, "IMG_END": IMG_END, "VOCAB_SIZE": VOCAB_SIZE,
    "HeadWeights": HeadWeights, "LayerWeights": LayerWeights, "OmniWeights": OmniWeights,
}
payload = json.loads(sys.stdin.read())
out_file = payload["out_file"]
nonce = payload["nonce"]
track = payload["track"]
max_params = int(payload["max_params"])
res = {"ok": False, "reason": "not run"}
with redirect_stdout(io.StringIO()):
    exec(compile(payload["code"], "<candidate>", "exec"), ns)
    w = ns["build_circuit"]()
    st = count_parameters(w)
    if st["total_params"] > max_params:
        res = {"ok": False, "reason": "budget exceeded %d" % st["total_params"]}
    else:
        for arr in [w.W_E, w.W_U, w.b_U]:
            assert np.all(np.isfinite(arr)), "non-finite"
        for lyr in w.layers:
            for arr in (lyr.W1, lyr.b1, lyr.W2, lyr.b2):
                assert np.all(np.isfinite(arr)), "non-finite"
            for h in lyr.iter_heads():
                for arr in (h.W_q, h.W_k, h.W_v, h.W_o):
                    assert np.all(np.isfinite(arr)), "non-finite"
        if track == "byte_lm_evo":
            def _bpb(streams):
                rows = []
                for name, text in streams:
                    ids = [BOS] + list(text.encode("utf-8"))
                    rows.append({"name": name, "bpb": float(next_byte_bpb(w, ids, start_idx=1))})
                return rows
            dev_rows = _bpb(payload["dev"])
            test_rows = _bpb(payload["test"])
            dev_metric = math.fsum(r["bpb"] for r in dev_rows) / len(dev_rows)
            test_metric = math.fsum(r["bpb"] for r in test_rows) / len(test_rows)
            res = {
                "ok": True, "reason": "ok",
                "dev_metric": dev_metric, "test_metric": test_metric,
                "dev_breakdown": dev_rows, "test_breakdown": test_rows,
            }
        else:
            toks = payload["class_tokens"]
            names = payload["class_names"]

            def _acc(items):
                per = {}
                correct = 0
                for label, rows in items:
                    ids = [BOS, IMG_START]
                    for row in rows:
                        for ch in row:
                            ids.append(255 if ch == "#" else 0)
                    ids.append(IMG_END)
                    lg = forward(w, ids)[-1]
                    best = 0
                    for i in range(len(toks)):
                        if float(lg[toks[i]]) > float(lg[toks[best]]):
                            best = i
                    ok = names[best] == label
                    correct += int(ok)
                    slot = per.setdefault(label, {"label": label, "n": 0, "correct": 0})
                    slot["n"] += 1
                    slot["correct"] += int(ok)
                rows_out = [per[k] for k in sorted(per)]
                return correct / len(items), rows_out
            dev_acc, dev_rows = _acc(payload["dev"])
            test_acc, test_rows = _acc(payload["test"])
            res = {
                "ok": True, "reason": "ok",
                "dev_metric": float(dev_acc), "test_metric": float(test_acc),
                "dev_breakdown": dev_rows, "test_breakdown": test_rows,
            }
    res["total_params"] = int(st["total_params"])
    res["nonzero_params"] = int(st["nonzero_params"])
    res["sparsity_pct"] = float(st["sparsity_pct"])
with open(out_file, "w", encoding="utf-8") as fh:
    json.dump({"nonce": nonce, "res": res}, fh)
"""

_DRIVE_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>]+")
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:[^\s\"'<>]+/)+[^\s\"'<>]*")


def redact_paths(text: str, *roots: str) -> str:
    """Strip local filesystem paths from subprocess stderr / reasons before persisting."""
    out = text
    for root in roots:
        if root:
            out = out.replace(root, "<redacted>")
            out = out.replace(root.replace("\\", "/"), "<redacted>")
    out = _DRIVE_PATH_RE.sub("<path>", out)
    return _POSIX_PATH_RE.sub("<path>", out)


def _payload_for(track: str) -> dict[str, Any]:
    if track == "byte_lm_evo":
        dev = [[name, text] for name, text in DEV_BYTE_STREAMS]
        test = [[name, text] for name, text in heldout_byte_streams()]
    else:
        dev_set, test_set = build_vision_sets()
        dev = [[label, rows] for label, rows in dev_set]
        test = [[label, rows] for label, rows in test_set]
    return {
        "dev": dev,
        "test": test,
        "class_tokens": list(VISION_CLASS_TOKENS),
        "class_names": list(VISION_CLASSES),
        "max_params": MAX_EVO_PARAMS,
    }


def _failure(track: str, reason: str, *, audit_ok: bool) -> dict[str, Any]:
    return {
        "audit_ok": audit_ok,
        "ok": False,
        "dev_metric": _WORST_METRIC[track],
        "test_metric": None,
        "dev_breakdown": [],
        "test_breakdown": [],
        "reason": reason[:240],
        "total_params": 0,
        "nonzero_params": 0,
        "sparsity_pct": 0.0,
    }


def evaluate_candidate(track: str, code: str, *, timeout_s: float = 240.0) -> dict[str, Any]:
    """AST-audit then score `code` in a restricted subprocess; held-out metrics stay parent-side."""
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    if not code or not code.strip():
        return _failure(track, "no python code block", audit_ok=False)
    aud = audit_source_code(code, label="candidate.py")
    if not aud.ok:
        return _failure(track, "; ".join(aud.reasons), audit_ok=False)

    payload = _payload_for(track)
    payload["code"] = code
    payload["track"] = track
    with tempfile.TemporaryDirectory(prefix="zg_evo_") as tmp:
        out_file = str(Path(tmp) / "verdict.json")
        nonce = secrets.token_hex(16)
        payload["out_file"] = out_file
        payload["nonce"] = nonce
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _HARNESS],
                input=json.dumps(payload),
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _failure(track, "eval timeout", audit_ok=True)
        if proc.returncode != 0 or not Path(out_file).is_file():
            reason = redact_paths(proc.stderr or "missing verdict file", tmp, str(Path.cwd()))
            return _failure(track, reason[-240:], audit_ok=True)
        try:
            wrap = json.loads(Path(out_file).read_text(encoding="utf-8"))
            if wrap.get("nonce") != nonce:
                raise ValueError("verdict nonce mismatch")
            res = dict(wrap["res"])
        except Exception as exc:  # noqa: BLE001
            return _failure(track, redact_paths(f"bad verdict: {exc}", tmp), audit_ok=True)

    if not res.get("ok"):
        return _failure(track, str(res.get("reason", "candidate rejected")), audit_ok=True)
    return {
        "audit_ok": True,
        "ok": True,
        "dev_metric": float(res["dev_metric"]),
        "test_metric": float(res["test_metric"]),
        "dev_breakdown": list(res.get("dev_breakdown", [])),
        "test_breakdown": list(res.get("test_breakdown", [])),
        "reason": "ok",
        "total_params": int(res["total_params"]),
        "nonzero_params": int(res["nonzero_params"]),
        "sparsity_pct": float(res["sparsity_pct"]),
    }


# ---------------------------------------------------------------------------
# Swarm schedule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WorkerSpec:
    worker_id: int
    config_name: str
    model: str
    effort: str | None
    angle: str


_BYTE_ANGLES: tuple[str, ...] = (
    "deeper multi-lag induction: add 2-gram and 3-gram copy heads on the position channel",
    "dynamic position scaling: add 1/p-scaled position channels for sharp long-range attention",
    "sparse n-gram routing: gate copy heads with ReLU thresholds on the position channel",
    "narrower sparse heads: cut nonzero parameters while preserving next-byte copy quality",
    "calibrated byte prior: reshape the unembedding bias with sharper frequency tiers",
    "multi-head ensemble: add an independent second copy head and sum its logits",
    "shift-invariant pooling: blend recent-byte context with a longer uniform average",
    "tie-break calibration: rescale per-head output channels so no byte class saturates",
)

_VISION_ANGLES: tuple[str, ...] = (
    "edge/corner orientation filters: add ReLU stroke detectors gated by the position channel",
    "shift-invariant pooling: average features over several shifted position bands",
    "finer row-band features: split the 12 rows into more position-gated bands",
    "dynamic position scaling: add 1/p-scaled channels for stable position gating",
    "prototype refinement: rescale per-band distances and sharpen class margins",
    "narrower sparse heads: reduce nonzero parameters while keeping dev accuracy",
    "tie-break calibration: add per-class bias offsets to break L1-distance ties",
    "multi-head ensemble: add a second independent feature head and sum its logits",
)

TRACK_SPECS: dict[str, str] = {
    "byte_lm_evo": (
        "Evolve `build_circuit() -> OmniWeights` (pure NumPy, ZERO training, NO positional encoding, "
        "NO LayerNorm, `<= 5_000_000` total params) that MINIMIZES mean `next_byte_bpb` over three "
        "unseen dev byte streams (English prose, Python code, log lines). Only dev scores are shown."
    ),
    "vision_ood_evo": (
        "Evolve `build_circuit() -> OmniWeights` (pure NumPy, ZERO training, NO positional encoding, "
        "NO LayerNorm, `<= 5_000_000` total params) that MAXIMIZES accuracy over 45 hand-authored "
        "12x12 ASCII bitmaps from 15 classes (`0`-`9`, circle, square, triangle, cross, diamond). "
        "Input sequence is `[BOS, IMG_START, 144 pixel tokens (0 or 255), IMG_END]`; the class is read "
        "from the logits at the final `IMG_END` position over these token ids: digits use `ord(digit)`, "
        "circle=`ord('o')`, square=`ord('q')`, triangle=`ord('t')`, cross=`ord('x')`, diamond=`ord('d')`. "
        "Tie-break: fewer `nonzero_params`. Only dev scores are shown."
    ),
}

_ENGINE_API_DOC = """Available immutable API from `zerograd_omni.engine`:
```python
VOCAB_SIZE = 272; BOS = 256; IMG_START = 258; IMG_END = 259
@dataclass(frozen=True)
class HeadWeights:
    W_q: np.ndarray  # (d_model, d_head)
    W_k: np.ndarray  # (d_model, d_head)
    W_v: np.ndarray  # (d_model, d_head)
    W_o: np.ndarray  # (d_head, d_model)
@dataclass(frozen=True)
class LayerWeights:
    # If `heads=(h0, ...)` is given, W_q/W_k/W_v/W_o must be empty `np.zeros((0, 0, 0))`.
    W_q: np.ndarray; W_k: np.ndarray; W_v: np.ndarray; W_o: np.ndarray
    W1: np.ndarray  # (d_model, d_mlp)
    b1: np.ndarray  # (d_mlp,)
    W2: np.ndarray  # (d_mlp, d_model)
    b2: np.ndarray  # (d_model,)
    heads: tuple[HeadWeights, ...] | None = None
@dataclass(frozen=True)
class OmniWeights:
    W_E: np.ndarray  # (VOCAB_SIZE, d_model)
    layers: tuple[LayerWeights, ...]
    W_U: np.ndarray  # (d_model, VOCAB_SIZE)
    b_U: np.ndarray  # (VOCAB_SIZE,)
```
Forward pass (NO positional encoding, NO LayerNorm):
  `X = W_E[token_ids]`
  for each layer:
    `X = X + sum_h softmax(Q_h @ K_h.T / sqrt(d_h) + causal_mask) @ V_h @ O_h`
    `X = X + max(0, X @ W1 + b1) @ W2 + b2`
  `logits = X @ W_U + b_U`
A head whose `W_q`/`W_k` are all-zero attends uniformly, so its output at position `t` is the
running mean over positions `0..t` (this is how a BOS-only value yields `1 / (t + 1)`).
"""

_PROMPT = """You are evolving a **ZERO-TRAINING, ZERO-PYTORCH** Decoder-Only Transformer weight matrix.

## Track: `{track}` (generation {generation}, worker {worker_id})
{spec}

## Engine Specification
{engine_api_doc}

## Ancestors (dev scores only; held-out scores and samples are never provided)
{ancestors}

## Your assigned structural improvement angle
{angle}

## Strict Rules (mechanically AST-audited)
1. Output ONE ```python block defining `def build_circuit() -> OmniWeights:` using ONLY `math`,
   `numpy`, and `zerograd_omni.engine`.
2. FORBIDDEN: `torch`, `scipy`, `sklearn`, `lstsq`, `pinv`, `polyfit`, `minimize`, `grad`,
   `random`, `open`, `eval`, `exec`, `getattr`, file or shell access, or any weight fitting.
3. `total_params` must be `<= 5_000_000` and every weight finite (`float64`).
4. Keep the ancestor's working structure and change one structural idea from your angle.
"""


def build_prompt(
    track: str, generation: int, worker: WorkerSpec, ancestors: Sequence[dict[str, Any]]
) -> str:
    """Assemble a prompt containing ONLY dev-visible information (never held-out data)."""
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    blocks: list[str] = []
    for rank, anc in enumerate(ancestors[:2], start=1):
        blocks.append(
            f"### Ancestor {rank} (worker {anc.get('worker_id')}, dev_score={anc.get('dev_metric')})\n"
            f"dev breakdown: {json.dumps(anc.get('dev_breakdown', []), ensure_ascii=False)}\n"
            f"```python\n{anc.get('code', '')}\n```"
        )
    if not blocks:
        blocks.append("### (no ancestors available)")
    return _PROMPT.format(
        track=track,
        generation=generation,
        worker_id=worker.worker_id,
        spec=TRACK_SPECS[track],
        engine_api_doc=_ENGINE_API_DOC,
        ancestors="\n\n".join(blocks),
        angle=worker.angle,
    )


def default_workers(track: str, workers: int) -> list[WorkerSpec]:
    """`workers` slots alternating `minimax-m4-max` and `minimax-m4-high` with distinct angles."""
    angles = _BYTE_ANGLES if track == "byte_lm_evo" else _VISION_ANGLES
    specs: list[WorkerSpec] = []
    for i in range(workers):
        max_cfg = i % 2 == 0
        specs.append(
            WorkerSpec(
                worker_id=i,
                config_name="minimax-m4-max" if max_cfg else "minimax-m4-high",
                model="minimax/MiniMax-M4",
                effort="max" if max_cfg else "high",
                angle=angles[i % len(angles)],
            )
        )
    return specs


def rank_key(track: str, rec: dict[str, Any]) -> tuple[float, int]:
    if track == "byte_lm_evo":
        return (float(rec["dev_metric"]), int(rec["nonzero_params"]))
    return (-float(rec["dev_metric"]), int(rec["nonzero_params"]))


def _atomic_write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _curve_entry(track: str, generation: int, records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r.get("ok")]
    entry: dict[str, Any] = {
        "generation": generation,
        "n_candidates": len(records),
        "n_valid": len(valid),
        "gen_tokens": int(sum(int(r.get("total_tokens", 0)) for r in records)),
        "audit_rejections": int(sum(1 for r in records if not r.get("audit_ok"))),
    }
    if valid:
        best = min(valid, key=lambda r: rank_key(track, r))
        entry.update(
            {
                "best_dev": round(float(best["dev_metric"]), 6),
                "best_test_at_best_dev": (
                    round(float(best["test_metric"]), 6) if best.get("test_metric") is not None else None
                ),
                "mean_valid_dev": round(
                    math.fsum(float(r["dev_metric"]) for r in valid) / len(valid), 6
                ),
                "best_nonzero_params": int(best["nonzero_params"]),
                "min_valid_nonzero_params": int(min(int(r["nonzero_params"]) for r in valid)),
                "best_worker_id": int(best["worker_id"]),
            }
        )
    else:
        entry.update(
            {
                "best_dev": _WORST_METRIC[track],
                "best_test_at_best_dev": None,
                "mean_valid_dev": _WORST_METRIC[track],
                "best_nonzero_params": 0,
                "best_worker_id": -1,
            }
        )
    return entry


def _record_base(track: str, generation: int, worker_id: int, code: str) -> dict[str, Any]:
    return {
        "track": track,
        "generation": generation,
        "worker_id": worker_id,
        "status": "completed",
        "code": code,
    }


def _load_cached(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if rec.get("status") != "completed":
        return None
    if rec.get("turn_actual_models") != rec.get("turn_models"):
        return None
    return rec


def run_evolution(
    track: str,
    results_dir: Path,
    *,
    generations: int = 8,
    workers: int = 8,
    llm_concurrency: int = 8,
    llm_timeout_s: int = 480,
    dry_run: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Run one evolutionary track; checkpoint every candidate atomically for clean resume."""
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    raw_dir = results_dir / "evolution" / "raw"
    evo_dir = results_dir / "evolution"
    cwd = results_dir / "evolution" / "tmp" / "mcode_cwd"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cwd.mkdir(parents=True, exist_ok=True)
    runner = McodeExecRunner()
    specs = default_workers(track, workers)
    n_gens = 0 if dry_run else max(0, generations)
    all_records: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    errors: list[str] = []
    t0 = time.perf_counter()

    seed_path = raw_dir / f"{track}_g0_w0.json"
    seed_rec = _load_cached(seed_path) if resume else None
    if seed_rec is None:
        code = seed_source(track)
        ev = evaluate_candidate(track, code)
        seed_rec = _record_base(track, 0, 0, code)
        seed_rec.update(ev)
        seed_rec.update(
            {
                "config": "seed",
                "model": None,
                "effort": None,
                "total_tokens": 0,
                "turn_models": [],
                "turn_actual_models": [],
            }
        )
        _atomic_write(seed_path, seed_rec)
    all_records.append(seed_rec)
    curve.append(_curve_entry(track, 0, [seed_rec]))
    print(
        f"[evolution:{track}] gen0 seed dev={seed_rec['dev_metric']:.4f} "
        f"test={seed_rec.get('test_metric')} nz={seed_rec['nonzero_params']}",
        flush=True,
    )

    for gen in range(1, n_gens + 1):
        ancestors = sorted(
            (r for r in all_records if r.get("ok")),
            key=lambda r: rank_key(track, r),
        )[:2]
        gen_records: list[dict[str, Any]] = []

        def _one(
            spec: WorkerSpec,
            gen: int = gen,
            ancestors: list[dict[str, Any]] = ancestors,
        ) -> dict[str, Any]:
            out_p = raw_dir / f"{track}_g{gen}_w{spec.worker_id}.json"
            cached = _load_cached(out_p) if resume else None
            if cached is not None:
                return cached
            prompt = build_prompt(track, gen, spec, ancestors)
            tr: TurnResult = runner.run_turn(
                prompt=prompt,
                model=spec.model,
                session_id=None,
                cwd=cwd,
                timeout_s=llm_timeout_s,
                effort=spec.effort,
            )
            code = extract_python_code(tr.raw_output)
            ev = evaluate_candidate(track, code)
            rec = _record_base(track, gen, spec.worker_id, code)
            rec.update(ev)
            rec.update(
                {
                    "config": spec.config_name,
                    "model": spec.model,
                    "effort": spec.effort,
                    "angle": spec.angle,
                    "input_tokens": tr.input_tokens,
                    "output_tokens": tr.output_tokens,
                    "cache_read_tokens": tr.cache_read_tokens,
                    "total_tokens": tr.total_tokens,
                    "duration_ms": tr.duration_ms,
                    "turn_models": [spec.model],
                    "turn_actual_models": [tr.actual_model],
                }
            )
            _atomic_write(out_p, rec)
            return rec

        with ThreadPoolExecutor(max_workers=max(1, llm_concurrency)) as pool:
            futs = {pool.submit(_one, spec): spec for spec in specs}
            for fut in as_completed(futs):
                spec = futs[fut]
                try:
                    rec = fut.result()
                    gen_records.append(rec)
                    print(
                        f"[evolution:{track}] g{gen} w{spec.worker_id} ({spec.config_name}) "
                        f"dev={rec['dev_metric']:.4f} aud={rec['audit_ok']} "
                        f"nz={rec['nonzero_params']} tok={rec.get('total_tokens', 0)}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = f"{track} g{gen} w{spec.worker_id}: {redact_paths(str(exc))}"
                    errors.append(msg)
                    print(f"[evolution:{track}][ERROR] {msg}", flush=True)

        gen_records.sort(key=lambda r: int(r["worker_id"]))
        all_records.extend(gen_records)
        curve.append(_curve_entry(track, gen, gen_records))

    valid = [r for r in all_records if r.get("ok")]
    best = min(valid, key=lambda r: rank_key(track, r)) if valid else seed_rec
    (evo_dir / f"best_{track}.py").write_text(best.get("code", ""), encoding="utf-8")

    bundle = {
        "track": track,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": dry_run,
        "generations_requested": generations,
        "workers": workers,
        "llm_concurrency": llm_concurrency,
        "llm_timeout_s": llm_timeout_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "errors": errors[:25],
        "curve": curve,
        "best": {
            "generation": int(best["generation"]),
            "worker_id": int(best["worker_id"]),
            "dev_metric": round(float(best["dev_metric"]), 6),
            "test_metric": (
                round(float(best["test_metric"]), 6) if best.get("test_metric") is not None else None
            ),
            "total_params": int(best["total_params"]),
            "nonzero_params": int(best["nonzero_params"]),
            "best_source": f"evolution/best_{track}.py",
        },
    }
    _merge_results(results_dir / "evolution_results.json", track, bundle)
    return bundle


def _merge_results(path: Path, track: str, bundle: dict[str, Any]) -> None:
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            data = {}
    tracks = data.get("tracks")
    if not isinstance(tracks, dict):
        tracks = {}
    tracks[track] = bundle
    summary = {
        name: {
            "generations": len(tb.get("curve", [])),
            "best_dev": tb.get("best", {}).get("dev_metric"),
            "best_test": tb.get("best", {}).get("test_metric"),
            "best_nonzero_params": tb.get("best", {}).get("nonzero_params"),
            "errors": len(tb.get("errors", [])),
        }
        for name, tb in sorted(tracks.items())
    }
    _atomic_write(
        path,
        {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "max_params": MAX_EVO_PARAMS,
            "tracks": tracks,
            "summary": summary,
        },
    )


_ = (OmniWeights, np)
