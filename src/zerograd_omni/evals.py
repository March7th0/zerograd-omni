"""Six strictly separated dev & held-out evaluations for ZeroGrad-Omni.

Capabilities evaluated through the immutable pure-NumPy `engine.py`:
  1. `vision_native` — 12x12 grayscale digits (0-9) + shapes (circle, square, triangle, cross, diamond)
  2. `tool_calling`  — live multi-turn `<TOOL_CALL>` -> `<TOOL_RES>` -> `<ANS>` across 4 tools + abstention
  3. `exact_arith`   — 16-to-32-digit unseen addition & subtraction with cascading carries
  4. `ic_memory`     — Zorvantis novel-word induction bits-drop + unseen multi-byte KV retrieval
  5. `logic_dyck`    — Dyck-2 (`()`, `[]`) balance (incl. cross-nesting `([)]`) + Boolean expressions
  6. `byte_lm`       — held-out English prose + Python code bits/byte vs uniform/zlib/bz2
"""

from __future__ import annotations

import base64
import bz2
import math
import random
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from zerograd_omni.engine import (
    ANS_END,
    ANS_START,
    BOS,
    EOS,
    IMG_END,
    IMG_START,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RES,
    TOOL_RES_END,
    OmniWeights,
    decode_tokens,
    encode_bytes,
    forward,
    generate,
    next_byte_bpb,
)

VISION_CLASSES: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "circle",
    "square",
    "triangle",
    "cross",
    "diamond",
)
VISION_SIZE = 12
DEV_SEED = 2026_0101
TEST_SEED = 2026_9999


# ---------------------------------------------------------------------------
# 1. Pure analytical geometric 12x12 glyph/shape renderer (zero external data)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 1b. Independent OOD hand-authored 12x12 ASCII bitmap glyphs (zero SDF reuse)
# ---------------------------------------------------------------------------
_CROSS_STYLE_BITMAPS: dict[str, list[str]] = {
    "0": [
        "............",
        "....####....",
        "...#....#...",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "...#....#...",
        "....####....",
        "............",
    ],
    "1": [
        "............",
        "......#.....",
        ".....##.....",
        "....#.#.....",
        "......#.....",
        "......#.....",
        "......#.....",
        "......#.....",
        "......#.....",
        "....#####...",
        "............",
        "............",
    ],
    "7": [
        "............",
        "..#######...",
        "........#...",
        ".......#....",
        "......#.....",
        ".....#......",
        ".....#......",
        "....#.......",
        "....#.......",
        "...#........",
        "............",
        "............",
    ],
    "square": [
        "............",
        "............",
        "..########..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..#......#..",
        "..########..",
        "............",
        "............",
    ],
    "cross": [
        "............",
        ".....##.....",
        ".....##.....",
        ".....##.....",
        ".....##.....",
        ".##########.",
        ".##########.",
        ".....##.....",
        ".....##.....",
        ".....##.....",
        "............",
        "............",
    ],
    "circle": [
        "............",
        "....####....",
        "...#....#...",
        "..#......#..",
        ".#........#.",
        ".#........#.",
        ".#........#.",
        "..#......#..",
        "...#....#...",
        "....####....",
        "............",
        "............",
    ],
    "diamond": [
        "............",
        ".....##.....",
        "....#..#....",
        "...#....#...",
        "..#......#..",
        ".#........#.",
        "..#......#..",
        "...#....#...",
        "....#..#....",
        ".....##.....",
        "............",
        "............",
    ],
    "triangle": [
        "............",
        ".....##.....",
        "....#..#....",
        "....#..#....",
        "...#....#...",
        "...#....#...",
        "..#......#..",
        "..#......#..",
        ".#........#.",
        ".##########.",
        "............",
        "............",
    ],
}


def build_cross_style_vision() -> list[tuple[np.ndarray, str]]:
    """Independent hand-authored 12x12 ASCII bitmaps (NOT produced by `sdf_template`)."""
    samples: list[tuple[np.ndarray, str]] = []
    for label, rows in _CROSS_STYLE_BITMAPS.items():
        arr = np.zeros((VISION_SIZE, VISION_SIZE), dtype=np.uint8)
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == "#":
                    arr[r, c] = 255
        samples.append((arr, label))
    return samples


def _seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _arc_dist(
    px: float,
    py: float,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    min_y: float = -99.0,
    max_y: float = 99.0,
) -> float:
    best = 99.0
    steps = 32
    for i in range(steps):
        a0 = 2.0 * math.pi * i / steps
        a1 = 2.0 * math.pi * (i + 1) / steps
        x0, y0 = cx + rx * math.cos(a0), cy + ry * math.sin(a0)
        x1, y1 = cx + rx * math.cos(a1), cy + ry * math.sin(a1)
        if min_y <= 0.5 * (y0 + y1) <= max_y:
            best = min(best, _seg_dist(px, py, x0, y0, x1, y1))
    return best


def canonical_glyph_matrix(label: str, *, size: int = VISION_SIZE) -> np.ndarray:
    """Analytical SDF glyph/shape template in [0, 1]^(size x size)."""
    # Coordinates normalized to [0, 11]
    s = (size - 1) / 11.0
    img = np.zeros((size, size), dtype=np.float64)
    for r in range(size):
        for c in range(size):
            x, y = c / s, r / s
            d = 99.0
            if label == "0":
                d = _arc_dist(x, y, 5.5, 5.5, 2.8, 4.0)
            elif label == "1":
                d = min(_seg_dist(x, y, 6.0, 1.5, 6.0, 9.5), _seg_dist(x, y, 4.2, 3.0, 6.0, 1.5))
            elif label == "2":
                d = min(
                    _seg_dist(x, y, 3.0, 2.2, 8.0, 2.2),
                    _seg_dist(x, y, 8.0, 2.2, 8.0, 5.3),
                    _seg_dist(x, y, 8.0, 5.3, 3.0, 9.2),
                    _seg_dist(x, y, 3.0, 9.2, 8.3, 9.2),
                )
            elif label == "3":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.0, 1.8),
                    _seg_dist(x, y, 8.0, 1.8, 8.0, 9.2),
                    _seg_dist(x, y, 4.2, 5.5, 8.0, 5.5),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                )
            elif label == "4":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 5.8),
                    _seg_dist(x, y, 3.0, 5.8, 8.5, 5.8),
                    _seg_dist(x, y, 7.2, 1.8, 7.2, 9.4),
                )
            elif label == "5":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.2, 1.8),
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 5.3),
                    _seg_dist(x, y, 3.0, 5.3, 8.0, 5.3),
                    _seg_dist(x, y, 8.0, 5.3, 8.0, 9.2),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                )
            elif label == "6":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 9.2),
                    _seg_dist(x, y, 3.0, 1.8, 7.8, 1.8),
                    _seg_dist(x, y, 3.0, 5.4, 8.0, 5.4),
                    _seg_dist(x, y, 8.0, 5.4, 8.0, 9.2),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                )
            elif label == "7":
                d = min(
                    _seg_dist(x, y, 2.5, 1.8, 8.5, 1.8),
                    _seg_dist(x, y, 8.5, 1.8, 4.3, 9.4),
                )
            elif label == "8":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.0, 1.8),
                    _seg_dist(x, y, 3.0, 5.5, 8.0, 5.5),
                    _seg_dist(x, y, 3.0, 9.2, 8.0, 9.2),
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 9.2),
                    _seg_dist(x, y, 8.0, 1.8, 8.0, 9.2),
                )
            elif label == "9":
                d = min(
                    _seg_dist(x, y, 3.0, 1.8, 8.0, 1.8),
                    _seg_dist(x, y, 3.0, 1.8, 3.0, 5.5),
                    _seg_dist(x, y, 3.0, 5.5, 8.0, 5.5),
                    _seg_dist(x, y, 8.0, 1.8, 8.0, 9.2),
                    _seg_dist(x, y, 3.5, 9.2, 8.0, 9.2),
                )
            elif label == "circle":
                d = abs(math.hypot(x - 5.5, y - 5.5) - 3.7)
            elif label == "square":
                d = min(
                    _seg_dist(x, y, 2.0, 2.0, 9.0, 2.0),
                    _seg_dist(x, y, 9.0, 2.0, 9.0, 9.0),
                    _seg_dist(x, y, 9.0, 9.0, 2.0, 9.0),
                    _seg_dist(x, y, 2.0, 9.0, 2.0, 2.0),
                )
            elif label == "triangle":
                d = min(
                    _seg_dist(x, y, 5.5, 1.6, 9.4, 9.0),
                    _seg_dist(x, y, 9.4, 9.0, 1.6, 9.0),
                    _seg_dist(x, y, 1.6, 9.0, 5.5, 1.6),
                )
            elif label == "cross":
                d = min(
                    _seg_dist(x, y, 5.5, 1.5, 5.5, 9.5),
                    _seg_dist(x, y, 1.5, 5.5, 9.5, 5.5),
                )
            elif label == "diamond":
                d = min(
                    _seg_dist(x, y, 5.5, 1.3, 9.7, 5.5),
                    _seg_dist(x, y, 9.7, 5.5, 5.5, 9.7),
                    _seg_dist(x, y, 5.5, 9.7, 1.3, 5.5),
                    _seg_dist(x, y, 1.3, 5.5, 5.5, 1.3),
                )
            else:
                raise ValueError(f"unknown label: {label}")
            # Smooth anti-aliased stroke
            img[r, c] = max(0.0, min(1.0, 1.35 - d))
    return img


def render_vision_sample(label: str, rng: random.Random) -> np.ndarray:
    base = canonical_glyph_matrix(label)
    dr = rng.choice([-1, 0, 1])
    dc = rng.choice([-1, 0, 1])
    thickness = rng.uniform(0.88, 1.15)
    out = np.zeros_like(base)
    for r in range(VISION_SIZE):
        for c in range(VISION_SIZE):
            sr, sc = r - dr, c - dc
            if 0 <= sr < VISION_SIZE and 0 <= sc < VISION_SIZE:
                out[r, c] = min(1.0, max(0.0, base[sr, sc] * thickness))
    # Salt-and-pepper noise (1-2 pixels)
    for _ in range(rng.choice([0, 1, 2])):
        nr, nc = rng.randrange(VISION_SIZE), rng.randrange(VISION_SIZE)
        out[nr, nc] = 1.0 if out[nr, nc] < 0.5 else 0.0
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Live multi-turn tool implementations
# ---------------------------------------------------------------------------
KV_STORE: dict[str, str] = {
    "alpha": "42",
    "beta": "99",
    "gamma": "137",
    "delta": "256",
    "omega": "777",
    "host": "db01",
    "port": "5432",
    "mode": "strict",
}


def execute_tool(tool: str, arg: str) -> str:
    if tool == "calc":
        allowed = set("0123456789+-*() ")
        if not arg or any(ch not in allowed for ch in arg):
            return "ERR"
        try:
            # Safe arithmetic only via AST
            import ast

            node = ast.parse(arg, mode="eval").body

            def _ev(n: ast.AST) -> int:
                if isinstance(n, ast.Constant) and isinstance(n.value, int):
                    return n.value
                if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                    return -_ev(n.operand)
                if isinstance(n, ast.BinOp):
                    lv, r = _ev(n.left), _ev(n.right)
                    if isinstance(n.op, ast.Add):
                        return lv + r
                    if isinstance(n.op, ast.Sub):
                        return lv - r
                    if isinstance(n.op, ast.Mult):
                        return lv * r
                raise ValueError("bad expr")

            return str(_ev(node))
        except Exception:  # noqa: BLE001
            return "ERR"
    if tool == "kv_get":
        return KV_STORE.get(arg.strip(), "NOT_FOUND")
    if tool == "unit_conv":
        s = arg.strip()
        if s.endswith("km->m"):
            return f"{int(s[:-5]) * 1000}m"
        if s.endswith("m->cm"):
            return f"{int(s[:-5]) * 100}cm"
        if s.endswith("kg->g"):
            return f"{int(s[:-5]) * 1000}g"
        return "ERR"
    if tool == "b64_enc":
        return base64.b64encode(arg.encode("utf-8")).decode("ascii")
    return "ERR"


# ---------------------------------------------------------------------------
# Held-out datasets (strictly deterministic by seed)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalSuites:
    vision: list[tuple[np.ndarray, str]]
    tools: list[dict[str, str]]
    arith: list[tuple[str, str]]
    zorvantis: list[tuple[str, str]]
    kv_mem: list[tuple[str, str]]
    logic: list[tuple[str, str]]
    byte_lm_texts: list[tuple[str, str]]


def _rand_word(rng: random.Random, length: int = 9) -> str:
    cons = "bcdfghjklmnpqrstvwxz"
    vows = "aeiou"
    return "".join(
        (cons if i % 2 == 0 else vows)[rng.randrange(len(cons if i % 2 == 0 else vows))]
        for i in range(length)
    )


def _dyck_gen(rng: random.Random, valid: bool) -> str:
    pairs = [("(", ")"), ("[", "]")]
    n_pairs = rng.randint(2, 6)
    s = ""
    stack: list[str] = []
    for _ in range(n_pairs * 2):
        if not stack or (len(s) < n_pairs * 2 - len(stack) and rng.random() < 0.5):
            o, c = rng.choice(pairs)
            s += o
            stack.append(c)
        else:
            s += stack.pop()
    if valid:
        return s
    # Introduce real structural defect (cross-nesting, mismatch, or premature close)
    kind = rng.choice(["cross", "drop", "swap"])
    if kind == "cross" and len(s) >= 4:
        return "([)]" if rng.random() < 0.5 else "[(])"
    if kind == "drop":
        idx = rng.randrange(len(s))
        return s[:idx] + s[idx + 1 :]
    return ")" + s


def build_eval_suites(split: str = "test") -> EvalSuites:
    if split == "dev":
        rng = random.Random(DEV_SEED)
        n_vis, n_tool, n_arith, n_zorv, n_kv, n_logic = 60, 40, 40, 25, 30, 40
    elif split == "test":
        rng = random.Random(TEST_SEED)
        n_vis, n_tool, n_arith, n_zorv, n_kv, n_logic = 300, 150, 200, 100, 150, 200
    else:
        raise ValueError(f"unknown split: {split}")

    # 1. Vision
    vision = [
        (
            render_vision_sample(VISION_CLASSES[i % len(VISION_CLASSES)], rng),
            VISION_CLASSES[i % len(VISION_CLASSES)],
        )
        for i in range(n_vis)
    ]

    # 2. Tool calling (4 tools + no-tool abstention)
    tools: list[dict[str, str]] = []
    keys = list(KV_STORE.keys())
    for i in range(n_tool):
        kind = i % 5
        if kind == 0:
            a, b = rng.randint(10, 999), rng.randint(10, 999)
            op = rng.choice(["+", "-", "*"])
            arg = f"{a}{op}{b}"
            tools.append(
                {
                    "prompt": f"REQ:compute {arg}",
                    "expected_tool": "calc",
                    "expected_arg": arg,
                    "expected_ans": execute_tool("calc", arg),
                }
            )
        elif kind == 1:
            k = rng.choice(keys)
            tools.append(
                {
                    "prompt": f"REQ:fetch {k}",
                    "expected_tool": "kv_get",
                    "expected_arg": k,
                    "expected_ans": execute_tool("kv_get", k),
                }
            )
        elif kind == 2:
            val = rng.randint(1, 50)
            unit = rng.choice(["km->m", "m->cm", "kg->g"])
            arg = f"{val}{unit}"
            tools.append(
                {
                    "prompt": f"REQ:convert {arg}",
                    "expected_tool": "unit_conv",
                    "expected_arg": arg,
                    "expected_ans": execute_tool("unit_conv", arg),
                }
            )
        elif kind == 3:
            w = _rand_word(rng, rng.randint(4, 7))
            tools.append(
                {
                    "prompt": f"REQ:encode {w}",
                    "expected_tool": "b64_enc",
                    "expected_arg": w,
                    "expected_ans": execute_tool("b64_enc", w),
                }
            )
        else:
            w = _rand_word(rng, rng.randint(3, 6))
            tools.append(
                {"prompt": f"REQ:say {w}", "expected_tool": "", "expected_arg": "", "expected_ans": w}
            )

    # 3. Exact 16-to-32-digit arithmetic
    arith: list[tuple[str, str]] = []
    for i in range(n_arith):
        d = rng.randint(16, 32)
        if i % 5 == 0:
            # Cascading carry torture case
            a = int("9" * d)
            b = rng.randint(1, 9999)
            arith.append((f"ADD:{a}+{b}=", str(a + b)))
        elif i % 2 == 0:
            a = rng.randint(10 ** (d - 1), 10**d - 1)
            b = rng.randint(10 ** (d - 1), 10**d - 1)
            arith.append((f"ADD:{a}+{b}=", str(a + b)))
        else:
            a = rng.randint(10 ** (d - 1), 10**d - 1)
            b = rng.randint(10 ** (d - 1), 10**d - 1)
            if b > a:
                a, b = b, a
            arith.append((f"SUB:{a}-{b}=", str(a - b)))

    # 4. In-context memory (Zorvantis + KV)
    zorvantis: list[tuple[str, str]] = []
    for _ in range(n_zorv):
        word = _rand_word(rng, 10).capitalize()
        passage = f"The explorer visited {word} near the river. Later everyone returned to {word}."
        zorvantis.append((passage, word))

    kv_mem: list[tuple[str, str]] = []
    for _ in range(n_kv):
        n_pairs = rng.randint(3, 6)
        pairs: list[tuple[str, str]] = []
        used: set[str] = set()
        for _j in range(n_pairs):
            k = _rand_word(rng, 3)
            while k in used:
                k = _rand_word(rng, 3)
            used.add(k)
            v = str(rng.randint(100, 9999))
            pairs.append((k, v))
        qk, qv = rng.choice(pairs)
        prompt = "MEM:" + ";".join(f"{k}={v}" for k, v in pairs) + f";Q:{qk}?"
        kv_mem.append((prompt, qv))

    # 5. Logic & Dyck-2
    logic: list[tuple[str, str]] = []
    for i in range(n_logic):
        if i % 2 == 0:
            ok = (i // 2) % 2 == 0
            s = _dyck_gen(rng, ok)
            logic.append((f"DYCK:{s}=", "1" if ok else "0"))
        else:
            a, b, c = rng.choice([0, 1]), rng.choice([0, 1]), rng.choice([0, 1])
            form = rng.choice(["and_or", "or_and", "not_and", "xor"])
            if form == "and_or":
                expr = f"({a}&{b})|{c}"
                ans = int((a and b) or c)
            elif form == "or_and":
                expr = f"({a}|{b})&{c}"
                ans = int((a or b) and c)
            elif form == "not_and":
                expr = f"!({a}&{b})&{c}"
                ans = int((not (a and b)) and c)
            else:
                expr = f"({a}^{b})|{c}"
                ans = int((a ^ b) or c)
            logic.append((f"BOOL:{expr}=", str(ans)))

    # 6. Byte-LM held-out snippets (zero overlap with weight builder code)
    if split == "dev":
        byte_lm_texts = [
            (
                "en_dev",
                "The quick river winds around the silver hill. The quick river winds around the quiet town.",
            ),
            ("py_dev", "def add(x, y):\n    return x + y\ndef sub(x, y):\n    return x - y\n"),
        ]
    else:
        byte_lm_texts = [
            (
                "en_wiki_style",
                "Archipelago governance relies on maritime logistics, port taxation, and coastal treaties. "
                "Across the archipelago, maritime logistics and coastal treaties shape municipal budgets.",
            ),
            (
                "py_code",
                "def clamp(val, low, high):\n"
                "    if val < low:\n        return low\n"
                "    if val > high:\n        return high\n    return val\n"
                "def clamp_unit(val):\n    return clamp(val, 0, 1)\n",
            ),
            (
                "log_stream",
                "[INFO] worker=04 status=ok latency_ms=12\n[INFO] worker=04 status=ok latency_ms=11\n"
                "[INFO] worker=04 status=ok latency_ms=12\n[INFO] worker=04 status=ok latency_ms=10\n",
            ),
        ]

    return EvalSuites(vision, tools, arith, zorvantis, kv_mem, logic, byte_lm_texts)


# ---------------------------------------------------------------------------
# Evaluation runners (strictly through immutable `engine.py`!)
# ---------------------------------------------------------------------------
def _extract_between_ans(out_tokens: list[int]) -> str:
    if ANS_START in out_tokens:
        out_tokens = out_tokens[out_tokens.index(ANS_START) + 1 :]
    if ANS_END in out_tokens:
        out_tokens = out_tokens[: out_tokens.index(ANS_END)]
    return decode_tokens(out_tokens).strip()


def evaluate_vision(
    weights: OmniWeights, samples: list[tuple[np.ndarray, str]], *, max_trace: int = 12
) -> dict[str, Any]:
    correct = 0
    traces: list[dict[str, Any]] = []
    for img, label in samples:
        prompt = [BOS, IMG_START, *[int(v) for v in img.flatten()], IMG_END]
        out = generate(weights, prompt, max_new_tokens=16, stop_tokens=(EOS, ANS_END))
        pred = _extract_between_ans(out)
        ok = pred == label
        correct += int(ok)
        if len(traces) < max_trace:
            traces.append({"label": label, "pred": pred, "ok": ok, "pixels": img.flatten().tolist()})
    return {
        "n": len(samples),
        "correct": correct,
        "accuracy": round(correct / len(samples), 4) if samples else 0.0,
        "traces": traces,
    }


def evaluate_tool_calling(
    weights: OmniWeights, samples: list[dict[str, str]], *, max_trace: int = 10
) -> dict[str, Any]:
    import json

    turn1_ok = 0
    e2e_ok = 0
    traces: list[dict[str, Any]] = []
    for item in samples:
        prompt_ids = [BOS, *encode_bytes(item["prompt"])]
        out1 = generate(weights, prompt_ids, max_new_tokens=64, stop_tokens=(EOS, TOOL_CALL_END, ANS_END))
        if not item["expected_tool"]:
            pred_ans = _extract_between_ans(out1)
            t1_good = TOOL_CALL not in out1 and pred_ans == item["expected_ans"]
            turn1_ok += int(t1_good)
            e2e_ok += int(t1_good)
            if len(traces) < max_trace:
                traces.append(
                    {
                        "prompt": item["prompt"],
                        "turn1": pred_ans,
                        "tool_res": "",
                        "final": pred_ans,
                        "ok": t1_good,
                    }
                )
            continue
        raw_tc = decode_tokens([t for t in out1 if t < 256]).strip()
        try:
            tc_obj = json.loads(raw_tc)
            tname = str(tc_obj.get("tool", ""))
            targ = str(tc_obj.get("arg", ""))
        except Exception:  # noqa: BLE001
            tname, targ = "", ""
        t1_good = (TOOL_CALL in out1) and (tname == item["expected_tool"]) and (targ == item["expected_arg"])
        turn1_ok += int(t1_good)
        tool_res = execute_tool(tname, targ) if tname else "ERR"
        prompt2 = prompt_ids + out1 + [TOOL_RES, *encode_bytes(tool_res), TOOL_RES_END]
        out2 = generate(weights, prompt2, max_new_tokens=32, stop_tokens=(EOS, ANS_END))
        final_ans = _extract_between_ans(out2)
        full_good = t1_good and (final_ans == item["expected_ans"])
        e2e_ok += int(full_good)
        if len(traces) < max_trace:
            traces.append(
                {
                    "prompt": item["prompt"],
                    "turn1": raw_tc,
                    "tool_res": tool_res,
                    "final": final_ans,
                    "ok": full_good,
                }
            )
    return {
        "n": len(samples),
        "turn1_correct": turn1_ok,
        "turn1_accuracy": round(turn1_ok / len(samples), 4) if samples else 0.0,
        "e2e_correct": e2e_ok,
        "e2e_accuracy": round(e2e_ok / len(samples), 4) if samples else 0.0,
        "traces": traces,
    }


def evaluate_exact_arith(weights: OmniWeights, samples: list[tuple[str, str]]) -> dict[str, Any]:
    correct = 0
    for prompt, expected in samples:
        ids = [BOS, *encode_bytes(prompt)]
        out = generate(weights, ids, max_new_tokens=40, stop_tokens=(EOS, ANS_END))
        pred = _extract_between_ans(out)
        correct += int(pred == expected)
    return {
        "n": len(samples),
        "correct": correct,
        "accuracy": round(correct / len(samples), 4) if samples else 0.0,
    }


def evaluate_ic_memory(
    weights: OmniWeights, zorvantis: list[tuple[str, str]], kv_mem: list[tuple[str, str]]
) -> dict[str, Any]:
    first_bits: list[float] = []
    second_bits: list[float] = []
    for passage, word in zorvantis:
        ids = [BOS, *encode_bytes(passage)]
        logits = forward(weights, ids)[:, :256]
        wb = word.encode("utf-8")
        p1 = passage.find(word)
        p2 = passage.rfind(word)
        for occ_pos, bucket in ((p1, first_bits), (p2, second_bits)):
            tot = 0.0
            for j in range(1, len(wb)):
                pos = occ_pos + j + 1  # +1 for BOS
                target = wb[j]
                row = logits[pos - 1]
                m = float(np.max(row))
                lse = m + math.log(float(np.sum(np.exp(row - m))))
                tot += (lse - float(row[target])) / math.log(2.0)
            bucket.append(tot)

    kv_ok = 0
    for prompt, expected in kv_mem:
        ids = [BOS, *encode_bytes(prompt)]
        out = generate(weights, ids, max_new_tokens=16, stop_tokens=(EOS, ANS_END))
        kv_ok += int(_extract_between_ans(out) == expected)

    m1 = float(np.mean(first_bits)) if first_bits else 0.0
    m2 = float(np.mean(second_bits)) if second_bits else 0.0
    return {
        "zorvantis_n": len(zorvantis),
        "first_mention_bits": round(m1, 3),
        "second_mention_bits": round(m2, 3),
        "bits_drop": round(m1 - m2, 3),
        "kv_n": len(kv_mem),
        "kv_correct": kv_ok,
        "kv_accuracy": round(kv_ok / len(kv_mem), 4) if kv_mem else 0.0,
    }


def evaluate_logic(weights: OmniWeights, samples: list[tuple[str, str]]) -> dict[str, Any]:
    correct = 0
    for prompt, expected in samples:
        ids = [BOS, *encode_bytes(prompt)]
        out = generate(weights, ids, max_new_tokens=8, stop_tokens=(EOS, ANS_END))
        correct += int(_extract_between_ans(out) == expected)
    return {
        "n": len(samples),
        "correct": correct,
        "accuracy": round(correct / len(samples), 4) if samples else 0.0,
    }


def evaluate_byte_lm(weights: OmniWeights, texts: list[tuple[str, str]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, txt in texts:
        raw = txt.encode("utf-8")
        bpb = next_byte_bpb(weights, [BOS, *list(raw)], start_idx=1)
        zlib_bpb = 8.0 * len(zlib.compress(raw, level=9)) / len(raw)
        raw_deflate_bpb = 8.0 * len(zlib.compress(raw, level=9, wbits=-15)) / len(raw)
        bz2_bpb = 8.0 * len(bz2.compress(raw, compresslevel=9)) / len(raw)
        rows.append(
            {
                "name": name,
                "bytes": len(raw),
                "model_bpb": round(bpb, 3),
                "uniform_bpb": 8.0,
                "raw_deflate_bpb": round(raw_deflate_bpb, 3),
                "zlib_bpb": round(zlib_bpb, 3),
                "bz2_bpb": round(bz2_bpb, 3),
            }
        )
    mean_bpb = round(sum(r["model_bpb"] for r in rows) / len(rows), 3) if rows else 8.0
    return {"mean_bpb": mean_bpb, "streams": rows}


def evaluate_all(weights: OmniWeights, suites: EvalSuites) -> dict[str, Any]:
    return {
        "vision_native": evaluate_vision(weights, suites.vision),
        "tool_calling": evaluate_tool_calling(weights, suites.tools),
        "exact_arith": evaluate_exact_arith(weights, suites.arith),
        "ic_memory": evaluate_ic_memory(weights, suites.zorvantis, suites.kv_mem),
        "logic_dyck": evaluate_logic(weights, suites.logic),
        "byte_lm": evaluate_byte_lm(weights, suites.byte_lm_texts),
    }
