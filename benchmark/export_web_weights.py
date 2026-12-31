"""Export the compiled ZeroGrad-Omni weights as a compact sparse JSON for the browser playground.

Only the non-zero entries of the *compiled execution plan* are exported (exactly the same
sparse sub-blocks that `engine._compile_plan` uses), so `docs/omni_engine.js` reproduces
`engine.forward` / `engine.generate` bit-for-bit up to float64 summation order.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zerograd_omni.compiler import build_compiler_weights  # noqa: E402
from zerograd_omni.engine import _compile_plan, count_parameters  # noqa: E402

TARGET_MAX_BYTES = 2_500_000


def _num(x: float) -> str:
    """Shortest decimal literal that round-trips to the exact same IEEE-754 float64."""
    v = float(x)
    if math.isnan(v) or math.isinf(v):
        raise ValueError(f"non-finite weight: {v!r}")
    if v == 0.0:
        return "0"
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    for p in range(1, 18):
        s = f"{v:.{p}g}"
        if float(s) == v:
            return s
    return repr(v)


def _dump(obj: Any) -> str:
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, np.integer)):
        return str(int(obj))
    if isinstance(obj, (float, np.floating)):
        return _num(float(obj))
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, dict):
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{_dump(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_dump(v) for v in obj) + "]"
    raise TypeError(f"unsupported type: {type(obj)!r}")


def _blk(sub: np.ndarray, rows: np.ndarray | None = None, cols: np.ndarray | None = None) -> dict[str, Any]:
    """Sparse block: shape + flat row-major positions of non-zeros + values (+ index maps)."""
    arr = np.ascontiguousarray(sub, dtype=np.float64)
    flat = arr.reshape(-1)
    pos = np.flatnonzero(flat)
    out: dict[str, Any] = {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "n": [int(p) for p in pos],
        "v": [float(flat[p]) for p in pos],
    }
    if rows is not None:
        out["r"] = [int(i) for i in rows]
    if cols is not None:
        out["c"] = [int(i) for i in cols]
    return out


def _vec(vec: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(vec, dtype=np.float64)
    pos = np.flatnonzero(arr)
    return {"shape": [int(arr.size)], "n": [int(p) for p in pos], "v": [float(arr[p]) for p in pos]}


def build_payload() -> dict[str, Any]:
    weights, _manifest = build_compiler_weights()
    info = count_parameters(weights)
    if not info["within_budget"]:
        raise RuntimeError("compiled weights exceed the parameter budget")
    plan = _compile_plan(weights)

    layers: list[dict[str, Any]] = []
    for lp in plan.layers:
        heads: list[dict[str, Any]] = []
        for hp in lp.heads:
            d_head = int(round(1.0 / (hp.scale * hp.scale)))
            if abs(hp.scale - 1.0 / math.sqrt(float(d_head))) > 1e-15:
                raise RuntimeError("scale is not 1/sqrt(d_head)")
            head: dict[str, Any] = {
                "u": 1 if hp.uniform_attn else 0,
                "s": hp.scale,
                "dh": d_head,
                "vo": int(hp.vo_dim),
                "qk": int(hp.qk_dim),
                "v": _blk(hp.v_sub, rows=hp.v_rows),
                "o": _blk(hp.o_sub, cols=hp.o_cols),
            }
            if not hp.uniform_attn:
                head["q"] = _blk(hp.q_sub, rows=hp.q_rows)
                head["k"] = _blk(hp.k_sub, rows=hp.k_rows)
            heads.append(head)
        layer: dict[str, Any] = {"h": heads, "m": 1 if lp.has_mlp else 0}
        if lp.has_mlp:
            layer["w1"] = _blk(lp.w1_sub, rows=lp.w1_rows)
            layer["b1"] = [float(b) for b in lp.b1_sub]
            layer["w2"] = _blk(lp.w2_sub, cols=lp.w2_cols)
        if lp.has_b2:
            layer["b2"] = _vec(lp.b2_eff)
        layers.append(layer)

    payload: dict[str, Any] = {
        "format": "zerograd-omni-sparse-v1",
        "vocab_size": int(plan.vocab_size),
        "d_model": int(plan.d_model),
        "n_layers": len(plan.layers),
        "nonzero_params": int(info["nonzero_params"]),
        "total_params": int(info["total_params"]),
        "sparsity_pct": float(info["sparsity_pct"]),
        "within_budget": bool(info["within_budget"]),
        "W_E": _blk(weights.W_E),
        "layers": layers,
        "W_U": _blk(plan.wu_sub, rows=plan.wu_rows, cols=plan.wu_cols),
        "b_U": _vec(plan.b_U),
    }
    return payload


def main() -> int:
    docs = REPO_ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    text = _dump(payload)
    json_path = docs / "omni_weights_sparse.json"
    js_path = docs / "omni_weights_sparse.js"
    json_path.write_text(text, encoding="utf-8")
    js_path.write_text("window.__OMNI_WEIGHTS__=" + text + ";\n", encoding="utf-8")

    # Round-trip check: the emitted literals must parse back to the exact same floats.
    parsed = json.loads(text)
    re_dumped = _dump(parsed)
    if re_dumped != text:
        raise RuntimeError("sparse JSON is not a lossless round-trip")

    size = json_path.stat().st_size
    print(f"[export] nonzero={payload['nonzero_params']} total={payload['total_params']}")
    print(f"[export] {json_path.relative_to(REPO_ROOT)} = {size} bytes")
    print(f"[export] {js_path.relative_to(REPO_ROOT)} = {js_path.stat().st_size} bytes")
    if size >= TARGET_MAX_BYTES:
        raise RuntimeError(f"sparse JSON too large: {size} >= {TARGET_MAX_BYTES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
