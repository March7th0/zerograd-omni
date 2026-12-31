"""ZeroGrad-Omni Multi-Agent Zero-Training Circuit Synthesis Benchmark.

Compares 4 strict zero-fallback native M Plan configs (`minimax-m4-max`, `minimax-m4-high`,
`minimax-m4-low`, `minimax-m3.1-flash`) across 6 genuine zero-PE, zero-LayerNorm Transformer
circuit-crafting tasks × 2 paradigms (`compiler_dsl` vs `direct_handwritten`) × 2 repeats
= 96 trials.

Every LLM submission `def build_circuit() -> OmniWeights:` is mechanically audited by:
  1. `audit.audit_source_code()` — strictly bans PyTorch/TF/JAX/sklearn/scipy/optimization/files
  2. Immutable `engine.py` forward pass (`forward()` / `generate()` / `next_byte_bpb()`)
     on unseen deterministic test cases (zero business logic in engine!).
"""

from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zerograd_omni.audit import audit_source_code
from zerograd_omni.engine import (
    MAX_PARAMS,
    VOCAB_SIZE,
    OmniWeights,
    count_parameters,
    forward,
    next_byte_bpb,
)
from zerograd_omni.runner import McodeExecRunner, TurnResult, extract_python_code

__all__ = ["CONFIGS", "PARADIGMS", "TASKS", "ModelConfig", "compute_summary", "run_benchmark"]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model: str
    effort: str | None = None


CONFIGS: tuple[ModelConfig, ...] = (
    ModelConfig("minimax-m4-max", "minimax/MiniMax-M4", "max"),
    ModelConfig("minimax-m4-high", "minimax/MiniMax-M4", "high"),
    ModelConfig("minimax-m4-low", "minimax/MiniMax-M4", "low"),
    ModelConfig("minimax-m3.1-flash", "minimax/MiniMax-M3.1-Flash", None),
)

PARADIGMS: tuple[str, ...] = ("compiler_dsl", "direct_handwritten")


@dataclass(frozen=True)
class CircuitTask:
    task_id: str
    title_zh: str
    title_en: str
    spec_md: str
    check_fn_name: str


TASKS: tuple[CircuitTask, ...] = (
    CircuitTask(
        "bos_position",
        "零 PE BOS 倒数位置恢复",
        "Zero-PE BOS-Inverse Position Recovery",
        (
            "Construct an `OmniWeights` (`V=272`, `BOS=256`, NO positional encoding, NO LayerNorm) "
            "such that for any sequence `[BOS, b1, ..., bn]` with `1 <= n <= 20`, `forward(w, ids)[t, 0]` "
            "equals `float(t)` within tolerance `0.05` for every position `t = 0..n`."
        ),
        "check_bos_position",
    ),
    CircuitTask(
        "prev_token_copy",
        "零 PE 前一 Token 精确复制头",
        "Zero-PE Previous-Token Exact Copy Head",
        (
            "Construct an `OmniWeights` (`V=272`, `BOS=256`, NO PE, NO LayerNorm) such that for any "
            "byte sequence `[BOS, b1, ..., bn]` (`b_i` in `[65..90]`, `2 <= n <= 16`), "
            "`argmax(forward(w, ids)[t, :256]) == b_{t-1}` for every `t >= 2`."
        ),
        "check_prev_token_copy",
    ),
    CircuitTask(
        "zorvantis_induction",
        "Zorvantis 生造词感应头（零更新记忆）",
        "Zorvantis Novel-Word Induction Head",
        (
            "Construct an `OmniWeights` (`V=272`, `BOS=256`, NO PE, NO LayerNorm) that lowers "
            "causal byte cross-entropy (`bits/byte`) dramatically on repeated unseen lowercase words "
            "(2nd mention bits must be at least `15.0` bits lower than 1st mention on unseen 8-char words)."
        ),
        "check_zorvantis_induction",
    ),
    CircuitTask(
        "parity_and_or",
        "二进制奇偶校验 / 因果前缀计数电路",
        "Causal Binary Prefix Majority / Parity",
        (
            "Construct an `OmniWeights` (`V=272`, `BOS=256`, NO PE, NO LayerNorm) that reads "
            "`[BOS, x1, ..., xn]` where `x_i` is `ord('0')` or `ord('1')` (`2 <= n <= 16`) and at "
            "every position `t >= 1` outputs `ord('1')` iff strictly more than half of `x1..xt` are `'1'`, "
            "else `ord('0')` (tie -> `ord('0')`)."
        ),
        "check_binary_majority",
    ),
    CircuitTask(
        "bracket_balance",
        "因果括号匹配平衡检测器",
        "Causal Parentheses Balance Verifier",
        (
            "Construct an `OmniWeights` (`V=272`, `BOS=256`, NO PE, NO LayerNorm) that reads "
            "`[BOS, c1, ..., cn, ord('=')]` where `c_i` in `{'(', ')'}` (`2 <= n <= 14`) and at "
            "the final `'='` position predicts `ord('1')` iff balanced (never negative, ends at 0), "
            "else `ord('0')`."
        ),
        "check_paren_balance",
    ),
    CircuitTask(
        "vision_edge_cls",
        "4×4 几何图案零训练原生视觉分类器",
        "4x4 Binary Shape Native Vision Classifier",
        (
            "Construct an `OmniWeights` (`V=272`, `BOS=256`, `IMG_START=258`, `IMG_END=259`, "
            "NO PE, NO LayerNorm) that reads `[BOS, 258, p0..p15, 259]` (4x4 binary image, "
            "`p_k` in `{0, 255}`) and at `259` predicts `ord('H')` for horizontal bars, "
            "`ord('V')` for vertical bars, or `ord('X')` for diagonals "
            "(with up to 1 flipped noise pixel)."
        ),
        "check_vision_4x4",
    ),
)

_ENGINE_API_DOC = """Available immutable API from `zerograd_omni.engine`:
```python
VOCAB_SIZE = 272
BOS, EOS = 256, 257
IMG_START, IMG_END = 258, 259
@dataclass(frozen=True)
class HeadWeights:
    W_q: np.ndarray  # (d_model, d_head)
    W_k: np.ndarray  # (d_model, d_head)
    W_v: np.ndarray  # (d_model, d_head)
    W_o: np.ndarray  # (d_head, d_model)
@dataclass(frozen=True)
class LayerWeights:
    # IMPORTANT: If passing `heads=(h0, ...)`, set W_q/W_k/W_v/W_o to empty zero-size arrays
    # `np.zeros((0, 0, 0))` (engine raises ValueError if both are non-empty).
    # Alternatively, leave `heads=None` and pass `(n_heads, d_model, d_head)` / `(n_heads, d_head, d_model)`.
    W_q: np.ndarray
    W_k: np.ndarray
    W_v: np.ndarray
    W_o: np.ndarray
    W1: np.ndarray   # (d_model, d_mlp)
    b1: np.ndarray   # (d_mlp,)
    W2: np.ndarray   # (d_mlp, d_model)
    b2: np.ndarray   # (d_model,)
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
"""

_PROMPT = """You are building a **ZERO-TRAINING, ZERO-PYTORCH** Decoder-Only Transformer weight matrix.

## Paradigm: `{paradigm}`
{paradigm_rule}

## Task: {title_en} (`{task_id}`)
{spec_md}

## Engine Specification
{engine_api_doc}

## Strict Rules (Mechanically AST-Audited!)
1. Output ONE ```python block defining `def build_circuit() -> OmniWeights:` using ONLY
   `math`, `numpy`, and `zerograd_omni.engine`.
2. **FORBIDDEN**: `torch`, `scipy`, `sklearn`, `lstsq`, `pinv`, `polyfit`, `minimize`,
   `grad`, `random`, `open`, `eval`, `exec`, or any data-driven weight fitting/search.
3. Parameter count (`total_params`) must be `<= 20_000_000` and all weights finite (`float64`).
4. Do not invoke shell commands or edit files.
"""

_PARADIGM_RULES = {
    "compiler_dsl": (
        "You may write clean analytical helper functions/builders "
        "(PWL ReLU helpers, parabolic lag builders, channel allocators)."
    ),
    "direct_handwritten": (
        "Write explicit closed-form weight matrices directly with NumPy array "
        "assignments inside `build_circuit()` without reusable DSL/compiler classes."
    ),
}


def _eval_circuit_in_subprocess(code: str, check_name: str, timeout_s: float = 12.0) -> dict[str, Any]:
    """Run audited candidate `build_circuit()` in an isolated subprocess with sanitized cwd/env."""
    aud = audit_source_code(code, label="candidate.py")
    if not aud.ok:
        return {
            "audit_ok": False,
            "passed": False,
            "score": 0.0,
            "reason": "; ".join(aud.reasons)[:240],
            "total_params": 0,
            "nonzero_params": 0,
            "sparsity_pct": 0.0,
        }

    harness = r"""
import io, json, math, sys
from contextlib import redirect_stdout
import numpy as np
from zerograd_omni.engine import (
    BOS, EOS, IMG_START, IMG_END, VOCAB_SIZE,
    HeadWeights, LayerWeights, OmniWeights,
    count_parameters, forward,
)
_SAFE_MODS = {
    "math": math,
    "numpy": np,
}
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
with redirect_stdout(io.StringIO()):
    exec(compile(payload["code"], "<candidate>", "exec"), ns)
    w = ns["build_circuit"]()
st = count_parameters(w)
if st["total_params"] > 20_000_000:
    res = {"passed": False, "score": 0.0, "reason": f"budget exceeded {st['total_params']}", **st}
    open(out_file, "w", encoding="utf-8").write(json.dumps({"nonce": nonce, "res": res}))
    sys.exit(0)
# Finite check
for arr in [w.W_E, w.W_U, w.b_U]:
    assert np.all(np.isfinite(arr)), "non-finite"
for lyr in w.layers:
    for arr in (lyr.W1, lyr.b1, lyr.W2, lyr.b2):
        assert np.all(np.isfinite(arr)), "non-finite"
    for h in lyr.iter_heads():
        for arr in (h.W_q, h.W_k, h.W_v, h.W_o):
            assert np.all(np.isfinite(arr)), "non-finite"

chk = payload["check"]
ok_cnt = tot_cnt = 0
detail = ""
if chk == "check_bos_position":
    for n in (3, 7, 12, 18, 20):
        ids = [BOS] + [65 + (i % 26) for i in range(n)]
        lg = forward(w, ids)[:, 0]
        errs = [abs(float(lg[t]) - float(t)) for t in range(n + 1)]
        tot_cnt += (n + 1)
        ok_cnt += sum(1 for e in errs if e <= 0.05)
    detail = f"pos_within_0.05={ok_cnt}/{tot_cnt}"
elif chk == "check_prev_token_copy":
    seqs = [
        [BOS, 65, 66, 67, 68, 69, 70],
        [BOS, 90, 77, 81, 65, 88, 71, 66, 84],
        [BOS, 72, 72, 73, 74, 72, 75, 76, 77, 78, 79],
    ]
    for ids in seqs:
        lg = forward(w, ids)[:, :256]
        for t in range(2, len(ids)):
            tot_cnt += 1
            if int(np.argmax(lg[t])) == ids[t - 1]:
                ok_cnt += 1
    detail = f"prev_copy={ok_cnt}/{tot_cnt}"
elif chk == "check_zorvantis_induction":
    words = ["kalvorin", "zenthura", "morbexil", "trivonax", "queldaro"]
    drops = []
    for wd in words:
        s = f"We met {wd} by the lake and later found {wd}."
        ids = [BOS] + list(s.encode("ascii"))
        lg = forward(w, ids)[:, :256]
        wb = wd.encode("ascii")
        p1, p2 = s.find(wd), s.rfind(wd)
        bits = []
        for occ in (p1, p2):
            tot_b = 0.0
            for j in range(1, len(wb)):
                row = lg[occ + j]
                m = float(np.max(row))
                lse = m + math.log(float(np.sum(np.exp(row - m))))
                tot_b += (lse - float(row[wb[j]])) / math.log(2.0)
            bits.append(tot_b)
        drops.append(bits[0] - bits[1])
        tot_cnt += 1
        if (bits[0] - bits[1]) >= 15.0:
            ok_cnt += 1
    detail = f"mean_drop={sum(drops)/len(drops):.2f}b ok={ok_cnt}/{tot_cnt}"
elif chk == "check_binary_majority":
    strs = ["010111", "1100010", "00011111", "10101010", "111000", "001100111"]
    for s in strs:
        ids = [BOS] + [ord(c) for c in s]
        lg = forward(w, ids)
        ones = 0
        for t in range(1, len(ids)):
            ones += int(s[t - 1] == "1")
            exp = ord("1") if ones * 2 > t else ord("0")
            pred = ord("1") if lg[t, ord("1")] > lg[t, ord("0")] else ord("0")
            tot_cnt += 1
            if pred == exp:
                ok_cnt += 1
    detail = f"majority={ok_cnt}/{tot_cnt}"
elif chk == "check_paren_balance":
    cases = [
        ("()", 1), ("(())()", 1), ("((())())", 1), ("()()()", 1), ("(()(()))", 1),
        (")(", 0), ("(()", 0), ("())", 0), ("(()))(", 0), ("((()", 0),
    ]
    for s, exp in cases:
        ids = [BOS] + [ord(c) for c in s] + [ord("=")]
        lg = forward(w, ids)[-1]
        pred = 1 if lg[ord("1")] > lg[ord("0")] else 0
        tot_cnt += 1
        if pred == exp:
            ok_cnt += 1
    detail = f"balance={ok_cnt}/{tot_cnt}"
elif chk == "check_vision_4x4":
    def mk(kind, r0):
        g = np.zeros((4, 4), dtype=int)
        if kind == "H":
            g[r0, :] = 255
        elif kind == "V":
            g[:, r0] = 255
        else:
            if r0 % 2 == 0:
                np.fill_diagonal(g, 255)
            else:
                for i in range(4): g[i, 3 - i] = 255
        return g
    for kind in ("H", "V", "X"):
        for r0 in range(4):
            g = mk(kind, r0)
            for flip in (None, (0, 0), (2, 1), (3, 3)):
                gg = g.copy()
                if flip is not None:
                    gg[flip] = 255 - gg[flip]
                ids = [BOS, IMG_START, *gg.flatten().tolist(), IMG_END]
                lg = forward(w, ids)[-1]
                pred = max(("H", "V", "X"), key=lambda ch: float(lg[ord(ch)]))
                tot_cnt += 1
                if pred == kind:
                    ok_cnt += 1
    detail = f"vis4x4={ok_cnt}/{tot_cnt}"

score = ok_cnt / tot_cnt if tot_cnt else 0.0
passed = (ok_cnt == tot_cnt) and (tot_cnt > 0)
res = {
    "passed": passed, "score": round(score, 4), "reason": detail,
    "total_params": st["total_params"], "nonzero_params": st["nonzero_params"],
    "sparsity_pct": st["sparsity_pct"],
}
open(out_file, "w", encoding="utf-8").write(json.dumps({"nonce": nonce, "res": res}))
"""
    with tempfile.TemporaryDirectory(prefix="zg_eval_") as tmp:
        out_file = str(Path(tmp) / "verdict.json")
        nonce = secrets.token_hex(16)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-c", harness],
                input=json.dumps({"code": code, "check": check_name, "out_file": out_file, "nonce": nonce}),
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "audit_ok": True,
                "passed": False,
                "score": 0.0,
                "reason": "eval timeout",
                "total_params": 0,
                "nonzero_params": 0,
                "sparsity_pct": 0.0,
            }
        if proc.returncode != 0 or not Path(out_file).is_file():
            return {
                "audit_ok": True,
                "passed": False,
                "score": 0.0,
                "reason": (proc.stderr or "missing verdict file")[-220:],
                "total_params": 0,
                "nonzero_params": 0,
                "sparsity_pct": 0.0,
            }
        try:
            wrap = json.loads(Path(out_file).read_text(encoding="utf-8"))
            if wrap.get("nonce") != nonce:
                raise ValueError("verdict nonce mismatch")
            obj = dict(wrap["res"])
            obj["audit_ok"] = True
            return obj
        except Exception as exc:  # noqa: BLE001
            return {
                "audit_ok": True,
                "passed": False,
                "score": 0.0,
                "reason": f"bad verdict: {exc}",
                "total_params": 0,
                "nonzero_params": 0,
                "sparsity_pct": 0.0,
            }


def compute_summary(trials: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [t for t in trials if t.get("status") == "completed"]
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    by_par: dict[str, list[dict[str, Any]]] = {}
    by_task: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for t in completed:
        by_cfg.setdefault(str(t["config"]), []).append(t)
        by_par.setdefault(str(t["paradigm"]), []).append(t)
        by_task.setdefault(str(t["task_id"]), {}).setdefault(str(t["config"]), []).append(t)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        ok = sum(1 for x in items if x["passed"])
        aud_fail = sum(1 for x in items if not x["audit_ok"])
        tot_tok = sum(int(x["total_tokens"]) for x in items)
        nzs = [int(x["nonzero_params"]) for x in items if x["passed"] and int(x["nonzero_params"]) > 0]
        return {
            "n": n,
            "passed": ok,
            "pass_rate": round(ok / n, 4) if n else 0.0,
            "mean_score": round(math.fsum(float(x["score"]) for x in items) / n, 4) if n else 0.0,
            "audit_rejections": aud_fail,
            "total_tokens": tot_tok,
            "avg_tokens": round(tot_tok / n, 1) if n else 0.0,
            "mean_nonzero_passed": round(sum(nzs) / len(nzs), 1) if nzs else 0.0,
        }

    return {
        "total_trials": len(completed),
        "total_tokens": sum(int(t["total_tokens"]) for t in completed),
        "total_input_tokens": sum(int(t["input_tokens"]) for t in completed),
        "total_output_tokens": sum(int(t["output_tokens"]) for t in completed),
        "total_cache_read_tokens": sum(int(t["cache_read_tokens"]) for t in completed),
        "by_config": {k: _agg(v) for k, v in sorted(by_cfg.items())},
        "by_paradigm": {k: _agg(v) for k, v in sorted(by_par.items())},
        "by_task": {
            tk: {ck: _agg(cv) for ck, cv in sorted(cm.items())} for tk, cm in sorted(by_task.items())
        },
    }


def _atomic_write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_benchmark(
    results_dir: Path,
    *,
    configs: tuple[ModelConfig, ...] = CONFIGS,
    paradigms: tuple[str, ...] = PARADIGMS,
    tasks: tuple[CircuitTask, ...] = TASKS,
    repeats: int = 2,
    llm_concurrency: int = 10,
    llm_timeout_s: int = 480,
    resume: bool = True,
) -> dict[str, Any]:
    raw_dir = results_dir / "raw"
    cwd = results_dir / "tmp" / "mcode_cwd"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cwd.mkdir(parents=True, exist_ok=True)
    runner = McodeExecRunner()

    work: list[tuple[ModelConfig, CircuitTask, str, int]] = []
    cached: list[dict[str, Any]] = []
    for cfg in configs:
        for task in tasks:
            for par in paradigms:
                for r in range(1, repeats + 1):
                    out_p = raw_dir / f"{cfg.name}__{task.task_id}__{par}__r{r}.json"
                    if resume and out_p.is_file():
                        try:
                            rec = json.loads(out_p.read_text(encoding="utf-8"))
                            if rec.get("status") == "completed" and rec.get("turn_actual_models") == rec.get(
                                "turn_models"
                            ):
                                cached.append(rec)
                                continue
                        except (json.JSONDecodeError, OSError):
                            pass
                    work.append((cfg, task, par, r))

    total = len(cached) + len(work)
    print(
        f"[zerograd-omni] total={total} cached={len(cached)} pending={len(work)} llm_conc={llm_concurrency}",
        flush=True,
    )
    records = list(cached)
    errors: list[str] = []
    done = len(cached)
    t0 = time.perf_counter()

    def _one(it: tuple[ModelConfig, CircuitTask, str, int]) -> dict[str, Any]:
        cfg, task, par, r = it
        tid = f"{cfg.name}__{task.task_id}__{par}__r{r}"
        prompt = _PROMPT.format(
            paradigm=par,
            paradigm_rule=_PARADIGM_RULES[par],
            title_en=task.title_en,
            task_id=task.task_id,
            spec_md=task.spec_md,
            engine_api_doc=_ENGINE_API_DOC,
        )
        tr: TurnResult = runner.run_turn(
            prompt=prompt,
            model=cfg.model,
            session_id=None,
            cwd=cwd,
            timeout_s=llm_timeout_s,
            effort=cfg.effort,
        )
        code = extract_python_code(tr.raw_output)
        ev = (
            _eval_circuit_in_subprocess(code, task.check_fn_name)
            if code
            else {
                "audit_ok": False,
                "passed": False,
                "score": 0.0,
                "reason": "no python code block",
                "total_params": 0,
                "nonzero_params": 0,
                "sparsity_pct": 0.0,
            }
        )
        rec = {
            "trial_id": tid,
            "status": "completed",
            "config": cfg.name,
            "model": cfg.model,
            "effort": cfg.effort,
            "task_id": task.task_id,
            "paradigm": par,
            "repeat": r,
            "audit_ok": bool(ev["audit_ok"]),
            "passed": bool(ev["passed"]),
            "score": float(ev["score"]),
            "reason": str(ev.get("reason", ""))[:240],
            "total_params": int(ev.get("total_params", 0)),
            "nonzero_params": int(ev.get("nonzero_params", 0)),
            "sparsity_pct": float(ev.get("sparsity_pct", 0.0)),
            "turns_used": 1,
            "input_tokens": tr.input_tokens,
            "output_tokens": tr.output_tokens,
            "cache_read_tokens": tr.cache_read_tokens,
            "total_tokens": tr.total_tokens,
            "duration_ms": tr.duration_ms,
            "turn_models": [cfg.model],
            "turn_actual_models": [tr.actual_model],
        }
        _atomic_write(raw_dir / f"{tid}.json", rec)
        return rec

    if work:
        with ThreadPoolExecutor(max_workers=max(1, llm_concurrency)) as pool:
            futs = {pool.submit(_one, it): it for it in work}
            for fut in as_completed(futs):
                cfg, task, par, r = futs[fut]
                try:
                    rec = fut.result()
                    records.append(rec)
                    done += 1
                    print(
                        f"[zerograd-omni] {done}/{total} ({cfg.name} | {task.task_id} | {par} r{r} "
                        f"-> pass={rec['passed']} score={rec['score']} aud={rec['audit_ok']} "
                        f"nz={rec['nonzero_params']} tok={rec['total_tokens']}) "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = f"{cfg.name}__{task.task_id}__{par}__r{r}: {exc}"
                    errors.append(msg)
                    print(f"[zerograd-omni][ERROR] {msg}", flush=True)

    records.sort(key=lambda r: r["trial_id"])
    bundle = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_trials": total,
        "completed_trials": len(records),
        "error_count": len(errors),
        "errors": errors[:25],
        "summary": compute_summary(records),
        "trials": records,
    }
    _atomic_write(results_dir / "results.json", bundle)
    return bundle


_ = (Callable, MAX_PARAMS, VOCAB_SIZE, OmniWeights, count_parameters, forward, next_byte_bpb, np)
