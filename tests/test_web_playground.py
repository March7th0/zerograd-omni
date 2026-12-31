"""Parity tests: the in-browser pure-JS engine must match the NumPy engine exactly.

Runs `docs/omni_engine.js` under Node.js against `docs/omni_weights_sparse.json` and compares
token-for-token with `zerograd_omni.engine.generate` on the real compiled 44,631-nonzero weights.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zerograd_omni.compiler import build_compiler_weights
from zerograd_omni.engine import (
    ANS_END,
    BOS,
    EOS,
    IMG_END,
    IMG_START,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RES,
    TOOL_RES_END,
    encode_bytes,
    forward,
    generate,
    next_byte_bpb,
)
from zerograd_omni.evals import canonical_glyph_matrix, execute_tool

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_JS = REPO_ROOT / "docs" / "omni_engine.js"
WEIGHTS_JSON = REPO_ROOT / "docs" / "omni_weights_sparse.json"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

NODE_DRIVER = r"""
const fs = require('fs');
const E = require(process.argv[1]);
const W = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let raw = '';
process.stdin.on('data', (d) => { raw += d; });
process.stdin.on('end', () => {
  const req = JSON.parse(raw);
  const out = { generate: {}, forward: {}, bpb: {}, tools: {} };
  for (const c of req.generate) {
    out.generate[c.name] = E.generate(W, c.prompt, c.max_new_tokens, c.stop_tokens);
  }
  for (const c of req.forward) out.forward[c.name] = E.forward(W, c.ids);
  for (const c of req.bpb) out.bpb[c.name] = E.nextByteBpb(W, c.ids, c.start_idx);
  for (const c of req.tools) out.tools[c.name] = E.executeTool(c.tool, c.arg);
  process.stdout.write(JSON.stringify(out));
});
"""

SHORT_STOPS = (EOS, ANS_END)
TOOL_STOPS = (EOS, TOOL_CALL_END, ANS_END)


def _vision_prompt(label: str, dr: int = 0, dc: int = 0) -> list[int]:
    base = canonical_glyph_matrix(label)
    out = np.zeros_like(base)
    for r in range(12):
        for c in range(12):
            sr, sc = r - dr, c - dc
            if 0 <= sr < 12 and 0 <= sc < 12:
                out[r, c] = base[sr, sc]
    px = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return [BOS, IMG_START, *[int(v) for v in px.flatten()], IMG_END]


def _text_prompt(text: str) -> list[int]:
    return [BOS, *encode_bytes(text)]


@pytest.fixture(scope="module")
def weights():
    return build_compiler_weights()[0]


def _run_node(payload: dict[str, Any]) -> dict[str, Any]:
    assert ENGINE_JS.is_file(), f"missing {ENGINE_JS}"
    assert WEIGHTS_JSON.is_file(), f"missing {WEIGHTS_JSON} (run benchmark/export_web_weights.py)"
    proc = subprocess.run(  # noqa: S603
        ["node", "-e", NODE_DRIVER, str(ENGINE_JS), str(WEIGHTS_JSON)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    return json.loads(proc.stdout)


def _generate_cases(weights) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        {
            "name": "vision_digit",
            "prompt": _vision_prompt("7"),
            "max_new_tokens": 16,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "vision_shape",
            "prompt": _vision_prompt("diamond"),
            "max_new_tokens": 16,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "vision_shifted",
            "prompt": _vision_prompt("3", dr=1, dc=-1),
            "max_new_tokens": 16,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "arith_add",
            "prompt": _text_prompt("ADD:9999999999999999+1234="),
            "max_new_tokens": 40,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "tool_turn1",
            "prompt": _text_prompt("REQ:compute 123*456"),
            "max_new_tokens": 64,
            "stop_tokens": list(TOOL_STOPS),
        },
        {
            "name": "mem_kv",
            "prompt": _text_prompt("MEM:foo=42;bar=99;Q:foo?"),
            "max_new_tokens": 16,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "dyck_valid",
            "prompt": _text_prompt("DYCK:([()])="),
            "max_new_tokens": 8,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "dyck_invalid",
            "prompt": _text_prompt("DYCK:([)]="),
            "max_new_tokens": 8,
            "stop_tokens": list(SHORT_STOPS),
        },
        {
            "name": "bool_expr",
            "prompt": _text_prompt("BOOL:(1&0)|1="),
            "max_new_tokens": 8,
            "stop_tokens": list(SHORT_STOPS),
        },
    ]

    # Tool calling Turn 2: <TOOL_CALL> ... <TOOL_RES>live result</TOOL_RES> -> <ANS>
    t1 = next(c for c in cases if c["name"] == "tool_turn1")
    out1 = generate(weights, t1["prompt"], max_new_tokens=64, stop_tokens=TOOL_STOPS)
    assert TOOL_CALL in out1
    raw_call = bytes(t for t in out1 if t < 256).decode("utf-8").strip()
    call = json.loads(raw_call)
    tool_res = execute_tool(str(call["tool"]), str(call["arg"]))
    prompt2 = t1["prompt"] + out1 + [TOOL_RES, *encode_bytes(tool_res), TOOL_RES_END]
    cases.append(
        {
            "name": "tool_turn2",
            "prompt": prompt2,
            "max_new_tokens": 32,
            "stop_tokens": list(SHORT_STOPS),
        }
    )
    return cases


def test_js_generate_matches_python_exactly(weights) -> None:
    cases = _generate_cases(weights)
    js = _run_node({"generate": cases, "forward": [], "bpb": [], "tools": []})
    for case in cases:
        expected = generate(
            weights,
            case["prompt"],
            max_new_tokens=case["max_new_tokens"],
            stop_tokens=tuple(case["stop_tokens"]),
        )
        assert js["generate"][case["name"]] == expected, f"token mismatch on {case['name']}"
        assert expected, f"empty generation on {case['name']}"


def test_js_forward_and_bpb_match_python(weights) -> None:
    text = "The quick brown fox"
    ids = [BOS, *encode_bytes(text)]
    js = _run_node(
        {
            "generate": [],
            "forward": [{"name": "bytes", "ids": ids}],
            "bpb": [{"name": "bytes", "ids": ids, "start_idx": 1}],
            "tools": [],
        }
    )
    py_logits = forward(weights, ids)
    js_logits = np.asarray(js["forward"]["bytes"], dtype=np.float64)
    assert js_logits.shape == py_logits.shape
    assert float(np.max(np.abs(js_logits - py_logits))) < 1e-9

    py_bpb = next_byte_bpb(weights, ids, start_idx=1)
    assert abs(float(js["bpb"]["bytes"]) - py_bpb) < 1e-9


def test_js_tools_match_python() -> None:
    tool_cases = [
        {"name": "calc1", "tool": "calc", "arg": "123*456"},
        {"name": "calc2", "tool": "calc", "arg": "12 + 30 - 5"},
        {"name": "calc3", "tool": "calc", "arg": "1/2"},
        {"name": "calc4", "tool": "calc", "arg": "-(7*8)"},
        {"name": "kv1", "tool": "kv_get", "arg": "alpha"},
        {"name": "kv2", "tool": "kv_get", "arg": "nope"},
        {"name": "unit1", "tool": "unit_conv", "arg": "5km->m"},
        {"name": "unit2", "tool": "unit_conv", "arg": "12m->cm"},
        {"name": "unit3", "tool": "unit_conv", "arg": "3kg->g"},
        {"name": "unit4", "tool": "unit_conv", "arg": "5mi->m"},
        {"name": "b64", "tool": "b64_enc", "arg": "hello"},
        {"name": "unknown", "tool": "nope", "arg": "x"},
    ]
    js = _run_node({"generate": [], "forward": [], "bpb": [], "tools": tool_cases})
    for case in tool_cases:
        assert js["tools"][case["name"]] == execute_tool(case["tool"], case["arg"]), case["name"]


def test_exported_weights_are_the_real_compiled_weights(weights) -> None:
    from zerograd_omni.engine import count_parameters

    payload = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    info = count_parameters(weights)
    assert payload["format"] == "zerograd-omni-sparse-v1"
    assert payload["nonzero_params"] == info["nonzero_params"] == 44631
    assert payload["within_budget"] is True
    assert payload["d_model"] == info["d_model"]
    assert payload["n_layers"] == info["n_layers"] == len(payload["layers"])
    assert WEIGHTS_JSON.stat().st_size < 2_500_000
