"""End-to-end verification tests for ZeroGrad-Omni unified Team A & Team B models."""

from __future__ import annotations

from pathlib import Path

from zerograd_omni.audit import audit_weight_builder_files, verify_weight_bundle, weights_digest
from zerograd_omni.compiler import build_compiler_weights
from zerograd_omni.evals import (
    build_cross_style_vision,
    build_eval_suites,
    evaluate_byte_lm,
    evaluate_exact_arith,
    evaluate_ic_memory,
    evaluate_logic,
    evaluate_tool_calling,
    evaluate_vision,
)
from zerograd_omni.handwritten import build_handwritten_byte_lm, build_handwritten_vision


def test_all_weight_builders_pass_zero_training_audit() -> None:
    pkg = Path(__file__).resolve().parents[1] / "src" / "zerograd_omni"
    files = [pkg / "compiler.py", pkg / "handwritten.py", *sorted((pkg / "circuits").glob("*.py"))]
    res = audit_weight_builder_files(files)
    assert res.ok, f"zero-training audit failed: {res.reasons}"


def test_unified_team_a_deterministic_and_under_budget() -> None:
    w1, manifest = build_compiler_weights()
    w2, _ = build_compiler_weights()
    info = verify_weight_bundle(w1)
    assert info["within_budget"] is True
    assert info["nonzero_params"] > 10_000
    assert info["sparsity_pct"] > 99.0
    assert weights_digest(w1) == weights_digest(w2)
    assert set(manifest.keys()) == {"vision", "tool_calling", "arith", "ic_memory", "logic", "byte_lm"}


def test_unified_team_a_all_six_capabilities_on_dev_subset() -> None:
    w, _ = build_compiler_weights()
    dev = build_eval_suites("dev")
    assert evaluate_vision(w, dev.vision[:15], max_trace=0)["accuracy"] == 1.0
    assert evaluate_vision(w, build_cross_style_vision(), max_trace=0)["accuracy"] >= 0.75
    tr = evaluate_tool_calling(w, dev.tools[:10], max_trace=0)
    assert tr["turn1_accuracy"] == 1.0 and tr["e2e_accuracy"] == 1.0
    assert evaluate_exact_arith(w, dev.arith[:6])["accuracy"] == 1.0
    im = evaluate_ic_memory(w, dev.zorvantis[:6], dev.kv_mem[:6])
    assert im["kv_accuracy"] == 1.0 and im["bits_drop"] > 30.0
    assert evaluate_logic(w, dev.logic[:12])["accuracy"] == 1.0
    assert evaluate_byte_lm(w, dev.byte_lm_texts)["mean_bpb"] < 5.0


def test_team_b_handwritten_baseline() -> None:
    wb_v = build_handwritten_vision()
    wb_lm = build_handwritten_byte_lm()
    assert verify_weight_bundle(wb_v)["within_budget"] is True
    assert verify_weight_bundle(wb_lm)["within_budget"] is True
    dev = build_eval_suites("dev")
    assert evaluate_vision(wb_v, build_cross_style_vision(), max_trace=0)["accuracy"] >= 0.75
    assert evaluate_byte_lm(wb_lm, dev.byte_lm_texts)["mean_bpb"] < 6.5
