"""Tests for the multi-generation evolutionary swarm module."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from zerograd_omni.audit import audit_source_code
from zerograd_omni.evals import VISION_CLASSES, canonical_glyph_matrix
from zerograd_omni.evolution import (
    MAX_EVO_PARAMS,
    TRACKS,
    build_prompt,
    build_vision_sets,
    default_workers,
    evaluate_candidate,
    heldout_byte_streams,
    run_evolution,
    seed_source,
)


@pytest.mark.parametrize("track", TRACKS)
def test_seed_circuits_pass_strict_audit(track: str) -> None:
    code = seed_source(track)
    result = audit_source_code(code, label=f"seed_{track}.py")
    assert result.ok, result.reasons
    assert "def build_circuit" in code


def test_vision_sets_are_disjoint_and_not_sdf() -> None:
    dev, test = build_vision_sets()
    assert len(dev) == 45
    assert len(test) == 45
    assert {label for label, _ in dev} == set(VISION_CLASSES)
    assert {label for label, _ in test} == set(VISION_CLASSES)
    dev_keys = {"|".join(rows) for _, rows in dev}
    test_keys = {"|".join(rows) for _, rows in test}
    assert dev_keys.isdisjoint(test_keys)
    assert len(dev_keys) == 45
    assert len(test_keys) == 45
    for _, rows in dev + test:
        assert len(rows) == 12
        assert all(len(row) == 12 for row in rows)
    sdf = {
        "".join(
            "".join("#" if v > 0.5 else "." for v in row) for row in canonical_glyph_matrix(lbl)
        )
        for lbl in VISION_CLASSES
    }
    assert dev_keys.isdisjoint(sdf)


def test_dev_and_heldout_byte_streams_do_not_overlap() -> None:
    from zerograd_omni.evolution import DEV_BYTE_STREAMS

    held = heldout_byte_streams()
    assert len(held) == 3
    dev_text = {text for _, text in DEV_BYTE_STREAMS}
    assert dev_text.isdisjoint({text for _, text in held})
    assert {name for name, _ in DEV_BYTE_STREAMS} == {"en_dev", "py_dev", "log_dev"}


@pytest.mark.parametrize("track", TRACKS)
def test_dry_run_produces_valid_metrics(tmp_path: Path, track: str) -> None:
    bundle = run_evolution(track, tmp_path, dry_run=True)
    assert bundle["dry_run"] is True
    assert len(bundle["curve"]) == 1
    entry = bundle["curve"][0]
    assert entry["n_valid"] == 1
    best = bundle["best"]
    assert best["total_params"] <= MAX_EVO_PARAMS
    assert math.isfinite(best["dev_metric"])
    assert best["test_metric"] is not None and math.isfinite(best["test_metric"])
    if track == "byte_lm_evo":
        assert 0.0 < best["dev_metric"] < 8.0
    else:
        assert 0.0 <= best["dev_metric"] <= 1.0
    data = json.loads((tmp_path / "evolution_results.json").read_text(encoding="utf-8"))
    assert track in data["tracks"]
    assert (tmp_path / "evolution" / f"best_{track}.py").is_file()


def test_evaluate_candidate_rejects_audit_failures() -> None:
    res = evaluate_candidate("byte_lm_evo", "import torch\n\n\ndef build_circuit():\n    return None\n")
    assert res["audit_ok"] is False
    assert res["ok"] is False
    assert res["test_metric"] is None


def test_prompt_has_zero_test_leakage() -> None:
    dev, _ = build_vision_sets()
    assert dev
    for track in TRACKS:
        workers = default_workers(track, 8)
        assert len(workers) == 8
        assert sum(1 for w in workers if w.config_name == "minimax-m4-max") == 4
        assert sum(1 for w in workers if w.config_name == "minimax-m4-high") == 4
        ancestors = [
            {
                "worker_id": 0,
                "dev_metric": 4.9,
                "dev_breakdown": [{"name": "en_dev", "bpb": 4.9}],
                "code": seed_source(track),
            }
        ]
        for worker in workers:
            prompt = build_prompt(track, 1, worker, ancestors)
            for name, text in heldout_byte_streams():
                assert name not in prompt
                assert text[:24] not in prompt
            for banned in ("test_metric", "best_test", "en_wiki_style", "py_code", "log_stream"):
                assert banned not in prompt
            assert "def build_circuit" in prompt
