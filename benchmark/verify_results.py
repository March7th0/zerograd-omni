"""Hardened mechanical verifier for ZeroGrad-Omni `benchmark/results/full_results.json`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zerograd_omni.audit import audit_weight_builder_files, verify_weight_bundle  # noqa: E402
from zerograd_omni.circuits.vision import build_vision_circuit  # noqa: E402
from zerograd_omni.compiler import build_compiler_weights  # noqa: E402
from zerograd_omni.engine import MAX_PARAMS, count_parameters, engine_sha256  # noqa: E402
from zerograd_omni.handwritten import build_handwritten_byte_lm, build_handwritten_vision  # noqa: E402
from zerograd_omni.runner import MANAGED_MODELS  # noqa: E402
from zerograd_omni.swarm_bench import CONFIGS, PARADIGMS, TASKS, compute_summary  # noqa: E402


def _check_ratio(label: str, num: int, den: int, acc: float) -> None:
    expected = round(num / den, 4) if den else 0.0
    if abs(float(acc) - expected) > 1e-4:
        raise AssertionError(f"{label}: accuracy {acc} != round({num}/{den}, 4)={expected}")


def _check_weights_info(
    label: str,
    stored: dict[str, Any],
    live: dict[str, Any],
    live_eng_sha: str,
    *,
    strict_platform_sha: bool = False,
) -> None:
    for key in (
        "engine_sha256",
        "total_params",
        "nonzero_params",
        "sparsity_pct",
        "d_model",
        "n_layers",
        "vocab_size",
        "within_budget",
    ):
        if stored.get(key) != live.get(key):
            raise AssertionError(f"{label}.{key} mismatch: stored={stored.get(key)!r} live={live.get(key)!r}")
    wsha = str(stored.get("weights_sha256") or "")
    if len(wsha) != 64 or any(c not in "0123456789abcdef" for c in wsha):
        raise AssertionError(f"{label}.weights_sha256 invalid hex: {wsha!r}")
    # Raw float64 .tobytes() digests can differ by 1 ULP across OS libm (MSVC vs glibc
    # on sin/cos/hypot); enforce exact match when --strict-platform-sha is requested.
    if strict_platform_sha and wsha != live.get("weights_sha256"):
        raise AssertionError(
            f"{label}.weights_sha256 mismatch: stored={wsha!r} live={live.get('weights_sha256')!r}"
        )
    if stored.get("engine_sha256") != live_eng_sha:
        raise AssertionError(f"{label}.engine_sha256 != live engine.py")
    if int(stored.get("total_params", 0)) > MAX_PARAMS or not stored.get("within_budget"):
        raise AssertionError(f"{label} exceeds MAX_PARAMS={MAX_PARAMS}")
    if int(stored.get("nonzero_params", 0)) <= 0:
        raise AssertionError(f"{label}.nonzero_params must be > 0")


def _check_byte_lm_block(label: str, blm: dict[str, Any]) -> None:
    streams = list(blm.get("streams") or [])
    if not streams:
        raise AssertionError(f"{label}.streams is empty")
    expected_mean = round(sum(float(r["model_bpb"]) for r in streams) / len(streams), 3)
    if abs(float(blm.get("mean_bpb", -1.0)) - expected_mean) > 1e-3:
        raise AssertionError(f"{label}.mean_bpb {blm.get('mean_bpb')} != {expected_mean}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results", type=Path, default=REPO_ROOT / "benchmark" / "results" / "full_results.json"
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--strict-platform-sha", action="store_true")
    args = parser.parse_args()

    if not args.results.is_file():
        print(f"ERROR: missing {args.results}", file=sys.stderr)
        return 1
    bundle = json.loads(args.results.read_text(encoding="utf-8"))
    if not (bundle.get("audit") or {}).get("ok"):
        print("ERROR: audit.ok is not True", file=sys.stderr)
        return 1
    pkg = REPO_ROOT / "src" / "zerograd_omni"
    bfiles = [pkg / "compiler.py", pkg / "handwritten.py", *sorted((pkg / "circuits").glob("*.py"))]
    aud = audit_weight_builder_files(bfiles)
    if not aud.ok:
        print(f"ERROR: live audit failed: {aud.reasons}", file=sys.stderr)
        return 1

    live_eng_sha = engine_sha256()
    wa, live_manifest = build_compiler_weights()
    live_a = verify_weight_bundle(wa)
    live_vis_nz = count_parameters(build_vision_circuit())["nonzero_params"]
    ta = bundle.get("omni_team_a") or {}
    wi = ta.get("weights_info") or {}
    _check_weights_info(
        "omni_team_a.weights_info",
        wi,
        live_a,
        live_eng_sha,
        strict_platform_sha=args.strict_platform_sha,
    )
    if ta.get("manifest") != live_manifest:
        print("ERROR: omni_team_a.manifest mismatch vs live build_compiler_weights()", file=sys.stderr)
        return 1
    if int(ta.get("vision_nonzero_params", -1)) != int(live_vis_nz):
        print("ERROR: vision_nonzero_params mismatch", file=sys.stderr)
        return 1

    # Internal consistency of Team A held-out eval + OOD
    ev = ta.get("heldout_eval") or {}
    vis = ev.get("vision_native") or {}
    _check_ratio("vision_native", int(vis["correct"]), int(vis["n"]), float(vis["accuracy"]))
    ood = ta.get("vision_ood") or {}
    _check_ratio("vision_ood", int(ood["correct"]), int(ood["n"]), float(ood["accuracy"]))
    tool = ev.get("tool_calling") or {}
    _check_ratio(
        "tool_calling.turn1", int(tool["turn1_correct"]), int(tool["n"]), float(tool["turn1_accuracy"])
    )
    _check_ratio("tool_calling.e2e", int(tool["e2e_correct"]), int(tool["n"]), float(tool["e2e_accuracy"]))
    arith = ev.get("exact_arith") or {}
    _check_ratio("exact_arith", int(arith["correct"]), int(arith["n"]), float(arith["accuracy"]))
    icm = ev.get("ic_memory") or {}
    _check_ratio("ic_memory.kv", int(icm["kv_correct"]), int(icm["kv_n"]), float(icm["kv_accuracy"]))
    drop = round(float(icm["first_mention_bits"]) - float(icm["second_mention_bits"]), 3)
    if abs(float(icm["bits_drop"]) - drop) > 1e-3:
        print(f"ERROR: ic_memory.bits_drop mismatch: {icm['bits_drop']} != {drop}", file=sys.stderr)
        return 1
    logic = ev.get("logic_dyck") or {}
    _check_ratio("logic_dyck", int(logic["correct"]), int(logic["n"]), float(logic["accuracy"]))
    _check_byte_lm_block("omni_team_a.heldout_eval.byte_lm", ev.get("byte_lm") or {})

    # Team B live hash/count + internal consistency
    tb = bundle.get("omni_team_b") or {}
    _check_weights_info(
        "omni_team_b.vision_info",
        tb.get("vision_info") or {},
        verify_weight_bundle(build_handwritten_vision()),
        live_eng_sha,
        strict_platform_sha=args.strict_platform_sha,
    )
    _check_weights_info(
        "omni_team_b.byte_lm_info",
        tb.get("byte_lm_info") or {},
        verify_weight_bundle(build_handwritten_byte_lm()),
        live_eng_sha,
        strict_platform_sha=args.strict_platform_sha,
    )
    tb_sdf = tb.get("vision_sdf") or {}
    _check_ratio("team_b.vision_sdf", int(tb_sdf["correct"]), int(tb_sdf["n"]), float(tb_sdf["accuracy"]))
    tb_ood = tb.get("vision_ood") or {}
    _check_ratio("team_b.vision_ood", int(tb_ood["correct"]), int(tb_ood["n"]), float(tb_ood["accuracy"]))
    _check_byte_lm_block("omni_team_b.byte_lm", tb.get("byte_lm") or {})
    tb_z = tb.get("zorvantis") or {}
    tb_drop = round(float(tb_z["first_mention_bits"]) - float(tb_z["second_mention_bits"]), 3)
    if abs(float(tb_z["bits_drop"]) - tb_drop) > 1e-3:
        print(
            f"ERROR: team_b.zorvantis.bits_drop mismatch: {tb_z['bits_drop']} != {tb_drop}",
            file=sys.stderr,
        )
        return 1

    llm = bundle.get("llm_benchmark") or {}
    trials = list(llm.get("trials") or [])
    expected_grid = {
        (c.name, t.task_id, p, r)
        for c in CONFIGS
        for t in TASKS
        for p in PARADIGMS
        for r in range(1, args.repeats + 1)
    }
    if int(llm.get("error_count", -1)) != 0:
        print(f"ERROR: error_count={llm.get('error_count')}", file=sys.stderr)
        return 1
    if int(llm.get("expected_trials", -1)) != len(expected_grid):
        print(f"ERROR: expected_trials={llm.get('expected_trials')} != {len(expected_grid)}", file=sys.stderr)
        return 1
    if len(trials) != len(expected_grid) or int(llm.get("completed_trials", -1)) != len(expected_grid):
        print(f"ERROR: expected exact {len(expected_grid)} trials, got {len(trials)}", file=sys.stderr)
        return 1

    cfg_map = {c.name: c for c in CONFIGS}
    seen_ids: set[str] = set()
    seen_cells: set[tuple[str, str, str, int]] = set()
    for t in trials:
        tid = str(t.get("trial_id", ""))
        cell = (str(t.get("config")), str(t.get("task_id")), str(t.get("paradigm")), int(t.get("repeat", -1)))
        expected_tid = f"{cell[0]}__{cell[1]}__{cell[2]}__r{cell[3]}"
        if not tid or tid in seen_ids or tid != expected_tid:
            print(f"ERROR: invalid/duplicate trial_id {tid!r} (expected {expected_tid!r})", file=sys.stderr)
            return 1
        seen_ids.add(tid)
        if cell not in expected_grid or cell in seen_cells:
            print(f"ERROR: invalid/duplicate grid cell {cell!r}", file=sys.stderr)
            return 1
        seen_cells.add(cell)
        cfg = cfg_map[cell[0]]
        if t.get("status") != "completed" or t.get("model") != cfg.model or t.get("effort") != cfg.effort:
            print(f"ERROR: status/model/effort mismatch in {tid}", file=sys.stderr)
            return 1
        if type(t.get("audit_ok")) is not bool or type(t.get("passed")) is not bool:
            print(f"ERROR: non-boolean audit_ok/passed in {tid}", file=sys.stderr)
            return 1
        if t["passed"] and not t["audit_ok"]:
            print(f"ERROR: passed=True with audit_ok=False in {tid}", file=sys.stderr)
            return 1
        tm = list(t.get("turn_models") or [])
        ta_m = list(t.get("turn_actual_models") or [])
        if (
            not tm
            or not ta_m
            or ta_m != tm
            or len(tm) != int(t.get("turns_used", 0))
            or not all(m in MANAGED_MODELS and m == cfg.model for m in tm)
        ):
            print(f"ERROR: provenance/fallback mismatch in {tid}: {tm} vs {ta_m}", file=sys.stderr)
            return 1
        sc = float(t.get("score", -1.0))
        if not (0.0 <= sc <= 1.0) or t["passed"] != (sc == 1.0):
            print(f"ERROR: invalid score/passed invariant in {tid}: score={sc}", file=sys.stderr)
            return 1
        tin, tout, tcache, ttot = (
            t.get("input_tokens"),
            t.get("output_tokens"),
            t.get("cache_read_tokens"),
            t.get("total_tokens"),
        )
        if (
            any(type(v) is not int or v < 0 for v in (tin, tout, tcache, ttot))
            or ttot <= 0
            or tin + tout + tcache != ttot
        ):
            print(f"ERROR: token arithmetic mismatch in {tid}", file=sys.stderr)
            return 1

    rec = compute_summary(trials)
    if rec != llm.get("summary"):
        print("ERROR: summary mismatch", file=sys.stderr)
        return 1

    print(
        f"VERIFY_RESULTS_OK trials={len(trials)} tokens={rec['total_tokens']} "
        f"omni_params={wi['total_params']} omni_nz={wi['nonzero_params']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
