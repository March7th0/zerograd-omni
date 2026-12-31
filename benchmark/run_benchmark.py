"""Runner script for ZeroGrad-Omni held-out unified eval + 96-trial M4-max circuit benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zerograd_omni.audit import audit_weight_builder_files, verify_weight_bundle  # noqa: E402
from zerograd_omni.circuits.vision import build_vision_circuit  # noqa: E402
from zerograd_omni.compiler import build_compiler_weights  # noqa: E402
from zerograd_omni.engine import count_parameters  # noqa: E402
from zerograd_omni.evals import (  # noqa: E402
    build_cross_style_vision,
    build_eval_suites,
    evaluate_byte_lm,
    evaluate_exact_arith,
    evaluate_ic_memory,
    evaluate_logic,
    evaluate_tool_calling,
    evaluate_vision,
)
from zerograd_omni.handwritten import build_handwritten_byte_lm, build_handwritten_vision  # noqa: E402
from zerograd_omni.report import write_html_report  # noqa: E402
from zerograd_omni.swarm_bench import CONFIGS, TASKS, run_benchmark  # noqa: E402


def _eval_one_capability(kind: str) -> tuple[str, dict[str, Any]]:
    wa, _ = build_compiler_weights()
    suites = build_eval_suites("test")
    if kind == "vision_native":
        return kind, evaluate_vision(wa, suites.vision)
    if kind == "vision_ood":
        return kind, evaluate_vision(wa, build_cross_style_vision())
    if kind == "tool_calling":
        return kind, evaluate_tool_calling(wa, suites.tools)
    if kind == "exact_arith":
        return kind, evaluate_exact_arith(wa, suites.arith)
    if kind == "ic_memory":
        return kind, evaluate_ic_memory(wa, suites.zorvantis, suites.kv_mem)
    if kind == "logic_dyck":
        return kind, evaluate_logic(wa, suites.logic)
    if kind == "byte_lm":
        return kind, evaluate_byte_lm(wa, suites.byte_lm_texts)
    raise ValueError(f"unknown capability: {kind}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "benchmark" / "results")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--llm-concurrency", type=int, default=10)
    parser.add_argument("--llm-timeout", type=int, default=480)
    parser.add_argument("--only-config", default=None)
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--skip-omni-eval", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    configs = tuple(c for c in CONFIGS if args.only_config is None or c.name == args.only_config)
    tasks = TASKS[: args.limit_tasks] if args.limit_tasks else TASKS

    llm_bundle = run_benchmark(
        args.results_dir,
        configs=configs,
        tasks=tasks,
        repeats=args.repeats,
        llm_concurrency=args.llm_concurrency,
        llm_timeout_s=args.llm_timeout,
        resume=not args.no_resume,
    )

    if not args.skip_omni_eval:
        pkg = REPO_ROOT / "src" / "zerograd_omni"
        builder_files = [
            pkg / "compiler.py",
            pkg / "handwritten.py",
            *sorted((pkg / "circuits").glob("*.py")),
        ]
        aud = audit_weight_builder_files(builder_files)
        if not aud.ok:
            raise RuntimeError(f"audit gate failed: {aud.reasons}")
        wa, manifest = build_compiler_weights()
        info = verify_weight_bundle(wa)
        vis_nz = count_parameters(build_vision_circuit())["nonzero_params"]

        kinds = [
            "vision_native",
            "vision_ood",
            "tool_calling",
            "exact_arith",
            "ic_memory",
            "logic_dyck",
            "byte_lm",
        ]
        print(f"[zerograd-omni] Running parallel held-out test eval ({len(kinds)} workers)...", flush=True)
        with ProcessPoolExecutor(max_workers=6) as pool:
            pairs = list(pool.map(_eval_one_capability, kinds))
        ev_map = dict(pairs)
        ood_a = ev_map.pop("vision_ood")

        test_suites = build_eval_suites("test")
        wb_v = build_handwritten_vision()
        wb_lm = build_handwritten_byte_lm()
        tb = {
            "vision_info": {k: v for k, v in verify_weight_bundle(wb_v).items() if k != "per_layer"},
            "vision_sdf": evaluate_vision(wb_v, test_suites.vision[:60], max_trace=0),
            "vision_ood": evaluate_vision(wb_v, build_cross_style_vision(), max_trace=0),
            "byte_lm_info": {k: v for k, v in verify_weight_bundle(wb_lm).items() if k != "per_layer"},
            "byte_lm": evaluate_byte_lm(wb_lm, test_suites.byte_lm_texts),
            "zorvantis": evaluate_ic_memory(wb_lm, test_suites.zorvantis[:30], []),
        }
        full_bundle = {
            "schema_version": 1,
            "audit": aud.to_dict(),
            "omni_team_a": {
                "weights_info": info,
                "vision_nonzero_params": vis_nz,
                "manifest": manifest,
                "heldout_eval": ev_map,
                "vision_ood": ood_a,
            },
            "omni_team_b": tb,
            "llm_benchmark": llm_bundle,
        }
        out_json = args.results_dir / "full_results.json"
        out_json.write_text(json.dumps(full_bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_html_report(full_bundle, args.results_dir / "report.html")
        print(f"[zerograd-omni] WROTE {out_json} and report.html", flush=True)

    ok = (
        llm_bundle["completed_trials"] == llm_bundle["expected_trials"]
        and llm_bundle["error_count"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
