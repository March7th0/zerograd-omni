"""CLI entry point for ZeroGrad-Omni."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zerograd_omni.audit import audit_weight_builder_files, verify_weight_bundle
from zerograd_omni.compiler import build_compiler_weights
from zerograd_omni.evals import build_cross_style_vision, build_eval_suites, evaluate_all, evaluate_vision
from zerograd_omni.report import write_html_report


def main() -> int:
    parser = argparse.ArgumentParser(prog="zerograd-omni")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    ev_p = sub.add_parser("eval")
    ev_p.add_argument("--split", choices=["dev", "test"], default="test")
    rep_p = sub.add_parser("report")
    rep_p.add_argument("results_json", type=Path)
    rep_p.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    if args.cmd == "audit":
        pkg = Path(__file__).resolve().parent
        files = [pkg / "compiler.py", pkg / "handwritten.py", *sorted((pkg / "circuits").glob("*.py"))]
        res = audit_weight_builder_files(files)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1
    if args.cmd == "eval":
        w, _ = build_compiler_weights()
        info = verify_weight_bundle(w)
        suites = build_eval_suites(args.split)
        res = evaluate_all(w, suites)
        ood = evaluate_vision(w, build_cross_style_vision())
        print(
            json.dumps(
                {
                    "weights": {k: v for k, v in info.items() if k != "per_layer"},
                    "eval": res,
                    "vision_ood": ood,
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "report":
        bundle = json.loads(args.results_json.read_text(encoding="utf-8"))
        write_html_report(bundle, args.output)
        print(f"WROTE {args.output}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
