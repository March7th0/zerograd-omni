"""CLI entrypoint for the ZeroGrad-Omni multi-generation evolutionary swarm."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zerograd_omni.evolution import TRACKS, run_evolution  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ZeroGrad-Omni evolutionary swarm.")
    parser.add_argument("--track", choices=("all", *TRACKS), default="all")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--llm-concurrency", type=int, default=8)
    parser.add_argument("--llm-timeout", type=int, default=480)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "benchmark" / "results")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tracks = TRACKS if args.track == "all" else (args.track,)
    bundles = []
    for track in tracks:
        bundle = run_evolution(
            track,
            args.results_dir,
            generations=args.generations,
            workers=args.workers,
            llm_concurrency=args.llm_concurrency,
            llm_timeout_s=args.llm_timeout,
            dry_run=args.dry_run,
            resume=not args.no_resume,
        )
        bundles.append(bundle)
    print(json.dumps({"tracks": [b["track"] for b in bundles], "best": [b["best"] for b in bundles]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
