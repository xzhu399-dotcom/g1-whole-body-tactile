"""Run one fresh local trial with the unchanged current study implementation.

This is a development attempt, not a new published study revision. Failed and
zero-contact outcomes are preserved. Default output is under ignored outputs/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WALKING = ("W01", "W02", "W04")
LOW = ("C01", "C02", "C03")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WALKING + LOW, default="W01")
    parser.add_argument("--strategy", choices=("whole_body", "distal_only"), default="whole_body")
    parser.add_argument("--variant", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--duration", type=float,
                        help="Simulation seconds; default 110 walking, 45 low tasks")
    parser.add_argument("--uncertainty", choices=("nominal", "drift"), default="nominal")
    parser.add_argument("--output", type=Path,
                        help="Fresh output directory; existing directories are never reused")
    args = parser.parse_args()
    duration = args.duration if args.duration is not None else (110. if args.family in WALKING else 45.)
    if not math.isfinite(duration) or duration < .02:
        parser.error("--duration must be finite and at least 0.02 seconds")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output or ROOT / "outputs" /
              f"{args.family}-V{args.variant:02d}-S{args.seed}-{args.strategy}-{stamp}").resolve()
    if output.exists():
        parser.error(f"Output exists; choose a fresh directory: {output}")
    # Keep compiled-model hard links on the same filesystem as the new trial.
    runtime = output.parent / "_runtime"
    options = dict(family=args.family, variant=args.variant, seed=args.seed,
                   duration=duration, strategy=args.strategy,
                   cohort="development", study_root=runtime)
    print(f"Running {args.family}; output: {output}", flush=True)
    if args.family in WALKING:
        from tactile_study.whole_body.walking_run import execute
        metrics = execute(output, uncertainty_profile=args.uncertainty, **options)
    else:
        from tactile_study.whole_body.low_run import execute
        metrics = execute(output, navigation_uncertainty=args.uncertainty, **options)
    result = {"output": str(output), "cohort": "development",
              "success": metrics["success"], "termination_reason": metrics["termination_reason"],
              "duration_s": metrics["duration_s"],
              "note": "Trial completion is distinct from task success; both outcomes are retained."}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
