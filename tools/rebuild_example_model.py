"""Rebuild a saved run's model only when its original SHA256 is reproduced.

This constructs geometry/controllers without running a trial. It never changes
recorded trajectories, metrics or source code. A different MuJoCo/platform build
may produce a different binary; mismatches are rejected, never substituted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def reconstruct(metrics: dict):
    family, variant = metrics["family_id"], metrics["variant"]
    if family in ("W01", "W02", "W04"):
        from tactile_study.whole_body.walking_scenes import build_walking_scene
        from tactile_study.restart.controllers.duet import DuetController
        model, _, _ = build_walking_scene(family, variant)
        controller = DuetController(model, transfer=True)
    elif family in ("C01", "C02", "C03"):
        from tactile_study.whole_body.low_scenes import build_low_scene
        model, _, _ = build_low_scene(family, variant)
        if family in ("C01", "C03"):
            from tactile_study.whole_body.low_controllers import BodyAwareCrawlController
            controller = BodyAwareCrawlController(model, transfer=True, control_dt=.008)
        else:
            from tactile_study.restart.controllers.homie_waist_lean import HomieWaistLean
            controller = HomieWaistLean(model)
    else:
        raise ValueError(f"Not a current task family: {family}")
    return model, controller


def rebuild(run: Path, output: Path) -> dict:
    import mujoco

    run, output = run.resolve(), output.resolve()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    expected = metrics["model_sha256"]
    if output.exists():
        actual = hashlib.sha256(output.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Existing model differs from recorded hash; preserved: {output}")
        return {"status": "verified_existing", "model": str(output), "sha256": actual}
    model, _controller = reconstruct(metrics)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="model_rebuild_", dir=output.parent) as folder:
        temporary = Path(folder) / "model.mjb"
        mujoco.mj_saveModel(model, str(temporary), None)
        actual = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Rebuilt model hash differs: expected {expected}, got {actual}. "
                             "No substitute model saved; use the original binary or matching environment.")
        # Exclusive creation also protects against another process writing the output.
        with output.open("xb") as destination:
            destination.write(temporary.read_bytes())
    return {"status": "rebuilt_verified", "model": str(output), "sha256": actual,
            "family": metrics["family_id"], "variant": metrics["variant"],
            "new_simulation_executed": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Default: RUN/model.mjb; refuses mismatching existing files")
    args = parser.parse_args()
    print(json.dumps(rebuild(args.run, args.output or args.run / "model.mjb"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
