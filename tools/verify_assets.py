"""Verify every bundled model/policy against assets_manifest.json (no downloads)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path, manifest: Path) -> dict:
    root = root.resolve()
    records = json.loads(manifest.read_text(encoding="utf-8"))["assets"]
    if not records:
        raise ValueError("The asset manifest contains no files")
    problems, seen, verified_bytes = [], set(), 0
    for record in records:
        name = record["path"]
        path = (root / name).resolve()
        if not path.is_relative_to(root) or Path(name).is_absolute():
            raise ValueError(f"Asset path escapes the repository: {name}")
        if name in seen:
            raise ValueError(f"Duplicate asset in manifest: {name}")
        seen.add(name)
        if not path.is_file():
            problems.append({"path": name, "problem": "missing"})
        elif path.stat().st_size != record["bytes"]:
            problems.append({"path": name, "problem": "size mismatch"})
        elif sha256(path) != record["sha256"]:
            problems.append({"path": name, "problem": "SHA256 mismatch"})
        else:
            verified_bytes += record["bytes"]
    return {"status": "passed" if not problems else "failed",
            "expected_files": len(records), "verified_files": len(records) - len(problems),
            "verified_bytes": verified_bytes, "problems": problems}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path,
                        help="Defaults to assets_manifest.json inside --root")
    args = parser.parse_args()
    result = verify(args.root, args.manifest or args.root / "assets_manifest.json")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
