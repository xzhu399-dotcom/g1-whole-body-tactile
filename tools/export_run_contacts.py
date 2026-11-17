"""Export one run's contact points to a flat CSV using the published field schema.

Includes support, task/environment and below-1N records, with explicit flags.
Rows are sampled contact points, not independent contact episodes or rates.
Requires pyarrow, included in requirements-current.txt.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def export(run: Path, output: Path, *, study_revision: str, batch_size: int = 25000) -> dict:
    import pyarrow as pa
    import pyarrow.csv as csv
    from tactile_study.whole_body.coordinate_export_fields import CONTACT_SCHEMA, contact_table

    run, output = run.resolve(), output.resolve()
    source = run / "sensor_surface_contacts.jsonl.gz"
    if not source.is_file():
        source = run / "sensor_surface_contacts.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"No sensor surface contact log in {run}")
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = {"study_revision": study_revision,
                "profile": metrics.get("uncertainty_profile", metrics.get("navigation_uncertainty_profile", "nominal")),
                "family_id": metrics["family_id"], "campaign": run.parent.name,
                "run_id": metrics.get("run_id", run.name), "variant": metrics["variant"],
                "seed": metrics["seed"], "strategy": metrics["strategy"],
                "success": metrics["success"], "termination_reason": metrics["termination_reason"]}
    sidecar = output.with_suffix(output.suffix + ".metadata.json")
    pending = output.with_suffix(output.suffix + ".pending")
    for path in (output, sidecar, pending):
        if path.exists():
            raise FileExistsError(f"Preserve existing output: {path}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, batch = 0, []
    opener = gzip.open if source.suffix == ".gz" else open
    # Own the file handle explicitly: Arrow's path-based writer may keep its
    # underlying stream open after close(), preventing a Windows rename.
    with opener(source, "rt", encoding="utf-8") as stream, pending.open("xb") as destination, \
            csv.CSVWriter(destination, CONTACT_SCHEMA) as writer:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Unexpected empty source line {line_number}")
            batch.append(json.loads(line))
            if len(batch) >= batch_size:
                table = contact_table(pa.Table.from_pylist(batch), dict(metadata, source_row_offset=rows))
                writer.write_table(table)
                rows += len(batch)
                batch.clear()
        if batch:
            writer.write_table(contact_table(pa.Table.from_pylist(batch), dict(metadata, source_row_offset=rows)))
            rows += len(batch)
    pending.replace(output)
    report = {"status": "complete", "csv": output.name, "rows": rows,
              "csv_sha256": sha256(output), "source_file": source.name,
              "source_sha256": sha256(source), "metrics_sha256": sha256(metrics_path),
              "trial": metadata, "units": {"coordinates": "metres", "normal_force": "newtons"},
              "row_meaning": "One positive-force sampled robot/environment contact point; not an independent episode",
              "coordinate_frames": {"world": "Evaluator-only simulator world",
                  "link": "Named articulated body_name frame", "geom": "Named geom_name frame",
                  "quantized_taxel_link": "10mm quantized link position; not the exact contact position"},
              "filters": "None; support/environment and 1N threshold are explicit per-row flags",
              "publication": "This per-run export does not refresh or replace published aggregate measurements."}
    sidecar.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default: RUN/exports/contacts.csv")
    parser.add_argument("--study-revision", default="unpublished-local-run")
    parser.add_argument("--batch-size", type=int, default=25000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    report = export(args.run, args.output or args.run / "exports/contacts.csv",
                    study_revision=args.study_revision, batch_size=args.batch_size)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
