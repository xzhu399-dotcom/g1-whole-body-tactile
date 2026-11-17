"""Offline descriptive contact analysis; no simulation or placement recommendation.

Each sample describes the interval [time_s, time_s + dt_s). ``step`` is a
logging sample index, not a decimated physics-step counter. Missing intervals
are never filled. Encounters require adjacent indices and contiguous time.
CSV files must retain valid no-contact samples and use the declared headers.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


BODY_PARTS = (
    "head", "torso", "pelvis", "shoulder", "upper_arm", "elbow", "forearm",
    "wrist", "hand", "hip", "thigh", "knee", "shin", "ankle", "foot",
)
BODY_SIDES = tuple(
    (body, side) for body in BODY_PARTS
    for side in (("none",) if body in {"head", "torso", "pelvis"} else ("left", "right"))
)
COUNTERPART_CLASSES = ("obstacle", "floor_support", "self", "held_object", "object_world", "unknown")
SECTORS = ("front", "outer", "top", "rear", "inner", "bottom", "unknown")
SAMPLE_FIELDS = (
    "episode_id", "group_id", "scene_id", "seed", "step", "time_s", "dt_s",
    "body_part", "side", "valid", "exposed",
)
CONTACT_FIELDS = (
    "episode_id", "step", "body_part", "side", "counterpart_class", "point_id",
    "local_x_m", "local_y_m", "local_z_m", "normal_force_n", "sector",
    "eligible_navigation", "on_time", "opportunity_id",
)
BODY_SUMMARY_FIELDS = (
    "group_id", "body_part", "side", "contact_class", "data_status",
    "observed_rows", "invalid_rows", "valid_steps", "contact_steps", "occupancy",
    "valid_time_s", "contact_duration_s", "encounters", "mean_force_while_touching_n",
    "exposed_valid_steps", "exposed_contact_steps", "exposed_occupancy",
)
SECTOR_SUMMARY_FIELDS = (
    "group_id", "body_part", "side", "sector", "data_status", "valid_steps",
    "obstacle_contact_steps", "occupancy", "point_count", "point_fraction",
    "point_rate_per_observed_s", "surface_area_m2", "surface_density_per_m2",
)
NAVIGATION_FIELDS = (
    "group_id", "body_part", "side", "data_status", "unique_labeled_opportunities_touched",
    "eligible_opportunities_touched", "eligible_opportunities_hit_on_time",
    "unknown_eligibility_opportunities_touched", "eligible_opportunities_with_unknown_timing",
    "eligible_hidden_opportunity_denominator", "on_time_coverage",
)


class AnalysisError(ValueError):
    """Input violates the declared data contract; analysis would be misleading."""


def _read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(fields):
            raise AnalysisError(f"{path.name}: headers must exactly match the declared schema")
        rows = list(reader)
    for line, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise AnalysisError(f"{path.name}:{line}: missing or extra CSV cells")
    return rows


def _number(text, field, *, nonnegative=False, positive=False):
    try:
        value = float(text)
    except (TypeError, ValueError) as error:
        raise AnalysisError(f"{field}: expected a number, got {text!r}") from error
    if not math.isfinite(value) or (nonnegative and value < 0) or (positive and value <= 0):
        raise AnalysisError(f"{field}: invalid finite range: {text!r}")
    return value


def _integer(text, field):
    try:
        value = int(text)
    except (TypeError, ValueError) as error:
        raise AnalysisError(f"{field}: expected a nonnegative integer") from error
    if value < 0 or str(value) != text:
        raise AnalysisError(f"{field}: expected a canonical nonnegative integer")
    return value


def _flag(value, field, unknown=False):
    if value not in (("0", "1", "unknown") if unknown else ("0", "1")):
        raise AnalysisError(f"{field}: invalid flag {value!r}")
    return value


def _identity(row):
    if (row["body_part"], row["side"]) not in BODY_SIDES:
        raise AnalysisError(f"Unknown body/side: {row['body_part']}/{row['side']}")
    if not row["episode_id"].strip():
        raise AnalysisError("episode_id must be nonempty")
    return (row["episode_id"], _integer(row["step"], "step"), row["body_part"], row["side"])


def _contiguous(previous, current):
    return current["step"] == previous["step"] + 1 and math.isclose(
        current["time_s"], previous["time_s"] + previous["dt_s"], rel_tol=1e-9, abs_tol=1e-9,
    )


def _parse(samples_path, contacts_path, expected_groups):
    samples = {}
    episodes = {}
    frames = {}
    scene_groups = {}
    for row in _read(samples_path, SAMPLE_FIELDS):
        key = _identity(row)
        if key in samples:
            raise AnalysisError(f"Duplicate sample key: {key}")
        if not row["group_id"].strip() or not row["scene_id"].strip():
            raise AnalysisError("group_id and scene_id must be nonempty")
        if expected_groups is not None and row["group_id"] not in expected_groups:
            raise AnalysisError(f"Unknown group_id: {row['group_id']}")
        row = dict(row, step=key[1], seed=_integer(row["seed"], "seed"),
                   time_s=_number(row["time_s"], "time_s", nonnegative=True),
                   dt_s=_number(row["dt_s"], "dt_s", positive=True))
        for field in ("valid", "exposed"):
            row[field] = _flag(row[field], field)
        episode_metadata = (row["group_id"], row["scene_id"], row["seed"])
        if episodes.setdefault(key[0], episode_metadata) != episode_metadata:
            raise AnalysisError(f"Episode {key[0]} changes group, scene or seed")
        if scene_groups.setdefault(row["scene_id"], row["group_id"]) != row["group_id"]:
            raise AnalysisError(f"Scene {row['scene_id']} belongs to several groups")
        frame_metadata = (row["time_s"], row["dt_s"], row["exposed"])
        if frames.setdefault(key[:2], frame_metadata) != frame_metadata:
            raise AnalysisError(f"Inconsistent time, dt or exposure within episode/step {key[:2]}")
        samples[key] = row

    episode_frames = defaultdict(list)
    for (episode, step), (time_s, dt_s, exposed) in frames.items():
        episode_frames[episode].append({"step": step, "time_s": time_s, "dt_s": dt_s})
    skipped_steps = 0
    temporal_gaps = 0
    for episode, sequence in episode_frames.items():
        sequence.sort(key=lambda row: row["step"])
        for previous, current in zip(sequence, sequence[1:]):
            end = previous["time_s"] + previous["dt_s"]
            if current["time_s"] <= previous["time_s"] or current["time_s"] < end - 1e-9:
                raise AnalysisError(f"Overlapping or nonmonotonic sample intervals in {episode}")
            skipped_steps += current["step"] - previous["step"] - 1
            temporal_gaps += not math.isclose(current["time_s"], end, rel_tol=1e-9, abs_tol=1e-9)

    contacts = []
    point_ids = set()
    opportunity_labels = {}
    unmapped_points = 0
    for row in _read(contacts_path, CONTACT_FIELDS):
        key = _identity(row)
        if key not in samples:
            raise AnalysisError(f"Contact references a missing sample: {key}")
        if samples[key]["valid"] != "1":
            raise AnalysisError(f"Contact references an invalid sample: {key}")
        if row["counterpart_class"] not in COUNTERPART_CLASSES:
            raise AnalysisError(f"Unknown counterpart_class: {row['counterpart_class']}")
        if not row["point_id"].strip():
            raise AnalysisError("point_id must be nonempty")
        point_key = key[:2] + (row["point_id"],)
        if point_key in point_ids:
            raise AnalysisError(f"Duplicate contact point ID within episode/step: {point_key}")
        point_ids.add(point_key)
        coordinates = [row[field] for field in ("local_x_m", "local_y_m", "local_z_m")]
        if any(coordinates) and not all(coordinates):
            raise AnalysisError("Local coordinates must be all present or all blank")
        if all(coordinates):
            for value in coordinates:
                _number(value, "local coordinate")
        else:
            unmapped_points += 1
        if row["sector"] not in SECTORS:
            raise AnalysisError(f"Unknown sector: {row['sector']}")
        row = dict(row, step=key[1], normal_force_n=_number(row["normal_force_n"], "normal_force_n", nonnegative=True))
        for field in ("eligible_navigation", "on_time"):
            row[field] = _flag(row[field], field, unknown=True)
        if (row["eligible_navigation"] == "1" or row["on_time"] != "unknown") and not row["opportunity_id"].strip():
            raise AnalysisError("Known on_time or eligible navigation requires opportunity_id")
        if row["eligible_navigation"] == "1" and row["counterpart_class"] != "obstacle":
            raise AnalysisError("Eligible navigation hits must be classified obstacle contacts")
        if row["opportunity_id"] and row["eligible_navigation"] != "unknown":
            opportunity = (key[0], row["opportunity_id"])
            if opportunity_labels.setdefault(opportunity, row["eligible_navigation"]) != row["eligible_navigation"]:
                raise AnalysisError(f"Conflicting eligibility labels for opportunity {opportunity}")
        contacts.append((key, row))
    return samples, contacts, episodes, {
        "observed_episode_steps": len(frames),
        "skipped_step_indices_within_observed_range": skipped_steps,
        "temporal_gaps_within_observed_range": temporal_gaps,
        "missing_body_step_rows_against_27_channel_contract": len(frames) * len(BODY_SIDES) - len(samples),
        "invalid_sample_rows": sum(row["valid"] == "0" for row in samples.values()),
        "points_without_local_coordinates": unmapped_points,
        "limits": "Absent episodes, missing leading/trailing intervals and unreported contact-slot loss cannot be inferred from these CSVs.",
    }


def _encounters(keys, samples):
    per_episode = defaultdict(list)
    for key in keys:
        per_episode[key[0]].append(samples[key])
    count = 0
    for sequence in per_episode.values():
        sequence.sort(key=lambda row: row["step"])
        count += 1 + sum(not _contiguous(a, b) for a, b in zip(sequence, sequence[1:]))
    return count


def _csv_write(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _provenance(path):
    sidecar = path.parent / "provenance.json"
    if sidecar.is_file():
        with sidecar.open(encoding="utf-8-sig") as stream:
            return json.load(stream)
    return {"kind": "unverified_import", "note": "No provenance sidecar; measurements are not assumed to be real robot or simulation data."}


def summarize(samples_path: Path, contacts_path: Path, output_dir: Path,
              expected_groups: list[str] | None = None) -> dict:
    """Validate logs and write descriptive CSVs plus an auditable JSON report.

    Refuses existing output directories. ``expected_groups`` rejects unknown
    group IDs and emits no_data rows for missing groups. Unknown scene IDs
    require catalog validation by the importer; this function only checks
    consistency of scene/group/episode identities.
    """
    samples_path, contacts_path, output_dir = map(Path, (samples_path, contacts_path, output_dir))
    if expected_groups is not None:
        if len(set(expected_groups)) != len(expected_groups) or any(not group.strip() for group in expected_groups):
            raise AnalysisError("expected_groups must contain distinct nonempty IDs")
    samples, contacts, episodes, diagnostics = _parse(samples_path, contacts_path, expected_groups)
    groups = sorted({row["group_id"] for row in samples.values()}) if expected_groups is None else list(expected_groups)
    sample_groups = defaultdict(dict)
    contact_groups = defaultdict(list)
    for key, row in samples.items():
        sample_groups[(row["group_id"], key[2], key[3])][key] = row
    for key, row in contacts:
        contact_groups[(samples[key]["group_id"], key[2], key[3])].append((key, row))
    body_rows, sector_rows, navigation_rows = [], [], []
    for group in groups:
        for body, side in BODY_SIDES:
            identity = {"group_id": group, "body_part": body, "side": side}
            observed = sample_groups[(group, body, side)]
            valid = {key: row for key, row in observed.items() if row["valid"] == "1"}
            hits = contact_groups[(group, body, side)]
            valid_steps = len(valid)
            valid_time = math.fsum(row["dt_s"] for row in valid.values()) if valid_steps else None
            exposed_steps = sum(row["exposed"] == "1" for row in valid.values())
            status = "observed" if valid_steps else "no_data"
            for contact_class in ("all",) + COUNTERPART_CLASSES:
                selected = [(key, row) for key, row in hits if contact_class == "all" or row["counterpart_class"] == contact_class]
                forces = defaultdict(list)
                for key, row in selected:
                    forces[key].append(row["normal_force_n"])
                touching = set(forces)
                exposed_contacts = sum(samples[key]["exposed"] == "1" for key in touching)
                body_rows.append(dict(identity, contact_class=contact_class, data_status=status,
                    observed_rows=len(observed), invalid_rows=len(observed) - valid_steps, valid_steps=valid_steps,
                    contact_steps=len(touching) if valid_steps else None,
                    occupancy=len(touching) / valid_steps if valid_steps else None,
                    valid_time_s=valid_time,
                    contact_duration_s=math.fsum(samples[key]["dt_s"] for key in touching) if valid_steps else None,
                    encounters=_encounters(touching, samples) if valid_steps else None,
                    mean_force_while_touching_n=(math.fsum(math.fsum(values) for values in forces.values()) / len(forces)) if forces else None,
                    exposed_valid_steps=exposed_steps if valid_steps else None,
                    exposed_contact_steps=exposed_contacts if valid_steps else None,
                    exposed_occupancy=exposed_contacts / exposed_steps if exposed_steps else None))
            obstacle_hits = [(key, row) for key, row in hits if row["counterpart_class"] == "obstacle"]
            for sector in SECTORS:
                selected = [(key, row) for key, row in obstacle_hits if row["sector"] == sector]
                unique_steps = {key for key, row in selected}
                sector_rows.append(dict(identity, sector=sector, data_status=status, valid_steps=valid_steps,
                    obstacle_contact_steps=len(unique_steps) if valid_steps else None,
                    occupancy=len(unique_steps) / valid_steps if valid_steps else None,
                    point_count=len(selected) if valid_steps else None,
                    point_fraction=len(selected) / len(obstacle_hits) if obstacle_hits else None,
                    point_rate_per_observed_s=len(selected) / valid_time if valid_time else None,
                    surface_area_m2=None, surface_density_per_m2=None))
            opportunities = defaultdict(list)
            for key, row in obstacle_hits:
                if row["opportunity_id"]:
                    opportunities[(key[0], row["opportunity_id"])].append(row)
            eligible = {key: rows for key, rows in opportunities.items() if any(row["eligible_navigation"] == "1" for row in rows)}
            navigation_rows.append(dict(identity, data_status=status,
                unique_labeled_opportunities_touched=len(opportunities) if valid_steps else None,
                eligible_opportunities_touched=len(eligible) if valid_steps else None,
                eligible_opportunities_hit_on_time=sum(any(row["eligible_navigation"] == "1" and row["on_time"] == "1" for row in rows) for rows in eligible.values()) if valid_steps else None,
                unknown_eligibility_opportunities_touched=sum(all(row["eligible_navigation"] == "unknown" for row in rows) for rows in opportunities.values()) if valid_steps else None,
                eligible_opportunities_with_unknown_timing=sum(any(row["on_time"] == "unknown" for row in rows) and not any(row["on_time"] == "1" for row in rows) for rows in eligible.values()) if valid_steps else None,
                eligible_hidden_opportunity_denominator=None, on_time_coverage=None))

    touched_episodes = {key[0] for key, row in contacts}
    valid_episodes = {key[0] for key, row in samples.items() if row["valid"] == "1"}
    report = {
        "schema_version": 1, "status": "observed" if valid_episodes else "no_data",
        "groups": groups, "episodes_observed": len(episodes), "episodes_with_valid_samples": len(valid_episodes),
        "episodes_with_no_logged_contacts": len(valid_episodes - touched_episodes),
        "sample_rows": len(samples), "contact_point_rows": len(contacts),
        "diagnostics": diagnostics,
        "input_provenance": {"samples": _provenance(samples_path), "contacts": _provenance(contacts_path)},
        "input_sha256": {"samples": hashlib.sha256(samples_path.read_bytes()).hexdigest(), "contacts": hashlib.sha256(contacts_path.read_bytes()).hexdigest()},
        "definitions": {
            "occupancy": "Unique valid contact steps / valid observed steps, separately by body, side and counterpart class. Missing samples excluded, never imputed.",
            "all": "All logged classes, including self, held_object and object_world. This is not a direct skin-only or obstacle-only metric.",
            "duration": "Sum dt_s once per unique touching step. Sample interval duration; no interpolation across missing time.",
            "encounters": "Consecutive touching logging steps for this body/side/class, requiring step difference 1 and contiguous time intervals; zero gap tolerance. Not identity-tracked object encounters.",
            "force": "Arithmetic mean over touching steps of the sum of point normal_force_n within each step/class. Not a vector resultant or time-weighted mean; force frames and source reduction must be validated by exporter.",
            "sectors": "Obstacle-only unique-step occupancy. Point fractions/rates depend on solver sampling and contact slots; no surface-area density without measured area.",
            "navigation": "Unique (episode_id, opportunity_id) hit counts only. No untouched opportunities, visibility universe, or denominator was supplied; coverage and patch ranking are unavailable.",
            "missing": "Zero contact occupancy means valid recorded time without logged contact. No valid observations means blank/null contact metrics. Header-only inputs mean no_data.",
        },
        "recommendation_status": "unavailable_without_opportunity_universe_visibility_and_patch_footprints",
        "outputs": ["body_summary.csv", "sector_summary.csv", "navigation_hits.csv", "analysis_report.json"],
    }
    rendered_report = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output_dir.mkdir(parents=True, exist_ok=False)
    _csv_write(output_dir / "body_summary.csv", BODY_SUMMARY_FIELDS, body_rows)
    _csv_write(output_dir / "sector_summary.csv", SECTOR_SUMMARY_FIELDS, sector_rows)
    _csv_write(output_dir / "navigation_hits.csv", NAVIGATION_FIELDS, navigation_rows)
    (output_dir / "analysis_report.json").write_text(rendered_report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-groups", nargs="*")
    args = parser.parse_args()
    try:
        report = summarize(args.samples, args.contacts, args.output_dir, args.expected_groups)
    except (AnalysisError, OSError, csv.Error, json.JSONDecodeError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
