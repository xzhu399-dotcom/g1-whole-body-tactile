"""Native MuJoCo contact records without body-level reduction.

Call mj_forward(model, data) immediately before extraction after changing state
or stepping. This module reads cached contacts/poses and never advances data.
The caller remains responsible for timestep, episode/environment ownership,
contact-slot diagnostics, model provenance, and whether a motion is physical.

Conventions verified against MuJoCo 3.3.7 mjdata.h and official documentation:
https://mujoco.readthedocs.io/en/3.3.7/APIreference/APItypes.html#mjcontact
https://mujoco.readthedocs.io/en/3.3.7/APIreference/APIfunctions.html#mj-contactforce
"""

from __future__ import annotations

import math


def _dependencies():
    import mujoco
    import numpy as np
    return mujoco, np


def _finite_list(value, np, label):
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite native {label}")
    return array.tolist()


def _body_fields(model, data, geom_id, point, suffix, mujoco, np):
    if geom_id < 0:  # Flex contacts have no single rigid geom/body frame.
        return {
            f"geom{suffix}_name": None, f"body{suffix}_id": None,
            f"body{suffix}_name": None, f"body{suffix}_point_local_m": None,
            f"world_from_body{suffix}": None,
        }
    if geom_id >= model.ngeom:
        raise ValueError(f"Contact geom ID {geom_id} is outside model.ngeom")
    body_id = int(model.geom_bodyid[geom_id])
    rotation = np.asarray(data.xmat[body_id]).reshape(3, 3)
    translation = np.asarray(data.xpos[body_id])
    return {
        f"geom{suffix}_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id),
        f"body{suffix}_id": body_id,
        f"body{suffix}_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
        f"body{suffix}_point_local_m": _finite_list(rotation.T @ (point - translation), np, "body-local point"),
        f"world_from_body{suffix}": {
            "rotation": _finite_list(rotation, np, "body rotation"),
            "translation_m": _finite_list(translation, np, "body translation"),
            "quaternion_wxyz": _finite_list(data.xquat[body_id], np, "body quaternion"),
        },
    }


def extract_contacts(model, data, *, geometry_only=False) -> list[dict]:
    """Return one JSON-serializable record for every native detected contact.

    Geometry-only mode never reads contact force and marks it null, even if a
    solver force happens to be cached. No collision point is projected to a
    visual shell. Positive-distance contacts and excluded contacts are retained
    with native distance/solver flags; downstream code must distinguish them
    from actual touch. Native contact indices identify slots at this instant,
    not persistent encounters across time.
    """
    mujoco, np = _dependencies()
    if not math.isfinite(float(data.time)):
        raise ValueError("Nonfinite simulation time")
    records = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        geom1, geom2 = (int(value) for value in contact.geom)
        point = np.asarray(contact.pos)
        frame = np.asarray(contact.frame).reshape(3, 3)
        if not math.isfinite(float(contact.dist)) or not math.isfinite(float(contact.includemargin)):
            raise ValueError("Nonfinite native contact distance/margin")
        force = None
        if not geometry_only:
            native_force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(model, data, index, native_force)
            force = _finite_list(native_force, np, "contact force/torque")
        record = {
            "schema_version": 1, "source": "mujoco.mjData.contact",
            "mujoco_version": mujoco.__version__, "time_s": float(data.time),
            "contact_index": index, "geom1_id": geom1, "geom2_id": geom2,
            "world_point_m": _finite_list(point, np, "world contact point"),
            "normal_world_geom1_to_geom2": _finite_list(frame[0], np, "contact normal"),
            "contact_frame_rows_world": _finite_list(frame, np, "contact frame"),
            "distance_m": float(contact.dist),
            "include_margin_m": float(contact.includemargin),
            "contact_dimension": int(contact.dim), "exclude": int(contact.exclude),
            "efc_address": int(contact.efc_address),
            "flex_ids": [int(value) for value in contact.flex],
            "element_ids": [int(value) for value in contact.elem],
            "vertex_ids": [int(value) for value in contact.vert],
            "geometry_only": bool(geometry_only), "force6_contact": force,
            "force_provenance": "unavailable_geometry_only" if geometry_only else "native_mj_contactForce",
            "contact_reduction": "none",
            "units": {"position": "m", "distance": "m", "time": "s", "force": "N", "torque": "N*m"},
            "conventions": {
                "point": "Native collision midpoint between geoms; not a projected physical shell point.",
                "normal": "Contact-frame first row; world direction from geom1 to geom2.",
                "contact_frame": "Rows are world-space normal, tangent1, tangent2 axes; world_vector = frame.T @ contact_vector.",
                "body_pose": "MuJoCo body frame, not inertial/COM frame; world_point = rotation @ body_point + translation_m; quaternion order wxyz.",
                "force6": "Unmodified mj_contactForce result: force[normal,tangent1,tangent2], torque[normal,tangent1,tangent2], in the contact frame.",
                "distance": "Negative means penetration; detected positive-distance contacts are retained and may be within margin.",
                "timestamp": "data.time at extraction; caller must refresh contacts and poses with mj_forward after any state change.",
            },
        }
        record.update(_body_fields(model, data, geom1, point, "1", mujoco, np))
        record.update(_body_fields(model, data, geom2, point, "2", mujoco, np))
        records.append(record)
    return records


def records_to_analysis(model, data, records, geom_regions, *, episode_id, step) -> list[dict]:
    """Conservatively adapt force-bearing rigid-geom contacts to CONTACT_FIELDS.

    geom_regions maps exact geom IDs or names to explicit dictionaries:
      robot geom: {"body_part": "shoulder", "side": "left", "sector": "unknown"}
      other geom: {"counterpart_class": "obstacle"}

    Missing counterpart mappings become ``unknown``. No robot endpoint means
    no analysis row (the raw record remains available). Two robot endpoints
    become separate self-contact observations, one per mapped body/side, with
    unique point IDs. Same-region ambiguity is rejected. Only native distance
    <= 0 enters this touch-only table; positive-distance margin contacts stay
    in the raw export. Geometry-only contacts cannot enter a force-bearing CSV.
    Eligibility, timing and opportunities remain unknown until annotated.
    """
    from .analyze import BODY_SIDES, CONTACT_FIELDS, COUNTERPART_CLASSES, SECTORS
    mujoco, np = _dependencies()
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("episode_id must be nonempty")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("step must be a nonnegative integer logging index")
    mappings = {}
    for identifier, region in geom_regions.items():
        if isinstance(identifier, str):
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, identifier)
            if geom_id < 0:
                raise ValueError(f"Mapped geom name is absent: {identifier}")
        elif isinstance(identifier, int) and not isinstance(identifier, bool) and 0 <= identifier < model.ngeom:
            geom_id = identifier
        else:
            raise ValueError(f"Invalid mapped geom ID: {identifier!r}")
        if geom_id in mappings and mappings[geom_id] != region:
            raise ValueError(f"Conflicting mappings for geom {geom_id}")
        if "body_part" in region or "side" in region:
            if (region.get("body_part"), region.get("side")) not in BODY_SIDES:
                raise ValueError(f"Invalid body/side mapping: {region}")
        if region.get("sector", "unknown") not in SECTORS:
            raise ValueError(f"Invalid sector mapping: {region}")
        if region.get("counterpart_class", "unknown") not in COUNTERPART_CLASSES:
            raise ValueError(f"Invalid counterpart mapping: {region}")
        mappings[geom_id] = region
    result = []
    seen = set()
    for record in records:
        if record["geometry_only"] or record["force6_contact"] is None:
            raise ValueError("Geometry-only records have no force; keep them in raw geometry output")
        if record["time_s"] != float(data.time):
            raise ValueError("Records and current data.time differ; do not combine states")
        if record["distance_m"] > 0:
            continue
        regions = [mappings.get(record[f"geom{index}_id"], {}) for index in (1, 2)]
        robot = ["body_part" in region for region in regions]
        if all(robot) and (regions[0]["body_part"], regions[0]["side"]) == (regions[1]["body_part"], regions[1]["side"]):
            raise ValueError("Both contact endpoints map to the same body region; disambiguate the model mapping")
        for endpoint, region in enumerate(regions, 1):
            if not robot[endpoint - 1]:
                continue
            coordinates = record[f"body{endpoint}_point_local_m"]
            if coordinates is None:
                raise ValueError("Mapped endpoint has no rigid-body point frame")
            force = float(record["force6_contact"][0])
            if not math.isfinite(force) or force < 0:
                raise ValueError("Native normal force must be finite and nonnegative for analysis")
            other = regions[2 - endpoint]
            point_id = f"contact-{record['contact_index']}-geom-{record[f'geom{endpoint}_id']}"
            if point_id in seen:
                raise ValueError("Duplicate native contact records")
            seen.add(point_id)
            row = dict(
                episode_id=episode_id, step=step, body_part=region["body_part"], side=region["side"],
                counterpart_class="self" if all(robot) else other.get("counterpart_class", "unknown"),
                point_id=point_id, local_x_m=coordinates[0], local_y_m=coordinates[1], local_z_m=coordinates[2],
                normal_force_n=force, sector=region.get("sector", "unknown"),
                eligible_navigation="unknown", on_time="unknown", opportunity_id="",
            )
            result.append({field: row[field] for field in CONTACT_FIELDS})
    return result
