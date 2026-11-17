"""Synchronized task video and localized current-contact areas on a gray 3D G1.

Yellow spheres are 10 mm-radius display footprints, not a physical sensor model.
They are attached at logged geom/body-local contact coordinates and follow the
exact saved articulated pose. Current mode has a trailing <=50 ms window; the
separate accumulated mode never includes future contacts.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import csv
from contextlib import ExitStack
import gzip
from html import escape
import json
import math
from pathlib import Path
import os

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .catalog import FAMILIES
from .f04_video import _font, _frame, _nearest, _sha256


TASK_WIDTH, BODY_WIDTH, HEIGHT, FOOTER = 720, 270, 540, 112


def is_support(record):
    if "is_support" in record:
        return bool(record["is_support"])
    if "support_contact" in record:
        return bool(record["support_contact"])
    return (record.get("contact_role") in ("support", "ground_support", "floor_support")
            or record.get("other_geom_name") == "world_floor")


def choose_contact_source(run_dir):
    for name in ("sensor_surface_contacts.jsonl.gz", "sensor_surface_contacts.jsonl", "task_contacts.jsonl.gz", "task_contacts.jsonl"):
        candidate = Path(run_dir) / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("No sensor_surface_contacts or task_contacts JSONL file exists")


class ContactTimeline:
    def __init__(self, records):
        self.records = sorted((row for row in records if float(row.get("normal_force_n", 0)) > 0
                               and float(row.get("distance_m", 0)) <= 0), key=lambda row: float(row["time_s"]))
        self.times = [float(row["time_s"]) for row in self.records]
        if not all(math.isfinite(value) for value in self.times):
            raise ValueError("Contact timestamps must be finite")

    def select(self, time_s, window_s=.05, mode="current", include_support=True):
        if mode not in ("current", "accumulated"):
            raise ValueError("mode must be current or accumulated")
        if not math.isfinite(window_s) or not 0 < window_s <= .05:
            raise ValueError("Current-contact display window must be >0 and <=50 ms")
        end = bisect_right(self.times, time_s)
        start = 0 if mode == "accumulated" else bisect_left(self.times, time_s - window_s)
        return [row for row in self.records[start:end] if include_support or not is_support(row)]


def contact_world_point(model, data, record):
    """Transform the logged local point with THIS frame's articulated transforms."""
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, record["geom_name"])
    if gid < 0:
        raise ValueError(f"Contact geom missing from exact recorded model: {record['geom_name']}")
    if "point_geom_local_m" in record:
        local = np.asarray(record["point_geom_local_m"], dtype=float)
        rotation, origin = data.geom_xmat[gid].reshape(3, 3), data.geom_xpos[gid]
        frame = "geom_local"
    elif "point_body_local_m" in record:
        local = np.asarray(record["point_body_local_m"], dtype=float)
        bid = int(model.geom_bodyid[gid])
        rotation, origin = data.xmat[bid].reshape(3, 3), data.xpos[bid]
        frame = "body_local"
    else:
        raise ValueError("Contact requires a recorded geom-local or body-local point")
    if local.shape != (3,) or not np.isfinite(local).all():
        raise ValueError("Contact-local coordinate must be a finite xyz vector")
    return origin + rotation @ local, frame


def unique_display_records(records, pitch_m=.005):
    """Merge repeated near-identical local samples; retain their latest evidence."""
    groups = {}
    for row in records:
        frame = "point_geom_local_m" if "point_geom_local_m" in row else "point_body_local_m"
        cell = tuple(np.floor(np.asarray(row[frame]) / pitch_m).astype(int))
        key = (row["geom_name"], frame, cell, is_support(row))
        groups[key] = row
    return list(groups.values())


def _restore(model, data, times, qpos, qvel, index):
    data.qpos[:] = qpos[index]
    data.qvel[:] = qvel[index]
    data.time = times[index]
    mujoco.mj_forward(model, data)


def _yaw(qpos):
    w, x, y, z = qpos[3:7]
    return math.atan2(2 * (w*z+x*y), 1-2*(y*y+z*z))


def _body_camera(data, qpos, rear=False):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [qpos[0], qpos[1], qpos[2] - .07]
    camera.distance = 2.15
    camera.azimuth = math.degrees(_yaw(qpos)) + (30 if rear else 210)
    camera.elevation = -8
    return camera


def _task_camera(qpos, cutaway=False):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    lo, hi = qpos[:, :2].min(axis=0), qpos[:, :2].max(axis=0)
    camera.lookat[:] = [*(.5*(lo+hi)), .75]
    camera.distance = max(4., 2.8 + .85 * float(np.linalg.norm(hi-lo)))
    camera.azimuth, camera.elevation = 325, -48 if cutaway else -24
    return camera


def _observer_cutaway(renderer, model, geom_ids):
    """Translucent observer walls only; no changes to model or contact physics."""
    for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in geom_ids:
            geom.rgba[3] = .16
            geom.transparent = 1
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False


def _render_body(renderer, model, data, camera, records, radius):
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[2] = 1
    renderer.update_scene(data, camera=camera, scene_option=options)
    scene = renderer.scene
    # Cosmetic changes are limited to this render scene; exact MJB is untouched.
    for geom in scene.geoms[:scene.ngeom]:
        geom.rgba[:] = [.48, .48, .48, 1]
        geom.matid = -1
        geom.specular = .2
        geom.shininess = .2
    for light in scene.lights[:scene.nlight]:
        light.ambient[:] = [.18, .18, .18]
        light.diffuse[:] = [.25, .25, .25]
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    # A render-only neutral backdrop keeps the anatomical surface legible even
    # when the recorded task model has no skybox. It is never added to MjModel.
    forward = np.asarray(scene.camera[0].forward, dtype=float)
    up = np.asarray(scene.camera[0].up, dtype=float)
    right = np.cross(forward, up)
    backdrop = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(backdrop, mujoco.mjtGeom.mjGEOM_BOX, np.array([5., 5., .001]),
                       np.asarray(camera.lookat)+1.5*forward,
                       np.column_stack((right, up, -forward)).reshape(-1),
                       np.array([.72, .76, .80, 1.], dtype=np.float32))
    backdrop.emission = .35; backdrop.specular = 0
    scene.ngeom += 1
    for record in records:
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Localized contact display exceeded renderer geometry capacity")
        point, _ = contact_world_point(model, data, record)
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, radius, radius]),
                           point, np.eye(3).reshape(-1), np.array([1., .95, 0., 1.], dtype=np.float32))
        geom.emission = .7
        geom.specular = 0
        scene.ngeom += 1
    return renderer.render().copy()


def _compose(task, front, rear, metrics, time_s, records, mode, window_s, include_support, support_available, radius, cutaway=False, head_rgb=None):
    width = TASK_WIDTH + 2*BODY_WIDTH
    result = Image.new("RGB", (width, HEIGHT + FOOTER), "#f6f8fa")
    for x, array in ((0, task), (TASK_WIDTH, front), (TASK_WIDTH+BODY_WIDTH, rear)):
        result.paste(Image.fromarray(array), (x, 0))
    draw = ImageDraw.Draw(result)
    if head_rgb is not None:
        x, y = 12, HEIGHT-143
        draw.rectangle((x-2, y-19, x+162, y+122), fill="#182d40")
        result.paste(Image.fromarray(head_rgb), (x, y))
        draw.text((x+2, y-16), "COVERED HEAD: actual RGB", fill="white", font=_font(10, True))
    draw.rectangle((0, 0, width, 28), fill="#182d40")
    task_title = "TASK | observer wall cutaway (display only)" if cutaway else "ACTUAL TASK | saved-state observer"
    draw.text((12, 4), task_title, fill="white", font=_font(18, True))
    draw.text((TASK_WIDTH+9, 5), "3D BODY | FRONT", fill="white", font=_font(17, True))
    draw.text((TASK_WIDTH+BODY_WIDTH+9, 5), "3D BODY | REAR", fill="white", font=_font(17, True))
    label = f"CURRENT: preceding {window_s*1000:g} ms" if mode == "current" else "ACCUMULATED: past contact evidence through this time"
    regions = sorted({f"{row.get('side', '')} {row.get('body_part', 'unknown')}".strip() for row in records})
    shown = ", ".join(regions) if regions else "none in this display window"
    tactile = metrics.get("tactile_enabled")
    channel = "tactile ON" if tactile is True else "tactile MASKED" if tactile is False else "recorded contact display"
    draw.text((12, HEIGHT+5), f"{metrics.get('run_id', 'recorded episode')} | {channel} | t={time_s:.3f} s | {label}", fill="#193447", font=_font(18, True))
    draw.text((12, HEIGHT+32), f"Yellow contact areas: {shown}", fill="#4b5360", font=_font(17))
    support = "including support/ground contacts" if include_support and support_available else "non-support only" if not include_support else "task-contact log only; ground contacts unavailable"
    draw.text((12, HEIGHT+57), f"{support} | exact articulated pose | {radius*1000:g} mm display-radius footprints, not physical sensor patches", fill="#4b5360", font=_font(16))
    outcome = metrics.get("termination_reason", "see original run metadata")
    draw.text((12, HEIGHT+82), f"Recorded outcome: {outcome}. Yellow shows measured contact even when planner input is masked; it is not a patch-utility score.", fill="#677281", font=_font(14))
    return np.asarray(result)


def _origin_qa(model, data, timeline, times, qpos, qvel, limit=400):
    rows = timeline.records
    if not rows:
        return {"sampled_records": 0, "maximum_origin_error_m": None, "local_frames": []}
    selection = np.unique(np.linspace(0, len(rows)-1, min(limit, len(rows))).astype(int))
    errors, frames = [], set()
    for selected in selection:
        row = rows[selected]
        reference = row.get("point_world_m", row.get("world_point_m"))
        if reference is None:
            continue
        index = _nearest(times, float(row["time_s"]))
        if abs(float(times[index]) - float(row["time_s"])) > .0011:
            raise ValueError("Origin QA contact does not align with a saved physics state")
        _restore(model, data, times, qpos, qvel, index)
        reconstructed, frame = contact_world_point(model, data, row)
        errors.append(float(np.linalg.norm(reconstructed - reference))); frames.add(frame)
    if errors and max(errors) > 1e-4:
        raise ValueError(f"Local-to-world contact reconstruction failed: maximum {max(errors)} m")
    return {"sampled_records": len(errors), "maximum_origin_error_m": max(errors) if errors else None,
            "local_frames": sorted(frames), "tolerance_m": 1e-4,
            "method": "Logged local contact point transformed at its original saved pose versus logged native world point"}


def render_episode(run, output, fps=25, *, include_support=True, mode="current", window_s=.05, patch_radius_m=.01):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing body-contact media output: {output}")
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(patch_radius_m) or patch_radius_m <= 0:
        raise ValueError("fps and display footprint radius must be positive")
    source = choose_contact_source(run)
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as handle:
        timeline = ContactTimeline(json.loads(line) for line in handle if line.strip())
    timeline.select(0, window_s, mode, include_support)
    support_available = source.name.startswith("sensor_surface_contacts")
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_binary_path(str(run / "model.mjb")); data = mujoco.MjData(model)
    with np.load(run / "trajectory.npz", allow_pickle=False) as trace:
        times, qpos, qvel = trace["time_s"].copy(), trace["qpos"].copy(), trace["qvel"].copy()
        if "terminal_time_s" in trace and float(trace["terminal_time_s"]) > times[-1]:
            times = np.append(times, float(trace["terminal_time_s"]))
            qpos = np.vstack((qpos, trace["terminal_qpos"])); qvel = np.vstack((qvel, trace["terminal_qvel"]))
    if qpos.shape != (len(times), model.nq) or qvel.shape != (len(times), model.nv) or np.any(np.diff(times) <= 0):
        raise ValueError("Saved trajectory does not match the exact model")
    origin_qa = _origin_qa(model, data, timeline, times, qpos, qvel)
    requested = list(np.arange(float(times[0]), float(times[-1]), 1/fps)) + [float(times[-1])]
    indices = [_nearest(times, time) for time in requested]
    eligible = [row for row in timeline.records if include_support or not is_support(row)]
    first_index = _nearest(times, eligible[0]["time_s"]) if eligible else len(times)-1
    non_support = [row for row in timeline.records if not is_support(row)]
    non_support_index = _nearest(times, non_support[0]["time_s"]) if non_support else None
    frame_numbers = {}
    for frame, index in enumerate(indices):
        frame_numbers.setdefault(index, []).append(frame)
    enclosed_room = any("room_" in model.geom(i).name and "wall" in model.geom(i).name for i in range(model.ngeom))
    cutaway_ids = {i for i in range(model.ngeom) if enclosed_room and model.geom(i).name.startswith("scene__obstacle__")
                   and any(word in model.geom(i).name for word in ("wall", "jamb", "lintel"))}
    camera = _task_camera(qpos, bool(cutaway_ids))
    options = mujoco.MjvOption(); options.geomgroup[:] = 1; options.geomgroup[3] = 0
    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    cover_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "occlusion__camera_cover")
    verify_cover = head_id >= 0 and cover_id >= 0
    obstacle_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith("scene__obstacle__")]
    output.mkdir(parents=True)
    (output / "executed_contact_body_media.py").write_bytes(Path(__file__).read_bytes())
    writer = cv2.VideoWriter(str(output / "contact_body.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (TASK_WIDTH+2*BODY_WIDTH, HEIGHT+FOOTER))
    if not writer.isOpened():
        raise RuntimeError("Could not create body-contact video")
    rows = []
    try:
        with mujoco.Renderer(model, width=TASK_WIDTH, height=HEIGHT) as observer, mujoco.Renderer(model, width=BODY_WIDTH, height=HEIGHT, max_geom=12000) as body, ExitStack() as contexts:
            head_renderer = contexts.enter_context(mujoco.Renderer(model, width=160, height=120)) if verify_cover else None
            still_indices = [first_index] + ([non_support_index] if non_support_index is not None else [])
            for index in sorted(set(indices + still_indices)):
                time_s = float(times[index]); _restore(model, data, times, qpos, qvel, index)
                selected = timeline.select(time_s, window_s, mode, include_support)
                displayed = unique_display_records(selected)
                observer.update_scene(data, camera=camera, scene_option=options)
                if cutaway_ids: _observer_cutaway(observer, model, cutaway_ids)
                task = observer.render().copy()
                front = _render_body(body, model, data, _body_camera(data, qpos[index]), displayed, patch_radius_m)
                rear = _render_body(body, model, data, _body_camera(data, qpos[index], rear=True), displayed, patch_radius_m)
                head_rgb, head_obstacle_pixels, head_cover_pixels = None, None, None
                if head_renderer is not None:
                    head_rgb = _frame(head_renderer, data, head_id, options)
                    segmentation = _frame(head_renderer, data, head_id, options, "segmentation")
                    is_geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                    head_obstacle_pixels = int(np.count_nonzero(is_geom & np.isin(segmentation[..., 0], obstacle_ids)))
                    head_cover_pixels = int(np.count_nonzero(is_geom & (segmentation[..., 0] == cover_id)))
                    if head_obstacle_pixels or head_cover_pixels != 160*120:
                        Image.fromarray(head_rgb).save(output / "camera_failure.png")
                        raise ValueError(f"Actual trajectory head-cover QA failed at {time_s}: obstacle pixels={head_obstacle_pixels}, cover pixels={head_cover_pixels}")
                rgb = _compose(task, front, rear, metrics, time_s, displayed, mode, window_s, include_support, support_available, patch_radius_m, bool(cutaway_ids), head_rgb)
                if index == first_index:
                    Image.fromarray(rgb).save(output / "first_contact.png")
                if index == non_support_index:
                    Image.fromarray(rgb).save(output / "first_non_support_contact.png")
                if index == len(times)-1:
                    Image.fromarray(rgb).save(output / "final_state.png")
                for frame_number in frame_numbers.get(index, []):
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    rows.append({"frame": frame_number, "source_time_s": time_s, "trajectory_index": index,
                                 "contact_records_in_window": len(selected), "localized_display_footprints": len(displayed),
                                 "support_footprints": sum(is_support(row) for row in displayed),
                                 "head_obstacle_pixels": head_obstacle_pixels, "head_cover_pixels": head_cover_pixels,
                                 "oldest_contact_time_s": min((row["time_s"] for row in displayed), default=None),
                                 "newest_contact_time_s": max((row["time_s"] for row in displayed), default=None),
                                 "body_regions": ";".join(sorted({f"{row.get('body_part')}/{row.get('side')}" for row in displayed}))})
    except Exception as error:
        (output / "render_status.json").write_text(json.dumps({"status": "failed", "final_deliverable": False, "error": str(error)}, indent=2)+"\n")
        raise
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(output / "contact_body.mp4")); decoded = 0
    while capture.read()[0]: decoded += 1
    capture.release()
    if decoded != len(indices): raise RuntimeError("Body-contact video failed full decoding/frame-count verification")
    with (output / "frame_contacts.csv").open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=list(rows[0])); csv_writer.writeheader(); csv_writer.writerows(rows)
    report = {"run_id": metrics.get("run_id", run.name), "source_run": str(run), "group_id": metrics.get("group_id", metrics.get("family_id")),
              "video": {"file": "contact_body.mp4", "frames": decoded, "fps": fps, "width": TASK_WIDTH+2*BODY_WIDTH, "height": HEIGHT+FOOTER},
              "contact_source": source.name, "include_support": include_support, "support_inclusive_log_available": support_available,
              "mode": mode, "current_window_s": window_s, "display_footprint_radius_m": patch_radius_m,
              "recorded_outcome": {"tactile_enabled": metrics.get("tactile_enabled"), "completed": metrics.get("completed"), "termination_reason": metrics.get("termination_reason")},
              "display_geometry": "yellow spheres at measured local contact coordinates; visualization footprints, not physical sensor patches or pressure magnitudes",
              "first_still_source_time_s": float(times[first_index]), "first_still_fallback": "terminal saved state when no eligible contact",
              "first_non_support_still_time_s": float(times[non_support_index]) if non_support_index is not None else None,
              "origin_reconstruction_qa": origin_qa, "coordinate_projection": "Geom-local point preferred, else body-local; transformed with current saved articulated pose, no world-fixed decal",
              "robot_views": "Gray visual G1 meshes only, scene hidden; heading-relative front/rear views use same exact saved joint pose",
              "robot_view_backdrop": "Neutral render-only billboard; no geometry or physics added to recorded model",
              "head_camera_qa": {"available": verify_cover, "all_rendered_frames_fully_covered": True if verify_cover else None,
                                 "image_width": 160, "image_height": 120, "obstacle_pixels_per_frame": 0 if verify_cover else None,
                                 "scope": "Actual saved states sampled at video rate plus exact contact stills; not every physics step. No software image blackout."},
              "observer_cutaway": {"enabled": bool(cutaway_ids), "method": "Observer render-scene wall/jamb/lintel alpha=0.16; shadows disabled; exact model/physics unchanged",
                                   "geom_names": [model.geom(gid).name for gid in sorted(cutaway_ids)], "robot_map_or_sensor_inputs_modified": False},
              "temporal_semantics": "No future records. Current mode uses trailing <=50ms evidence; accumulated mode is labeled separately. Video sampling can miss very brief contacts between frames.",
              "replay": "Restore saved qpos/qvel; mj_forward only, no control or physics rerun",
              "limitations": ["Native collision proxy and visual shell can differ", "Display footprint is not measured physical patch area", "Visible contacts may be occluded by the robot in either body view", "Contact rate/area is not a demonstrated navigation benefit"],
              "source_sha256": {path.name: _sha256(path) for path in (source, run/"model.mjb", run/"trajectory.npz", run/"metrics.json")},
              "renderer_sha256": _sha256(output / "executed_contact_body_media.py")}
    (output / "media_qa.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    (output / "render_status.json").write_text(json.dumps({"status": "complete", "final_deliverable": True, "fully_decoded_frames": decoded}, indent=2)+"\n")
    return report


def write_group_index(output_dir, examples, *, family_names=None):
    """Verified examples per executed family; unexecuted families stay explicit."""
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=False)
    unknown = set(examples) - {family["family_id"] for family in FAMILIES}
    if unknown: raise ValueError(f"Unknown group IDs: {sorted(unknown)}")
    manifest, blocks = [], []
    for family in FAMILIES:
        fid = family["family_id"]
        name = (family_names or {}).get(fid, family["family_name"])
        if fid not in examples:
            manifest.append({"family_id": fid, "status": "no_verified_example_provided", "video": None})
            blocks.append(f"<section><h2>{fid}: {escape(name)}</h2><p>No verified executed example supplied. No simulated result video is fabricated for this group.</p></section>")
            continue
        folders = examples[fid] if isinstance(examples[fid], (list, tuple)) else [examples[fid]]
        group_examples = []
        block = [f"<section><h2>{fid}: {escape(name)}</h2>"]
        for example in folders:
            folder = Path(example).resolve(); qa = json.loads((folder/"media_qa.json").read_text()); status = json.loads((folder/"render_status.json").read_text())
            if not status.get("final_deliverable"): raise ValueError("Cannot index a failed/incomplete example")
            if qa.get("group_id") is not None and qa["group_id"] != fid:
                raise ValueError("Example metadata belongs to a different task group")
            relative = Path(os.path.relpath(folder, output)).as_posix()
            poster = "first_non_support_contact.png" if (folder/"first_non_support_contact.png").is_file() else "first_contact.png"
            if not (folder/"contact_body.mp4").is_file() or not (folder/poster).is_file():
                raise FileNotFoundError("Verified example is missing its video or poster")
            outcome = qa.get("recorded_outcome", {})
            description = "Tactile enabled" if outcome.get("tactile_enabled") is True else "Tactile input masked" if outcome.get("tactile_enabled") is False else "Recorded example"
            if outcome.get("termination_reason"):
                description += " · " + outcome["termination_reason"]
            group_examples.append({"run_id": qa["run_id"], "source_run": qa["source_run"], "video": f"{relative}/contact_body.mp4", "recorded_outcome": outcome})
            block.append(f"<h3>{escape(qa['run_id'])}</h3><p>{escape(description)}</p><video controls preload='metadata' poster='{escape(relative)}/{poster}' src='{escape(relative)}/contact_body.mp4'></video><p><a href='{escape(relative)}/media_qa.json'>Coordinate/time provenance</a> · <a href='{escape(relative)}/frame_contacts.csv'>Per-frame contacts</a></p>")
        block.append("</section>"); blocks.append("\n".join(block))
        manifest.append({"family_id": fid, "status": "verified_recorded_examples", "examples": group_examples})
    page = "<!doctype html><html lang='en'><meta charset='utf-8'><title>Group contact-body videos</title><style>body{max-width:1260px;margin:30px auto;padding:0 20px;font:17px/1.5 system-ui;color:#20384b;background:#f3f6f9}section{background:white;padding:18px;margin:18px 0;border:1px solid #d8e0e7}video{width:100%}</style><h1>Recorded task and synchronized 3D contact areas</h1><p>Yellow shows localized recorded contact evidence in the labeled time window. Display footprints are not calibrated sensor patches. Gray body views share the actual articulated pose. Each video is an illustrative recorded episode, not a typical-outcome claim or a group completion-rate estimate.</p>" + "\n".join(blocks) + "</html>"
    (output/"index.html").write_text(page, encoding="utf-8"); (output/"groups.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25); parser.add_argument("--exclude-support", action="store_true")
    parser.add_argument("--mode", choices=("current", "accumulated"), default="current")
    parser.add_argument("--window-ms", type=float, default=50)
    args = parser.parse_args(); result = render_episode(args.run, args.output, args.fps, include_support=not args.exclude_support, mode=args.mode, window_s=args.window_ms/1000)
    print(json.dumps({"run_id": result["run_id"], "frames": result["video"]["frames"]}))


if __name__ == "__main__": main()
