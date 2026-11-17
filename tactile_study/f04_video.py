"""Render synchronized F04 cameras from saved states, without rerunning physics.

The named head camera is a virtual camera, not calibrated real G1 optics. Seeing
one target-jamb pixel does not establish visibility of the eventual contact point
or that a navigation policy recognized the obstacle.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 480, 360
TARGET_JAMB = "scene__obstacle__target_jamb"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int, bold: bool = False):
    windows = Path("C:/Windows/Fonts")
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(str(windows / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def _nearest(times: np.ndarray, requested: float) -> int:
    right = min(int(np.searchsorted(times, requested)), len(times) - 1)
    left = max(0, right - 1)
    return left if abs(times[left] - requested) <= abs(times[right] - requested) else right


def _set_state(model, data, times, qpos, qvel, index: int):
    data.qpos[:] = qpos[index]
    data.qvel[:] = qvel[index]
    data.time = times[index]
    # Kinematics and rendering are reconstructed; no mj_step or control is run.
    mujoco.mj_forward(model, data)


def _external_camera(qpos, door_x: float, side: str = "right"):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    xmin, xmax = min(float(qpos[:, 0].min()), door_x), max(float(qpos[:, 0].max()), door_x)
    ymin, ymax = min(float(qpos[:, 1].min()), -0.35), max(float(qpos[:, 1].max()), 0.35)
    camera.lookat[:] = [(xmin + xmax) / 2, (ymin + ymax) / 2, 0.78]
    camera.distance = max(3.2, 2.5 + 0.75 * (xmax - xmin), 2.5 + ymax - ymin)
    # View from the approached side so the robot does not hide the near-side hand.
    camera.azimuth = 325.0 if side == "left" else 35.0
    camera.elevation = -18.0
    return camera


def _frame(renderer, data, camera, options, mode: str = "rgb"):
    renderer.disable_depth_rendering()
    renderer.disable_segmentation_rendering()
    if mode == "depth":
        renderer.enable_depth_rendering()
    elif mode == "segmentation":
        renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=camera, scene_option=options)
    return renderer.render().copy()


def _visible_pixels(segmentation: np.ndarray, target_id: int) -> int:
    return int(np.count_nonzero((segmentation[..., 0] == target_id) &
                               (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))))


def _mark_recorded_contact(external, renderer, metrics, time_s):
    """Project the logged world point; this is an annotation, not new geometry."""
    first = metrics.get("first_external_contact")
    if not first or "world_point_m" not in first or not 0 <= time_s - float(first["time_s"]) <= 0.20:
        return external
    cameras = renderer.scene.camera
    position = (cameras[0].pos + cameras[1].pos) / 2
    forward = np.asarray(cameras[0].forward)
    up = np.asarray(cameras[0].up)
    right = np.cross(forward, up)
    delta = np.asarray(first["world_point_m"]) - position
    distance = float(delta @ forward)
    if distance <= 0:
        return external
    half_height = (cameras[0].frustum_top - cameras[0].frustum_bottom) / 2
    half_width = half_height * WIDTH / HEIGHT
    scale = cameras[0].frustum_near / distance
    u = WIDTH / 2 * (1 + float(delta @ right) * scale / half_width)
    v = HEIGHT / 2 * (1 - float(delta @ up) * scale / half_height)
    if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
        return external
    picture = Image.fromarray(external)
    draw = ImageDraw.Draw(picture)
    draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=(255, 210, 40), outline=(170, 25, 20), width=2)
    label_x, label_y = min(WIDTH - 160, u + 20), max(34, v - 40)
    draw.line((u + 4, v - 4, label_x, label_y + 16), fill=(255, 210, 40), width=2)
    text = f"logged {first.get('side', '')} {first['body_part']}"
    draw.rectangle((label_x - 3, label_y - 1, label_x + 150, label_y + 21), fill=(20, 34, 47))
    draw.text((label_x, label_y), text, fill=(255, 230, 100), font=_font(15, True))
    return np.asarray(picture)


def _compose(external, head, metrics: dict, time_s: float, target_pixels: int):
    canvas = Image.new("RGB", (WIDTH * 2, HEIGHT + 100), (248, 250, 252))
    canvas.paste(Image.fromarray(external), (0, 0))
    canvas.paste(Image.fromarray(head), (WIDTH, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, WIDTH * 2, 26), fill=(20, 34, 47))
    draw.text((12, 3), "EXTERNAL | saved-state replay", fill="white", font=_font(17, True))
    draw.text((WIDTH + 12, 3), "HEAD | virtual camera", fill="white", font=_font(17, True))
    first = metrics.get("first_external_contact")
    deadline = metrics.get("deadline_s")
    first_text = "no external contact recorded"
    if first:
        first_text = f"{first.get('side', '')} {first['body_part']} at {float(first['time_s']):.3f} s"
    deadline_text = "not reached" if deadline is None else f"{float(deadline):.3f} s"
    condition = str(metrics.get("condition", "unknown"))
    title = f"{metrics.get('run_id', '')} | {condition} | t = {time_s:.3f} s"
    draw.text((12, HEIGHT + 5), title, fill=(20, 34, 47), font=_font(19, True))
    occurred = bool(first and time_s >= float(first["time_s"]))
    color = (185, 48, 35) if occurred else (45, 63, 78)
    if first and 0 <= time_s - float(first["time_s"]) <= 0.20:
        draw.rectangle((1, 27, WIDTH * 2 - 2, HEIGHT - 2), outline=(225, 64, 40), width=5)
        draw.rectangle((WIDTH - 84, 32, WIDTH + 84, 61), fill=(185, 48, 35))
        draw.text((WIDTH - 70, 36), "FIRST TOUCH", fill="white", font=_font(19, True))
    draw.text((12, HEIGHT + 31), f"First touch: {first_text} | torso plane: {deadline_text}", fill=color, font=_font(17))
    status = "COMPLETED" if metrics.get("completed") else "FALL" if metrics.get("fall") else "NOT COMPLETED"
    draw.text((12, HEIGHT + 55), f"Recorded outcome: {status} | target-jamb pixels: {target_pixels}", fill=(45, 63, 78), font=_font(17))
    draw.text((12, HEIGHT + 78), "GEOM VISIBILITY PROXY: any jamb pixels; not exact touch-point visibility or recognition.", fill=(80, 91, 100), font=_font(15))
    return np.asarray(canvas)


def render_episode(run_dir, output_dir, fps: float = 25, max_duration: float | None = None) -> dict:
    """Render one recorded episode; refuse an existing output directory.

    Each requested video frame uses the nearest original saved state, with actual
    source time in captions and CSV. Depth is optical-axis metric depth from the
    MuJoCo renderer. Segmentation channels are (object ID, object type).
    """
    run_dir, output_dir = Path(run_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing video output: {output_dir}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if max_duration is not None and (not math.isfinite(max_duration) or max_duration <= 0):
        raise ValueError("max_duration must be finite and positive")
    metrics_path, states_path, model_path = (run_dir / name for name in ("metrics.json", "trajectory.npz", "model.mjb"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    with np.load(states_path, allow_pickle=False) as states:
        times = np.asarray(states["time_s"], dtype=float)
        qpos, qvel = states["qpos"].copy(), states["qvel"].copy()
    if times.ndim != 1 or not len(times) or qpos.shape != (len(times), model.nq) or qvel.shape != (len(times), model.nv):
        raise ValueError("Trajectory time/qpos/qvel shapes do not match the exact recorded model")
    if not all(np.isfinite(array).all() for array in (times, qpos, qvel)) or np.any(np.diff(times) <= 0):
        raise ValueError("Trajectory must be finite and have strictly increasing timestamps")
    head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TARGET_JAMB)
    if head_id < 0 or target_id < 0:
        raise ValueError("Recorded model must include head_camera and the named target_jamb geom")
    end_time = float(times[-1]) if max_duration is None else min(float(times[-1]), float(times[0]) + max_duration)
    requested_frames = np.arange(float(times[0]), end_time + 1e-9, 1 / fps)
    frame_indices = [_nearest(times, value) for value in requested_frames]
    first = metrics.get("first_external_contact")
    first_time = float(first["time_s"]) if first else None
    deadline = metrics.get("deadline_s")
    deadline = float(deadline) if deadline is not None else None
    event_time = first_time if first_time is not None else deadline if deadline is not None else float(times[-1])
    event_kind = "first_external_contact" if first_time is not None else "torso_deadline" if deadline is not None else "last_recorded_state"
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1
    options.geomgroup[3] = 0
    external_camera = _external_camera(qpos, float(metrics["door_plane_x_m"]), metrics.get("side", "right"))
    output_dir.mkdir(parents=True)
    keyframe_dir = output_dir / "keyframes"
    keyframe_dir.mkdir()
    video_path = output_dir / "synchronized.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH * 2, HEIGHT + 100))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not initialize the mp4v video writer")
    visibility = []
    samples = []
    sample_rgb, sample_depth, sample_segmentation = [], [], []
    sample_positions, sample_rotations = [], []
    try:
        with mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
            for frame_number, (requested, index) in enumerate(zip(requested_frames, frame_indices)):
                _set_state(model, data, times, qpos, qvel, index)
                external = _frame(renderer, data, external_camera, options)
                external = _mark_recorded_contact(external, renderer, metrics, float(times[index]))
                head = _frame(renderer, data, head_id, options)
                segmentation = _frame(renderer, data, head_id, options, "segmentation")
                count = _visible_pixels(segmentation, target_id)
                source_time = float(times[index])
                precontact = first_time is None or source_time < first_time
                predeadline = source_time < deadline if deadline is not None else bool(qpos[index, 0] <= float(metrics["door_plane_x_m"]))
                visibility.append({"frame": frame_number, "requested_time_s": float(requested), "source_time_s": source_time,
                                   "trajectory_index": index, "target_jamb_visible_pixels": count,
                                   "before_first_external_contact": precontact, "approaching_before_torso_plane": predeadline})
                rgb = _compose(external, head, metrics, source_time, count)
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            event_index = _nearest(times, event_time)
            _set_state(model, data, times, qpos, qvel, event_index)
            external = _frame(renderer, data, external_camera, options)
            external = _mark_recorded_contact(external, renderer, metrics, float(times[event_index]))
            head = _frame(renderer, data, head_id, options)
            seg = _frame(renderer, data, head_id, options, "segmentation")
            Image.fromarray(_compose(external, head, metrics, float(times[event_index]), _visible_pixels(seg, target_id))).save(output_dir / "first_event.png")
            for offset in (-0.4, -0.1, 0.1):
                requested = event_time + offset
                index = _nearest(times, requested)
                _set_state(model, data, times, qpos, qvel, index)
                external = _frame(renderer, data, external_camera, options)
                external = _mark_recorded_contact(external, renderer, metrics, float(times[index]))
                head = _frame(renderer, data, head_id, options)
                depth = _frame(renderer, data, head_id, options, "depth")
                segmentation = _frame(renderer, data, head_id, options, "segmentation")
                count = _visible_pixels(segmentation, target_id)
                suffix = f"{int(round(offset * 1000)):+d}ms"
                Image.fromarray(_compose(external, head, metrics, float(times[index]), count)).save(keyframe_dir / f"event_{suffix}.png")
                samples.append({"requested_event_offset_s": offset, "requested_time_s": requested, "source_time_s": float(times[index]),
                                "trajectory_index": index, "clipped_to_recording": bool(requested < times[0] or requested > times[-1]),
                                "target_jamb_visible_pixels": count})
                sample_rgb.append(head)
                sample_depth.append(depth)
                sample_segmentation.append(segmentation)
                sample_positions.append(data.cam_xpos[head_id].copy())
                sample_rotations.append(data.cam_xmat[head_id].reshape(3, 3).copy())
    finally:
        writer.release()
    # A readable first frame and exact count verify that encoding produced a video.
    capture = cv2.VideoCapture(str(video_path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    decodable, _ = capture.read()
    capture.release()
    if not decodable or frame_count != len(frame_indices):
        raise RuntimeError(f"Video verification failed: readable={decodable}, frames={frame_count}/{len(frame_indices)}")
    np.savez_compressed(output_dir / "head_camera_samples.npz",
                        time_s=np.array([row["source_time_s"] for row in samples]),
                        requested_offset_s=np.array([row["requested_event_offset_s"] for row in samples]),
                        rgb=np.stack(sample_rgb), depth_m=np.stack(sample_depth), object_segmentation=np.stack(sample_segmentation),
                        camera_world_position_m=np.stack(sample_positions), camera_world_rotation=np.stack(sample_rotations))
    with (output_dir / "target_jamb_visibility.csv").open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=list(visibility[0]))
        csv_writer.writeheader()
        csv_writer.writerows(visibility)
    seen = [row for row in visibility if row["target_jamb_visible_pixels"] > 0]
    seen_before = [row for row in seen if row["before_first_external_contact"] and row["approaching_before_torso_plane"]]
    fovy = float(model.cam_fovy[head_id])
    focal = HEIGHT / (2 * math.tan(math.radians(fovy) / 2))
    parent_id = int(model.cam_bodyid[head_id])
    report = {
        "run_id": metrics.get("run_id"), "rendering_method": "Saved-state replay: qpos/qvel and time restored; mj_forward only; no physics stepping",
        "mujoco_version": mujoco.__version__, "opencv_version": cv2.__version__, "source_run": str(run_dir),
        "source_sha256": {name: _sha256(run_dir / name) for name in ("model.mjb", "trajectory.npz", "metrics.json")},
        "renderer_sha256": _sha256(Path(__file__)),
        "video": {"file": video_path.name, "codec": "mp4v", "fps": fps, "frames": frame_count, "width": WIDTH * 2, "height": HEIGHT + 100,
                  "first_source_time_s": float(times[frame_indices[0]]), "last_source_time_s": float(times[frame_indices[-1]]),
                  "saved_state_sampling": "nearest sample, no pose interpolation", "video_truncated": bool(end_time < times[-1]),
                  "maximum_sample_time_error_s": max(abs(float(times[index]) - requested) for index, requested in zip(frame_indices, requested_frames))},
        "event": {"kind": event_kind, "time_s": event_time, "first_external_contact": first, "torso_deadline_s": deadline, "samples": samples},
        "head_camera": {"name": "head_camera", "model_camera_id": head_id, "image_width": WIDTH, "image_height": HEIGHT,
                        "vertical_fov_degrees": fovy, "pinhole_K_pixel_center_convention": [[focal, 0, (WIDTH - 1) / 2], [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]],
                        "parent_body": model.body(parent_id).name, "parent_relative_position_m": model.cam_pos[head_id].tolist(),
                        "parent_relative_quaternion_wxyz": model.cam_quat[head_id].tolist(), "optical_axes": "camera +X right, +Y up, viewing direction -Z",
                        "near_clip_m": float(model.vis.map.znear * model.stat.extent), "far_clip_m": float(model.vis.map.zfar * model.stat.extent),
                        "depth_definition": "MuJoCo metric optical-axis depth; background reaches far clip", "segmentation_channels": ["MuJoCo object ID", "MuJoCo object type"],
                        "segmentation_background": [-1, -1], "geom_object_type": int(mujoco.mjtObj.mjOBJ_GEOM),
                        "real_hardware_calibration": "unknown; this virtual camera is not a calibrated real G1 camera"},
        "visibility_proxy": {"label": "GEOM VISIBILITY PROXY", "target_geom": TARGET_JAMB, "target_geom_id": target_id,
                             "criterion": "at least one target geom pixel in head-camera segmentation at sampled video frame",
                             "first_visible_frame": seen[0] if seen else None, "first_precontact_approaching_visible_frame": seen_before[0] if seen_before else None,
                             "ever_seen_before_contact_while_approaching": bool(seen_before),
                             "lead_before_contact_s": first_time - seen_before[0]["source_time_s"] if first_time is not None and seen_before else None,
                             "limitation": "Whole-jamb visibility does not establish visibility of the exact eventual contact surface, perception recognition, or decision usefulness. Unsampled instants are unknown."},
        "external_camera": {"lookat": external_camera.lookat.tolist(), "distance": float(external_camera.distance), "azimuth": float(external_camera.azimuth), "elevation": float(external_camera.elevation)},
        "contact_marker": "If available, logged first-touch world_point_m is projected as a yellow annotation for 0.20 s after first touch; no marker geometry is added to camera RGB/depth/segmentation.",
        "visible_geom_groups": [0, 1, 2, 4, 5], "hidden_geom_groups": [3],
        "artifacts": ["synchronized.mp4", "first_event.png", "head_camera_samples.npz", "target_jamb_visibility.csv", "keyframes/event_-400ms.png", "keyframes/event_-100ms.png", "keyframes/event_+100ms.png"],
    }
    (output_dir / "camera_qa.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def render_event_preview(run_dir, destination) -> dict:
    """Save one measured event frame, without encoding a full episode video."""
    run_dir, destination = Path(run_dir).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing event preview: {destination}")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_binary_path(str(run_dir / "model.mjb"))
    data = mujoco.MjData(model)
    with np.load(run_dir / "trajectory.npz", allow_pickle=False) as states:
        times, qpos, qvel = states["time_s"], states["qpos"], states["qvel"]
        first, deadline = metrics.get("first_external_contact"), metrics.get("deadline_s")
        event_time = float(first["time_s"]) if first else float(deadline) if deadline is not None else float(times[-1])
        index = _nearest(times, event_time)
        _set_state(model, data, times, qpos, qvel, index)
        camera = _external_camera(qpos, float(metrics["door_plane_x_m"]), metrics.get("side", "right"))
        options = mujoco.MjvOption()
        options.geomgroup[:] = 1
        options.geomgroup[3] = 0
        head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TARGET_JAMB)
        if head_id < 0 or target_id < 0:
            raise ValueError("Preview requires head_camera and target_jamb in recorded model")
        with mujoco.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
            external = _frame(renderer, data, camera, options)
            external = _mark_recorded_contact(external, renderer, metrics, float(times[index]))
            head = _frame(renderer, data, head_id, options)
            segmentation = _frame(renderer, data, head_id, options, "segmentation")
            visible = _visible_pixels(segmentation, target_id)
            rgb = _compose(external, head, metrics, float(times[index]), visible)
        source_time = float(times[index])
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(destination)
    return {"run_id": metrics["run_id"], "image": destination.name,
            "event_kind": "first_external_contact" if first else "torso_deadline" if deadline is not None else "last_recorded_state",
            "event_time_s": event_time, "source_time_s": source_time, "first_external_contact": first,
            "completed": metrics.get("completed"), "fall": metrics.get("fall"),
            "source_sha256": {name: _sha256(run_dir / name) for name in ("model.mjb", "trajectory.npz", "metrics.json")},
            "image_sha256": _sha256(destination)}


def render_collection(run_root, output_dir, video_runs: list[str], fps: float = 25) -> dict:
    """Create a measured event gallery and selected synchronized video episodes."""
    run_root, output_dir = Path(run_root).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing media collection: {output_dir}")
    runs = sorted(path for path in run_root.iterdir() if (path / "metrics.json").is_file())
    if not runs:
        raise ValueError("No recorded episodes found")
    available = {path.name for path in runs}
    if any(name not in available for name in video_runs):
        raise ValueError("Every requested video run must exist in the source run directory")
    output_dir.mkdir(parents=True)
    video_reports = []
    for name in video_runs:
        report = render_episode(run_root / name, output_dir / name, fps=fps)
        video_reports.append(report)
        print(f"Rendered video: {name}", flush=True)
    previews = [render_event_preview(run, output_dir / "first_events" / f"{run.name}.png") for run in runs]
    tile_width, tile_height, columns = 640, 307, 3
    sheet = Image.new("RGB", (tile_width * columns, tile_height * math.ceil(len(previews) / columns)), "white")
    for number, preview in enumerate(previews):
        with Image.open(output_dir / "first_events" / preview["image"]) as frame:
            sheet.paste(frame.resize((tile_width, tile_height), Image.Resampling.LANCZOS),
                        ((number % columns) * tile_width, (number // columns) * tile_height))
    sheet.save(output_dir / "all_first_events.png")
    report = {"source_run_root": str(run_root), "renderer_sha256": _sha256(Path(__file__)),
              "rendering_method": "Actual recorded dynamic-task states, replayed without physics stepping",
              "full_video_runs": video_runs, "event_previews": previews,
              "limitations": ["Virtual head camera is not calibrated to real hardware",
                              "Any visible jamb pixels do not establish exact touch-point visibility or recognition",
                              "A frame showing no jamb at contact does not establish that it was unseen earlier",
                              "Zero-contact runs are shown at the torso deadline; these are not contact events",
                              "No shoulder hotspot is inferred from hand contact"]}
    (output_dir / "media_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    html = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>F04 recorded trial media</title>",
            "<style>body{font:17px/1.5 system-ui,sans-serif;max-width:1120px;margin:32px auto;padding:0 20px;color:#172a3b;background:#f5f7fa}figure{margin:24px 0;padding:16px;background:white;border:1px solid #dae1e7;border-radius:8px}video,img{max-width:100%;height:auto}h1,h2{line-height:1.2}a{color:#155999}.note{border-left:4px solid #ce8f24;padding:10px 16px;background:#fff7e9}table{border-collapse:collapse;width:100%;background:white}th,td{padding:8px;text-align:left;border-bottom:1px solid #dae1e7}</style>",
            "<h1>F04 recorded doorway trials</h1><p>Synchronized external and virtual head views from saved simulation states. The video annotations use recorded contact times and points; no physics is rerun for rendering.</p>",
            "<p class='note'>The head camera is virtual and uncalibrated. Jamb visibility means at least one pixel of the whole jamb, not the exact touched surface or successful visual recognition. Inspect earlier frames: absence at contact does not mean the obstacle was previously unseen.</p>",
            "<h2>Three representative videos</h2>"]
    for video in video_reports:
        name = video["run_id"]
        visible = video["visibility_proxy"]["first_precontact_approaching_visible_frame"]
        visibility_text = f"Target jamb visible while approaching from {visible['source_time_s']:.3f} s." if visible else "No target jamb pixels in sampled approach frames."
        html += [f"<figure><h3>{escape(name)}</h3><video controls preload='metadata' poster='{escape(name)}/first_event.png' src='{escape(name)}/synchronized.mp4'></video>",
                 f"<figcaption>{escape(visibility_text)} <a href='{escape(name)}/camera_qa.json'>Camera and visibility metadata</a> · <a href='{escape(name)}/target_jamb_visibility.csv'>Frame visibility CSV</a> · <a href='{escape(name)}/head_camera_samples.npz'>RGB/depth/segmentation samples</a></figcaption></figure>"]
    html += ["<h2>All recorded trials</h2><p>Each contact trial is shown at first external touch. Zero-contact trials are shown at the torso crossing deadline. Yellow markers identify the projected logged contact point.</p>",
             "<a href='all_first_events.png'><img alt='All twelve recorded first-contact or no-contact deadline frames' src='all_first_events.png'></a>",
             "<table><thead><tr><th>Run</th><th>Frame meaning</th><th>First touch</th><th>Recorded outcome</th></tr></thead><tbody>"]
    for row in previews:
        first = row["first_external_contact"]
        touch = f"{first.get('side', '')} {first['body_part']}, {first['time_s']:.3f} s" if first else "none"
        outcome = "completed" if row["completed"] else "fall" if row["fall"] else "not completed"
        html.append(f"<tr><td><a href='first_events/{escape(row['image'])}'>{escape(row['run_id'])}</a></td><td>{escape(row['event_kind'])}</td><td>{escape(touch)}</td><td>{outcome}</td></tr>")
    html += ["</tbody></table><p><a href='media_manifest.json'>Measured preview provenance and source hashes</a>. No shoulder heatmap is inferred from these hand-contact frames.</p></html>"]
    (output_dir / "index.html").write_text("\n".join(html) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--run-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-run", action="append", default=[])
    parser.add_argument("--fps", type=float, default=25)
    parser.add_argument("--max-duration", type=float)
    args = parser.parse_args()
    if args.run_root is not None:
        if args.max_duration is not None:
            parser.error("--max-duration applies only to single-run rendering")
        report = render_collection(args.run_root, args.output, args.video_run, args.fps)
        print(json.dumps({"previews": len(report["event_previews"]), "videos": report["full_video_runs"], "index": str(args.output / "index.html")}, indent=2))
        return
    report = render_episode(args.run, args.output, args.fps, args.max_duration)
    print(json.dumps({"run_id": report["run_id"], "video": str(args.output / "synchronized.mp4"), "frames": report["video"]["frames"]}, indent=2))


if __name__ == "__main__":
    main()
