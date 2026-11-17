"""Actual recorded task video beside localized yellow contact on articulated G1.

The shared renderer restores recorded states; it never fabricates a trajectory.
Each output is immutable and its source hashes are checked before reuse.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import csv
from bisect import bisect_right
from contextlib import ExitStack
import gzip
import math
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from ..realistic import _font
from ..contact_body_media import (ContactTimeline, choose_contact_source, unique_display_records,
    is_support, _origin_qa, _nearest, _task_camera, _observer_cutaway, _restore, _render_body,
    _body_camera, _frame, _compose, _sha256, contact_world_point,
    TASK_WIDTH, BODY_WIDTH, HEIGHT, FOOTER)


def _body_bounds(model, data, records, radius):
    """Conservative articulated visual-geometry bounds, including yellow marks."""
    corners = np.asarray([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
    points = []
    for gid in np.flatnonzero((model.geom_group == 2) & (model.geom_bodyid > 0)):
        center, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
        local = center + corners*half
        points.append(local @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid])
    for row in records:
        point, _ = contact_world_point(model, data, row)
        points.append(point + corners*radius)
    if not points:
        raise ValueError('Body media requires articulated robot visual geometry')
    return np.vstack(points)


def _fit_body_camera(renderer, model, data, points, camera, width, height):
    """Preserve viewpoint angles while fitting all geometry inside its pane."""
    camera.lookat[:] = (points.min(axis=0)+points.max(axis=0))/2
    camera.distance = 2.
    options = mujoco.MjvOption(); options.geomgroup[:] = 0; options.geomgroup[2] = 1
    renderer.update_scene(data, camera=camera, scene_option=options)
    gl = renderer.scene.camera[0]
    forward, up = np.asarray(gl.forward, dtype=float), np.asarray(gl.up, dtype=float)
    right = np.cross(forward, up)
    relative = points-np.asarray(camera.lookat)
    x, y, z = relative@right, relative@up, relative@forward
    tangent = math.tan(math.radians(float(model.vis.global_.fovy))/2)
    aspect = width/height
    # Reserve at least 12.5% of the pane at top/bottom for its title and margins.
    camera.distance = max(.65, float(np.max(np.maximum(abs(x)/(tangent*aspect*.75)-z,
                                                        abs(y)/(tangent*.75)-z))))
    depth = camera.distance+z
    ratio = max(float(np.max(abs(x)/(depth*tangent*aspect))), float(np.max(abs(y)/(depth*tangent))))
    if np.any(depth <= 0) or ratio > .75001:
        raise ValueError('Body camera failed conservative geometry-fit check')
    return camera, {'maximum_normalized_extent': ratio, 'minimum_depth_m': float(depth.min()),
                    'fit_point_count': len(points)}


def _prone_camera(renderer, model, data, points, *, underside=False):
    """Fit the complete prone body in a landscape view using its body+Z heading."""
    root_rotation = np.zeros(9)
    mujoco.mju_quat2Mat(root_rotation, data.qpos[3:7])
    rotation = root_rotation.reshape(3, 3)
    axis = rotation[:2, 2]
    valid = bool(np.linalg.norm(axis) >= .25)
    if not valid:
        axis = rotation[:2, 0]
    heading = math.atan2(axis[1], axis[0])
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = math.degrees(heading)+(270 if underside else 90)
    camera.elevation = 14 if underside else -18
    camera, qa = _fit_body_camera(renderer, model, data, points, camera, 2*BODY_WIDTH, HEIGHT//2)
    qa['body_z_heading_valid'] = valid
    return camera, qa


def _qualified_compose(task, front, rear, metrics, time_s, records, mode, window_s,
                       include_support, support_available, radius, cutaway=False, head_rgb=None):
    from .common import anatomical_region
    result = Image.fromarray(_compose(task, front, rear, metrics, time_s, records, mode, window_s,
                                     include_support, support_available, radius, cutaway, head_rgb))
    draw = ImageDraw.Draw(result)
    if head_rgb is not None:
        x,y=12,HEIGHT-143
        draw.rectangle((x-2,y-19,x+162,y-1),fill='#182d40')
        draw.text((x+2,y-16),'RGB: not sent to navigation',fill='white',font=_font(9,True))
    draw.rectangle((0, HEIGHT, result.width, HEIGHT+FOOTER), fill='#f6f8fa')
    condition = {'whole_body': 'WHOLE-BODY navigation skin', 'distal_only': 'DISTAL-ONLY navigation skin'}[metrics['strategy']]
    window = f'CURRENT: preceding {window_s*1000:g} ms' if mode == 'current' else 'ACCUMULATED past evidence'
    draw.text((12, HEIGHT+5), f"{metrics.get('run_id', 'recorded')} | {condition} | t={time_s:.3f}s", fill='#193447', font=_font(16, True))
    regions = sorted({anatomical_region(r['body_part'], r['side'], r.get('point_body_local_m', [0,0,0]), r.get('normal_body_local')) for r in records})
    draw.text((12, HEIGHT+33), 'Yellow measured regions: '+(', '.join(regions) if regions else 'none')+' | '+window, fill='#455466', font=_font(15))
    draw.text((12, HEIGHT+58), 'Yellow includes masked skin and stance. Camera disabled to navigation | diagnostic RGB inset.', fill='#677281', font=_font(14))
    draw.text((12, HEIGHT+82), 'Outcome: '+str(metrics.get('termination_reason'))+' | >=1 N native contact | local display footprints, not pressure or patch utility.', fill='#677281', font=_font(14))
    return np.asarray(result)


def _compose_prone(task, side, underside, *args):
    blank = np.zeros((HEIGHT, BODY_WIDTH, 3), dtype=np.uint8)
    composed = Image.fromarray(_qualified_compose(task, blank, blank, *args))
    composed.paste(Image.fromarray(side), (TASK_WIDTH, 0))
    composed.paste(Image.fromarray(underside), (TASK_WIDTH, HEIGHT//2))
    draw = ImageDraw.Draw(composed)
    for y, title in ((0, '3D BODY | SIDE / ABOVE'), (HEIGHT//2, '3D BODY | OPPOSITE SIDE / UNDERSIDE')):
        draw.rectangle((TASK_WIDTH, y, TASK_WIDTH+2*BODY_WIDTH, y+28), fill='#182d40')
        draw.text((TASK_WIDTH+9, y+5), title, fill='white', font=_font(16, True))
    return np.asarray(composed)


def _all_origin_qa(model, data, timeline, times, qpos, qvel):
    """Check every logged local point at its original pose, grouped by saved step."""
    groups = {}
    for row in timeline.records:
        index = _nearest(times, float(row['time_s']))
        if abs(float(times[index])-float(row['time_s'])) > .0011:
            raise ValueError('Origin QA record does not match a saved state')
        groups.setdefault(index, []).append(row)
    maximum, count, frames = 0., 0, set()
    for index, records in groups.items():
        _restore(model, data, times, qpos, qvel, index)
        for row in records:
            expected = row.get('point_world_m', row.get('world_point_m'))
            if expected is None:
                raise ValueError('Origin QA requires native world-point provenance')
            point, frame = contact_world_point(model, data, row)
            maximum = max(maximum, float(np.linalg.norm(point-expected)))
            count += 1; frames.add(frame)
    if maximum > 1e-4:
        raise ValueError(f'Local-to-world contact reconstruction failed: {maximum}m')
    return {'sampled_records': count, 'all_eligible_records_checked': True,
            'saved_steps_checked': len(groups), 'maximum_origin_error_m': maximum if count else None,
            'local_frames': sorted(frames), 'tolerance_m': 1e-4,
            'method': 'Every eligible contact transformed at its original saved articulated state'}


def render_episode(run, output, fps=25, *, include_support=True, mode="current", window_s=.05, patch_radius_m=.01):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing body-contact media output: {output}")
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(patch_radius_m) or patch_radius_m <= 0:
        raise ValueError("fps and display footprint radius must be positive")
    source = choose_contact_source(run)
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as handle:
        timeline = ContactTimeline(row for line in handle if line.strip() for row in [json.loads(line)] if float(row.get('normal_force_n',0)) >= 1.)
    timeline.select(0, window_s, mode, include_support)
    support_available = source.name.startswith("sensor_surface_contacts")
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get('camera_to_controller') is not False:
        raise ValueError('This blind-navigation video requires an explicit no-camera input contract')
    navigation_path=run/'navigation.jsonl.gz'
    phases=[]
    if navigation_path.is_file():
        with gzip.open(navigation_path,'rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                phases.append((float(row['time_s']),str(row.get('action',{}).get('phase',row.get('phase','recorded task')))))
    phase_times=[p[0] for p in phases]
    def phase_at(time_s):
        i=bisect_right(phase_times,time_s)-1
        return phases[i][1] if i>=0 else 'phase not recorded'
    model = mujoco.MjModel.from_binary_path(str(run / "model.mjb")); data = mujoco.MjData(model)
    with np.load(run / "trajectory.npz", allow_pickle=False) as trace:
        times, qpos, qvel = trace["time_s"].copy(), trace["qpos"].copy(), trace["qvel"].copy()
        if "terminal_time_s" in trace and float(trace["terminal_time_s"]) > times[-1]:
            times = np.append(times, float(trace["terminal_time_s"]))
            qpos = np.vstack((qpos, trace["terminal_qpos"])); qvel = np.vstack((qvel, trace["terminal_qvel"]))
    if qpos.shape != (len(times), model.nq) or qvel.shape != (len(times), model.nv) or np.any(np.diff(times) <= 0):
        raise ValueError("Saved trajectory does not match the exact model")
    prone = metrics.get('initial_posture') == 'prone'
    origin_qa = _all_origin_qa(model, data, timeline, times, qpos, qvel)
    requested = list(np.arange(float(times[0]), float(times[-1]), 1/fps)) + [float(times[-1])]
    indices = [_nearest(times, time) for time in requested]
    eligible = [row for row in timeline.records if include_support or not is_support(row)]
    first_index = _nearest(times, eligible[0]["time_s"]) if eligible else len(times)-1
    non_support = [row for row in timeline.records if not is_support(row)]
    non_support_index = _nearest(times, non_support[0]["time_s"]) if non_support else None
    from .analysis import role as task_role
    active_contacts=[row for row in timeline.records if task_role(row)=='environment' and 'settle' not in phase_at(row['time_s'])]
    task_contact_index=_nearest(times,active_contacts[0]['time_s']) if active_contacts else None
    frame_numbers = {}
    for frame, index in enumerate(indices):
        frame_numbers.setdefault(index, []).append(frame)
    cutaway_ids = {i for i in range(model.ngeom) if model.geom(i).name.startswith("scene__")
                   and any(word in model.geom(i).name for word in ("wall", "jamb", "lintel", "corridor", "vehicle_underbody", "vehicle_cabin", "vehicle_hood", "vehicle_rear_body", "overhead_duct", "overhead_slab"))}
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
    rows = []; fit_checks = []; head_samples=[]
    try:
        with mujoco.Renderer(model, width=TASK_WIDTH, height=HEIGHT) as observer, mujoco.Renderer(model, width=2*BODY_WIDTH if prone else BODY_WIDTH, height=HEIGHT//2 if prone else HEIGHT, max_geom=12000) as body, ExitStack() as contexts:
            head_renderer = contexts.enter_context(mujoco.Renderer(model, width=160, height=120)) if verify_cover else None
            still_indices = [first_index] + ([non_support_index] if non_support_index is not None else [])+([task_contact_index] if task_contact_index is not None else [])
            for index in sorted(set(indices + still_indices)):
                time_s = float(times[index]); _restore(model, data, times, qpos, qvel, index)
                selected = timeline.select(time_s, window_s, mode, include_support)
                displayed = unique_display_records(selected)
                observer.update_scene(data, camera=camera, scene_option=options)
                if cutaway_ids: _observer_cutaway(observer, model, cutaway_ids)
                task = observer.render().copy()
                points = _body_bounds(model, data, displayed, patch_radius_m)
                if prone:
                    front_camera, fit_front = _prone_camera(body, model, data, points)
                    rear_camera, fit_rear = _prone_camera(body, model, data, points, underside=True)
                else:
                    front_camera, fit_front = _fit_body_camera(body, model, data, points, _body_camera(data, qpos[index]), BODY_WIDTH, HEIGHT)
                    rear_camera, fit_rear = _fit_body_camera(body, model, data, points, _body_camera(data, qpos[index], rear=True), BODY_WIDTH, HEIGHT)
                fit_checks.extend([fit_front, fit_rear])
                front = _render_body(body, model, data, front_camera, displayed, patch_radius_m)
                rear = _render_body(body, model, data, rear_camera, displayed, patch_radius_m)
                head_rgb, head_obstacle_pixels, head_cover_pixels,head_rgb_digest = None, None, None,None
                if head_renderer is not None:
                    head_rgb = _frame(head_renderer, data, head_id, options)
                    segmentation = _frame(head_renderer, data, head_id, options, "segmentation")
                    is_geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                    head_obstacle_pixels = int(np.count_nonzero(is_geom & np.isin(segmentation[..., 0], obstacle_ids)))
                    head_cover_pixels = int(np.count_nonzero(is_geom & (segmentation[..., 0] == cover_id)))
                    head_rgb_digest=hashlib.sha256(head_rgb.tobytes()).hexdigest()
                    head_samples.append({'source_time_s':time_s,'trajectory_index':index,'cover_pixels':head_cover_pixels,
                        'obstacle_pixels':head_obstacle_pixels,'actual_rgb_sha256':head_rgb_digest})
                    if head_cover_pixels!=160*120 and not (output/'first_cover_intersection_diagnostic_rgb.png').exists():
                        Image.fromarray(head_rgb).save(output/'first_cover_intersection_diagnostic_rgb.png')
                compose = _compose_prone if prone else _qualified_compose
                rgb = compose(task, front, rear, metrics, time_s, displayed, mode, window_s, include_support, support_available, patch_radius_m, bool(cutaway_ids), head_rgb)
                phase=phase_at(time_s)
                labeled=Image.fromarray(rgb);draw=ImageDraw.Draw(labeled)
                caption=('INITIAL SETTLE / RAISE HANDS' if phase=='settle_and_raise_hands' else 'RECORDED PHASE: '+phase.replace('_',' '))
                draw.rectangle((0,29,TASK_WIDTH,54),fill='#29485b')
                draw.text((11,32),caption,font=_font(15,True),fill='white')
                rgb=np.asarray(labeled)
                if index == first_index:
                    Image.fromarray(rgb).save(output / "first_contact.png")
                if index == non_support_index:
                    Image.fromarray(rgb).save(output / "first_non_support_contact.png")
                if index == task_contact_index:
                    Image.fromarray(rgb).save(output / "first_task_contact.png")
                if index == len(times)-1:
                    Image.fromarray(rgb).save(output / "final_state.png")
                for frame_number in frame_numbers.get(index, []):
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    rows.append({"frame": frame_number, "source_time_s": time_s, "trajectory_index": index,
                                 "recorded_phase":phase,
                                 "contact_records_in_window": len(selected), "localized_display_footprints": len(displayed),
                                 "support_footprints": sum(is_support(row) for row in displayed),
                                 "head_obstacle_pixels": head_obstacle_pixels, "head_cover_pixels": head_cover_pixels,"head_actual_rgb_sha256":head_rgb_digest,
                                 "oldest_contact_time_s": min((row["time_s"] for row in displayed), default=None),
                                 "newest_contact_time_s": max((row["time_s"] for row in displayed), default=None),
                                 "body_regions": ";".join(sorted({f"{row.get('body_part')}/{row.get('side')}" for row in displayed}))})
                    rows[-1].update({'body_fit_normalized_extent': max(fit_front['maximum_normalized_extent'],fit_rear['maximum_normalized_extent']),
                                     'view1_yellow_pixels': int(np.count_nonzero((front[:,:,0]>180)&(front[:,:,1]>160)&(front[:,:,2]<100))),
                                     'view2_yellow_pixels': int(np.count_nonzero((rear[:,:,0]>180)&(rear[:,:,1]>160)&(rear[:,:,2]<100)))})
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
    (output/'head_camera_samples.json').write_text(json.dumps(head_samples,indent=2)+'\n',encoding='utf-8')
    report = {"run_id": metrics.get("run_id", run.name), "source_run": str(run), "group_id": metrics.get("group_id", metrics.get("family_id")),
              "video": {"file": "contact_body.mp4", "frames": decoded, "fps": fps, "width": TASK_WIDTH+2*BODY_WIDTH, "height": HEIGHT+FOOTER},
              "contact_source": source.name, "include_support": include_support, "support_inclusive_log_available": support_available,
              "mode": mode, "current_window_s": window_s, "display_footprint_radius_m": patch_radius_m,
              "recorded_outcome": {"tactile_enabled": metrics.get("tactile_enabled"), "completed": metrics.get("completed"), "termination_reason": metrics.get("termination_reason")},
              "strategy": metrics.get('strategy'),
              "control_caption_scope": 'Whole-body versus distal-only navigation skin; both retain common stance sensing; yellow shows every physical contact >=1N, including masked regions',
              "display_geometry": "yellow spheres at measured local contact coordinates; visualization footprints, not physical sensor patches or pressure magnitudes",
              "first_still_source_time_s": float(times[first_index]), "first_still_fallback": "terminal saved state when no eligible contact",
              "first_non_support_still_time_s": float(times[non_support_index]) if non_support_index is not None else None,
              "first_task_contact_time_s":float(times[task_contact_index]) if task_contact_index is not None else None,
              "phase_label_source":"Recorded navigation action phases; initial settle is retained and explicitly labeled",
              "origin_reconstruction_qa": origin_qa, "coordinate_projection": "Geom-local point preferred, else body-local; transformed with current saved articulated pose, no world-fixed decal",
              "robot_views": ("Two stacked landscape gray-body views: side/above and opposite/underside; heading uses horizontal body+Z, full articulated geometry fitted per saved state" if prone else "Gray visual G1 meshes only, scene hidden; heading-relative front/rear views use same exact saved joint pose; all geometry fitted per saved state"),
              "robot_view_backdrop": "Neutral render-only billboard; no geometry or physics added to recorded model",
              "head_camera_qa": {"available": verify_cover,"vision_to_navigation":False,"software_blackout_applied":False,
                                 "all_rendered_frames_fully_covered":all(s['cover_pixels']==160*120 for s in head_samples) if head_samples else None,
                                 "rendered_samples":len(head_samples),"samples_with_noncover_pixels":sum(s['cover_pixels']!=160*120 for s in head_samples),
                                 "samples_with_obstacle_pixels":sum(s['obstacle_pixels']>0 for s in head_samples),
                                 "fully_cover_visible_sample_fraction":sum(s['cover_pixels']==160*120 for s in head_samples)/len(head_samples) if head_samples else None,
                                 "mean_cover_visible_pixel_fraction":float(np.mean([s['cover_pixels']/(160*120) for s in head_samples])) if head_samples else None,
                                 "image_width":160,"image_height":120,"sample_file":"head_camera_samples.json",
                                 "sample_file_sha256":_sha256(output/'head_camera_samples.json'),
                                 "actual_rgb_provenance":"Unaltered MuJoCo RGB render at each saved articulated state; per-sample array hashes recorded before compositing. No camera samples are supplied to navigation.",
                                 "scope":"Diagnostic camera only. Cover geometry can be intersected by obstacles during collisions; actual noncover pixels are retained and counted, not hidden. Input exclusion is independently audited from packets, source and replay."},
              "observer_cutaway": {"enabled": bool(cutaway_ids), "method": "Observer-only listed enclosing walls/vehicle/overhead surfaces alpha=0.16; shadows disabled; exact model/physics unchanged",
                                   "geom_names": [model.geom(gid).name for gid in sorted(cutaway_ids)], "robot_map_or_sensor_inputs_modified": False},
              "temporal_semantics": "No future records. Current mode uses trailing <=50ms evidence; accumulated mode is labeled separately. Video sampling can miss very brief contacts between frames.",
              "replay": "Restore saved qpos/qvel; mj_forward only, no control or physics rerun",
              "limitations": ["Native collision proxy and visual shell can differ", "Display footprint is not measured physical patch area", "Visible contacts may be occluded by the robot in either body view", "Contact rate/area is not a demonstrated navigation benefit"],
              "source_sha256": {path.name: _sha256(path) for path in (source, run/"model.mjb", run/"trajectory.npz", run/"metrics.json")},
              "renderer_sha256": _sha256(output / "executed_contact_body_media.py")}
    if navigation_path.is_file():report['source_sha256'][navigation_path.name]=sha(navigation_path)
    report['body_geometry_fit_qa'] = {'all_rendered_body_views_passed': True, 'view_count': len(fit_checks),
        'maximum_normalized_extent': max(row['maximum_normalized_extent'] for row in fit_checks),
        'required_maximum': .75001, 'minimum_camera_depth_m': min(row['minimum_depth_m'] for row in fit_checks),
        'body_z_heading_fallback_views': sum(not row['body_z_heading_valid'] for row in fit_checks) if prone else None,
        'method': 'Perspective projection of every visual geom AABB corner plus yellow sphere bounds; 12.5% edge margin',
        'physics_or_sensor_model_changed': False}
    (output / "media_qa.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    (output / "render_status.json").write_text(json.dumps({"status": "complete", "final_deliverable": True, "fully_decoded_frames": decoded}, indent=2)+"\n")
    return report



def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def render(run, output, fps=20):
    run, output = Path(run).resolve(), Path(output).resolve()
    audit = json.loads((run/'audit.json').read_text(encoding='utf-8'))
    if audit.get('status') != 'passed':
        raise ValueError('An actual example requires a passed native-data audit')
    if output.exists():
        qa = json.loads((output/'media_qa.json').read_text(encoding='utf-8'))
        if any(sha(run/name) != digest for name, digest in qa['source_sha256'].items()):
            raise ValueError('Existing media source changed; preserve it and select a new revision output')
        return qa
    result = render_episode(run, output, fps=fps, include_support=True, mode='current', window_s=.05)
    (output/'whole_body_media_wrapper.py').write_bytes(Path(__file__).read_bytes())
    (output/'shared_render_helpers.py').write_bytes(Path(__file__).parents[1].joinpath('contact_body_media.py').read_bytes())
    (output/'source_audit.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=20)
    args = parser.parse_args()
    result = render(args.run, args.output, args.fps)
    print(json.dumps({'run': result['run_id'], 'frames': result['video']['frames']}))


if __name__ == '__main__':
    main()
