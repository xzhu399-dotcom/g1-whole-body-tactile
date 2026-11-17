"""Mirrored contact-navigation fixtures with a completely covered virtual camera.

Scene metadata is evaluator-only ground truth. These layouts are hypotheses;
building them does not establish controller reachability or task success. The
cover is a massless visual occluder rigidly attached to the torso. It changes
rendered RGB/depth, never robot collision dynamics, and is not a smoke model.
"""

from __future__ import annotations

from copy import deepcopy

import mujoco
import numpy as np
import xml.etree.ElementTree as ET

from .sim import model_tree


LAYOUTS = ("empty", "panel", "gate", "midheight")
CAMERA_NAME = "head_camera"
COVER_NAME = "occlusion__camera_cover"
# Group 1 is enabled by MuJoCo's default render options and unused by the
# source model (visual shells use 2; collision shells use 3; scene geoms use 0).
COVER_GROUP = 1
CAMERA_POSITION = np.array([0.08, 0.0, 0.40])
CAMERA_XYAXES = "0 -1 0 0.1736481777 0 0.9848077530"
CAMERA_FORWARD = np.array([np.cos(np.deg2rad(10)), 0.0, -np.sin(np.deg2rad(10))])
# Keep the nearest cap face 4.5 mm from the lens. The original 39 mm gap
# admitted a close obstacle during a recorded approach; that failed run is
# retained. Prospective 5 mm geometry was checked against all eight archived
# trajectories before this construction change, with no dynamics alteration.
COVER_DISTANCE = 0.005
COVER_HALF_SIZE = np.array([0.075, 0.06, 0.0005])


def _box(name, position, size, color=(0.50, 0.56, 0.62, 1)):
    return {"name": name, "kind": "box", "pos": list(position), "size": list(size),
            "rgba": list(color), "role": "obstacle"}


def scene_specification(layout="panel", side="left"):
    """Return fresh proposed geometry; do not pass it to the tactile planner."""
    if layout not in LAYOUTS or side not in ("left", "right"):
        raise ValueError("Unknown occluded-navigation layout or mirror side")
    sign = 1 if side == "left" else -1
    if layout == "empty":
        obstacles = []
    elif layout == "panel":
        obstacles = [_box("front_panel", [1.20, sign * .15, .75], [.03, .25, .75])]
    elif layout == "gate":
        # A 0.72 m opening centered 0.44 m away from the blocked side.
        center = -sign * .44
        target_edge = -sign * .08
        opposite_edge = -sign * .80
        obstacles = [
            _box("target_jamb", [1.35, target_edge + sign * .35, .85], [.04, .35, .85]),
            _box("opposite_jamb", [1.35, opposite_edge - sign * .35, .85], [.04, .35, .85]),
            _box("lintel", [1.35, center, 1.80], [.04, 1.06, .10]),
        ]
    else:
        obstacles = [
            _box("midheight_beam", [1.20, sign * .15, .88], [.04, .25, .22]),
            _box("outer_support", [1.20, sign * .36, .33], [.04, .04, .33]),
        ]
    return {
        "layout": layout, "side": side, "obstacles": obstacles,
        "evaluation_only": True, "goal_x_m": 2.5, "world_axes": "+X forward, +Y left, +Z up",
        "geometry_units": "meters; box sizes are half extents",
        "proposed_bypass_center_y_m": None if layout == "empty" else -sign * (.44 if layout == "gate" else .45),
        "reachability_status": "not_established_by_geometry_construction",
        "nominal_straight_path_blocked_by_geometry": layout != "empty",
        "nominal_blockage_claim": "The fixed world y=0 body route intersects an obstacle; dynamic baseline outcome must be measured.",
        "camera_control": "Opaque lens cover from reset, with no prior unoccluded observation; not smoke or a software image mask.",
        "planner_contract": "Only measured/emulated body taxels and robot proprioceptive state may enter the planner; this object is evaluator-only.",
    }


def build_scene(layout="panel", side="left"):
    """Build a 29-joint shell-proxy G1 scene, ready for controller.reset().

    Returned data uses the source home joint pose and model qpos0 floating-base
    pose for static preview. The qualified G1WalkingController supplies the
    executed reset and actuator PD conversion; this builder does not run a policy.
    """
    specification = scene_specification(layout, side)
    tree = model_tree(specification, collision_mode="shell_proxy")
    tree.set("model", f"g1_occluded_{layout}_{side}")
    visual = tree.find("visual")
    mapping = visual.find("map")
    if mapping is None:
        mapping = ET.SubElement(visual, "map")
    # MuJoCo znear/zfar are scaled by model.stat.extent; keep the cover beyond
    # the near plane even as the external layout changes the model extent.
    mapping.set("znear", "0.0001")
    mapping.set("zfar", "50")
    torso = tree.find(".//body[@name='torso_link']")
    ET.SubElement(torso, "camera", name=CAMERA_NAME,
                  pos=" ".join(map(str, CAMERA_POSITION)), xyaxes=CAMERA_XYAXES, fovy="70")
    cover_position = CAMERA_POSITION + COVER_DISTANCE * CAMERA_FORWARD
    ET.SubElement(torso, "geom", name=COVER_NAME, type="box",
                  pos=" ".join(map(str, cover_position)), xyaxes=CAMERA_XYAXES,
                  size=" ".join(map(str, COVER_HALF_SIZE)), rgba="0.015 0.015 0.015 1",
                  contype="0", conaffinity="0", density="0", group=str(COVER_GROUP))
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:7] = model.qpos0[:7]
    mujoco.mj_forward(model, data)
    obstacle_ids = [model.geom(f"scene__obstacle__{item['name']}").id for item in specification["obstacles"]]
    cover_id = model.geom(COVER_NAME).id
    metadata = deepcopy(specification)
    metadata.update({
        "obstacle_geom_ids": obstacle_ids,
        "obstacle_geom_names": [model.geom(identifier).name for identifier in obstacle_ids],
        "camera_cover_geom_id": cover_id,
        "cover": {"name": COVER_NAME, "parent_body": "torso_link", "distance_in_front_of_lens_m": COVER_DISTANCE,
                  "front_surface_distance_from_lens_m": float(COVER_DISTANCE - COVER_HALF_SIZE[2]),
                  "half_size_m": COVER_HALF_SIZE.tolist(), "position_in_torso_m": cover_position.tolist(),
                  "collision_masks": [0, 0], "density": 0, "adds_body_mass": False,
                  "render_group": COVER_GROUP, "role": "visual_camera_occlusion_control"},
        "camera": camera_metadata(model, data),
        "controller_requirement": "Use the qualified 29-joint Menagerie transfer with home upper pose; requalify any new backward/lateral command schedule.",
        "collision_mode": "shell_proxy_with_two_documented_same_side_ankle_assembly_exclusions",
        "no_initial_obstacle_contact": not any(int(contact.geom[0]) in obstacle_ids or int(contact.geom[1]) in obstacle_ids for contact in data.contact[:data.ncon]),
        "construction_status": "compiled_geometry_only_no_navigation_rollout",
    })
    return model, data, metadata


def camera_metadata(model, data, width=320, height=240):
    """Declared pinhole projection and simultaneous simulated extrinsics."""
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive integers")
    identifier = model.camera(CAMERA_NAME).id
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[identifier]) / 2))
    rotation = data.cam_xmat[identifier].reshape(3, 3)
    return {
        "name": CAMERA_NAME, "parent_body": model.body(int(model.cam_bodyid[identifier])).name,
        "width": width, "height": height, "fovy_deg": float(model.cam_fovy[identifier]),
        "intrinsics_pixel_center_coordinates": [[float(focal), 0, (width - 1) / 2], [0, float(focal), (height - 1) / 2], [0, 0, 1]],
        "world_from_mujoco_camera": {"rotation": rotation.tolist(), "translation_m": data.cam_xpos[identifier].tolist()},
        "world_from_optical_camera": {"rotation": (rotation @ np.diag([1, -1, -1])).tolist(), "translation_m": data.cam_xpos[identifier].tolist()},
        "mujoco_camera_axes": "+X image right, +Y image up, optical viewing direction -Z",
        "optical_camera_axes": "+X image right, +Y image down, +Z forward",
        "near_clip_m": float(model.vis.map.znear * model.stat.extent),
        "far_clip_m": float(model.vis.map.zfar * model.stat.extent),
        "depth_convention": "linear optical-axis depth in meters, not Euclidean ray range",
        "time_s": float(data.time), "projection_calibration": "exact declared simulation camera",
        "extrinsics_pose_source": "supplied data state; recompute after any reset or motion",
        "physical_hardware_calibrated": False,
        "observer_camera_input_to_planner": False,
    }


def verify_camera_cover(model, data, width=320, height=240, poses=None):
    """Render RGB/depth/segmentation camera-control QA on separate scratch data.

    Default states are the supplied reset pose and prescribed +0.6/+0.9 m base
    translations, not executed trajectories. Optional poses are full qpos
    arrays. The uncovered comparison hides only the cover's render group;
    the actual model, source data and physical collision configuration stay
    unchanged. The function raises if any covered pixel exposes the scene.
    """
    calibration = camera_metadata(model, data, width, height)
    cover_id = model.geom(COVER_NAME).id
    cover_group = int(model.geom_group[cover_id])
    obstacle_ids = np.asarray([identifier for identifier in range(model.ngeom)
                               if model.geom(identifier).name.startswith("scene__obstacle__")], dtype=int)
    if poses is None:
        poses = []
        for forward in (0.0, .6, .9):
            qpos = data.qpos.copy()
            qpos[0] += forward
            poses.append(qpos)
        pose_source = "current_pose_plus_prescribed_approach_translations_geometry_QA_only"
    else:
        poses = [np.asarray(qpos, dtype=float).copy() for qpos in poses]
        pose_source = "caller_supplied_qpos_samples"
    if not poses or any(qpos.shape != (model.nq,) or not np.isfinite(qpos).all() for qpos in poses):
        raise ValueError("Camera QA requires finite full-model qpos samples")
    scratch = mujoco.MjData(model)
    scratch.qvel[:] = data.qvel
    scratch.ctrl[:] = data.ctrl
    scratch.time = data.time
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1
    options.geomgroup[3] = 0  # Display visual robot surfaces, not duplicate collision shells.
    samples = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for index, qpos in enumerate(poses):
            scratch.qpos[:] = qpos
            mujoco.mj_forward(model, scratch)
            options.geomgroup[cover_group] = 1
            renderer.update_scene(scratch, camera=CAMERA_NAME, scene_option=options)
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
            is_geom = segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
            cover_pixels = int(np.count_nonzero(is_geom & (segmentation[..., 0] == cover_id)))
            obstacle_pixels = int(np.count_nonzero(is_geom & np.isin(segmentation[..., 0], obstacle_ids)))
            renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
            rgb = renderer.render().copy()
            options.geomgroup[cover_group] = 0
            renderer.update_scene(scratch, camera=CAMERA_NAME, scene_option=options)
            renderer.enable_segmentation_rendering()
            uncovered = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            uncovered_obstacle = int(np.count_nonzero((uncovered[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(uncovered[..., 0], obstacle_ids)))
            samples.append({
                "sample_index": index, "base_position_m": qpos[:3].tolist(),
                "cover_pixels": cover_pixels, "total_pixels": width * height,
                "obstacle_pixels": obstacle_pixels, "uncovered_reference_obstacle_pixels": uncovered_obstacle,
                "all_pixels_are_cover": cover_pixels == width * height,
                "covered_depth_min_m": float(np.min(depth)), "covered_depth_max_m": float(np.max(depth)),
                "covered_rgb_min": int(rgb.min()), "covered_rgb_max": int(rgb.max()),
                "camera": camera_metadata(model, scratch, width, height),
            })
    passed = all(sample["all_pixels_are_cover"] and sample["obstacle_pixels"] == 0 and np.isfinite([sample["covered_depth_min_m"], sample["covered_depth_max_m"]]).all() for sample in samples)
    report = {
        "passed": bool(passed), "camera_control": "opaque_rendered_cover_from_reset",
        "smoke_model": False, "software_mask_used_for_task": False,
        "pose_source": pose_source, "samples": samples, "camera_calibration": calibration,
        "max_obstacle_pixels": max(sample["obstacle_pixels"] for sample in samples),
        "all_sampled_pixels_are_cover": all(sample["all_pixels_are_cover"] for sample in samples),
        "uncovered_reference_has_visible_obstacle": any(sample["uncovered_reference_obstacle_pixels"] > 0 for sample in samples),
        "physical_camera_calibration_claimed": False,
        "interpretation": "The virtual camera sees only its cover, including depth. These prescribed-pose visibility checks do not establish navigation success or continuous trajectory validity.",
    }
    if not passed:
        raise ValueError(f"Camera cover does not occlude every tested pixel: {report}")
    return report
