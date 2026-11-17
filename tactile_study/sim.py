"""Build independently sourced G1 collision scenes; no navigation controller implied."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets" / "unitree_g1" / "g1.xml"


def region_for(body_name: str, mesh_name: str = "") -> tuple[str, str]:
    """Explicit geom-level proxy mapping; no invented knee/elbow surface boundary."""
    side = "left" if body_name.startswith("left_") else "right" if body_name.startswith("right_") else "none"
    if "head" in mesh_name:
        return "head", "none"
    if "rubber_hand" in mesh_name:
        return "hand", side
    if "shoulder_pitch" in body_name or "shoulder_roll" in body_name:
        return "shoulder", side
    if "shoulder_yaw" in body_name:
        return "upper_arm", side
    if "elbow" in body_name:
        return "forearm", side
    if "wrist" in body_name:
        return "wrist", side
    if "hip_yaw" in body_name:
        return "thigh", side
    if "hip" in body_name:
        return "hip", side
    if "knee" in body_name:
        return "shin", side
    if "ankle_roll" in body_name:
        return "foot", side
    if "ankle" in body_name:
        return "ankle", side
    if "torso" in body_name:
        return "torso", "none"
    return "pelvis", "none"


def model_tree(scene: dict | None = None, collision_mode: str = "native", probe: bool = False) -> ET.Element:
    if collision_mode not in ("native", "shell_proxy"):
        raise ValueError("collision_mode must be native or shell_proxy")
    tree = ET.parse(ASSET).getroot()
    tree.set("model", "g1_tactile_" + collision_mode)
    tree.find("compiler").set("meshdir", str((ASSET.parent / "assets").resolve()))
    tree.find("option").set("timestep", "0.002")
    visual = ET.SubElement(tree, "visual")
    ET.SubElement(visual, "global", offwidth="1400", offheight="1000")
    world = tree.find("worldbody")
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 0 -1", directional="true", diffuse="0.8 0.8 0.8")
    ET.SubElement(world, "geom", name="world_floor", type="plane", size="8 8 0.1", rgba="0.86 0.88 0.91 1", friction="0.8 0.005 0.0001")

    for body in world.iter("body"):
        body_name = body.get("name", "unnamed")
        if collision_mode == "shell_proxy":
            # Preserve the original model; these replacements exist only in derived XML.
            # Convex mesh hulls are still proxies for real curved shells and concavities.
            if "shoulder_pitch" in body_name or "shoulder_roll" in body_name:
                for geom in list(body.findall("geom")):
                    if geom.get("class") == "collision":
                        body.remove(geom)
                source = next(g for g in body.findall("geom") if g.get("class") == "visual")
                shell = copy.deepcopy(source)
                shell.set("class", "collision")
                body.append(shell)
            if "ankle_roll" in body_name:
                for geom in list(body.findall("geom")):
                    if geom.get("class") == "foot":
                        body.remove(geom)
                source = next(g for g in body.findall("geom") if g.get("class") == "visual")
                shell = copy.deepcopy(source)
                shell.set("class", "collision")
                # Preserve upstream sole contact parameters when changing its shape.
                foot_defaults = tree.find(".//default[@class='foot']/geom")
                for attribute in ("priority", "friction", "condim"):
                    if foot_defaults is not None and attribute in foot_defaults.attrib:
                        shell.set(attribute, foot_defaults.get(attribute))
                body.append(shell)
            for geom in list(body.findall("geom")):
                if "rubber_hand" in geom.get("mesh", "") and geom.get("class") == "visual":
                    shell = copy.deepcopy(geom)
                    shell.set("class", "collision")
                    body.append(shell)
        for number, geom in enumerate(body.findall("geom")):
            label = geom.get("mesh", geom.get("type", "primitive"))
            geom.set("name", f"robot__{body_name}__{label}__{number}")

    if scene:
        for item in scene["obstacles"]:
            attributes = {
                "name": f"scene__{item['role']}__{item['name']}", "type": item["kind"],
                "pos": " ".join(map(str, item["pos"])), "size": " ".join(map(str, item["size"])),
                "rgba": " ".join(map(str, item["rgba"])), "friction": "0.8 0.005 0.0001",
            }
            if "quat" in item:
                attributes["quat"] = " ".join(map(str, item["quat"]))
            ET.SubElement(world, "geom", **attributes)
    if collision_mode == "shell_proxy":
        # Convex full-foot hulls overlap the same ankle assembly's shin hull in
        # the source standing pose. Exclude only these two documented self pairs;
        # all robot-obstacle contacts remain enabled. Revalidate extreme poses.
        contact = tree.find("contact")
        if contact is None:
            contact = ET.SubElement(tree, "contact")
        for side in ("left", "right"):
            ET.SubElement(contact, "exclude", name=f"proxy_ankle_assembly_{side}",
                          body1=f"{side}_knee_link", body2=f"{side}_ankle_roll_link")
    if probe:
        fixture = ET.SubElement(world, "body", name="qa_probe", mocap="true", pos="5 5 5")
        ET.SubElement(fixture, "geom", name="qa_probe_geom", type="sphere", size="0.008", rgba="1 0.3 0.05 1")
    return tree


def build_model(scene: dict | None = None, collision_mode: str = "native", probe: bool = False):
    tree = model_tree(scene, collision_mode, probe)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def collision_inventory(model) -> list[dict]:
    inventory = []
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if not name.startswith("robot__"):
            continue
        body_id = int(model.geom_bodyid[gid])
        body_name = model.body(body_id).name
        mesh_id = int(model.geom_dataid[gid])
        # SDF collision copies can reference the same anatomical shell mesh.
        # Keep head/hand identification independent of the collision algorithm.
        mesh_backed = model.geom_type[gid] in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_SDF)
        mesh_name = model.mesh(mesh_id).name if mesh_backed and mesh_id >= 0 else ""
        part, side = region_for(body_name, mesh_name)
        inventory.append({
            "geom_id": gid, "geom_name": name, "body_id": body_id, "body_name": body_name,
            "body_part": part, "side": side, "mesh_name": mesh_name,
            "collision_enabled": bool(model.geom_contype[gid] or model.geom_conaffinity[gid]),
            "type": mujoco.mjtGeom(int(model.geom_type[gid])).name,
            "size_m": model.geom_size[gid].tolist(),
            "local_position_m": model.geom_pos[gid].tolist(),
            "local_quaternion_wxyz": model.geom_quat[gid].tolist(),
            "mapping_resolution": "geom/link proxy; elbow/knee surface boundaries require calibrated sub-link masks",
        })
    return inventory


def compile_scenes(scenes: list[dict], output: Path, collision_mode: str = "shell_proxy") -> dict:
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for scene in scenes:
        destination = output / (scene["scene_id"] + ".xml")
        tree = model_tree(scene, collision_mode)
        ET.indent(tree, space="  ")
        ET.ElementTree(tree).write(destination, encoding="utf-8", xml_declaration=True)
        # Actual native model compilation, not only XML syntax checking.
        model = mujoco.MjModel.from_xml_path(str(destination))
        results.append({"scene_id": scene["scene_id"], "status": "compiled",
                        "nq": model.nq, "ngeom": model.ngeom, "rollout_status": "not_run"})
    report = {"mujoco_version": mujoco.__version__, "collision_mode": collision_mode,
              "compiled_scenes": len(results), "executed_task_rollouts": 0,
              "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "catalog_sha256": hashlib.sha256(json.dumps(scenes, sort_keys=True).encode()).hexdigest(),
              "model_source": json.loads((ASSET.parent / "MODEL_SOURCE.json").read_text(encoding="utf-8")),
              "dimensions": "proposed; clearance and motion feasibility not calibrated",
              "results": results}
    (output / "compile_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def render(model, data, path: Path, *, collision: bool = False, azimuth: float = 145,
           distance: float = 2.4, lookat=(0, 0, 0.75), elevation: float = -15):
    """Save an actual model rendering; no external viewer or server required."""
    import matplotlib.pyplot as plt
    camera = mujoco.MjvCamera()
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance
    camera.lookat[:] = lookat
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1
    options.geomgroup[2 if collision else 3] = 0
    with mujoco.Renderer(model, height=800, width=1000) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        pixels = renderer.render().copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, pixels)
    return pixels


def fixture_contacts(output: Path) -> dict:
    """Known shoulder cylinder touches: geometry QA only, never task contact rates."""
    from .logger import extract_contacts
    output.mkdir(parents=True, exist_ok=False)
    model, data = build_model(probe=True)
    probe_id = model.geom("qa_probe_geom").id
    target_ids = [item["geom_id"] for item in collision_inventory(model)
                  if item["collision_enabled"] and "shoulder_roll_link" in item["body_name"]]
    raw = []
    misses = []
    canonical = {}
    errors = []
    fixture_index = 0
    for gid in target_ids:
        radius, halfheight = model.geom_size[gid, :2]
        fixtures = []
        for z in (-halfheight * 0.6, 0, halfheight * 0.6):
            for theta in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                normal = np.array([np.cos(theta), np.sin(theta), 0.0])
                fixtures.append((normal * radius + [0, 0, z], normal))
        for sign in (-1, 1):
            for theta in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                fixtures.append((np.array([radius * 0.5 * np.cos(theta), radius * 0.5 * np.sin(theta), sign * halfheight]), np.array([0, 0, sign])))
        for transform_id, (translation, yaw) in enumerate(((np.array([0., 0., 0.]), 0.), (np.array([1.7, -1.2, 0.]), 0.7))):
            mujoco.mj_resetDataKeyframe(model, data, 0)
            data.qpos[:3] += translation
            data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            data.mocap_pos[0] = [5, 5, 5]
            mujoco.mj_forward(model, data)
            rotation = data.geom_xmat[gid].reshape(3, 3).copy()
            position = data.geom_xpos[gid].copy()
            for point_id, (surface_point, normal) in enumerate(fixtures):
                # Fixed pose collision test with 1 mm prescribed penetration, no integration.
                data.mocap_pos[0] = position + rotation @ (surface_point + normal * 0.007)
                mujoco.mj_forward(model, data)
                matches = [r for r in extract_contacts(model, data, geometry_only=True)
                           if {r["geom1_id"], r["geom2_id"]} == {gid, probe_id}]
                if not matches:
                    misses.append({"geom_id": gid, "transform_id": transform_id, "point_id": point_id})
                for contact in matches:
                    # Explicit geom-local coordinates, distinct from link-local coordinates.
                    local = rotation.T @ (np.asarray(contact["world_point_m"]) - position)
                    contact.update({"fixture_index": fixture_index, "target_geom_id": gid,
                                    "target_geom_name": model.geom(gid).name,
                                    "target_side": "left" if "left" in model.geom(gid).name else "right",
                                    "transform_id": transform_id, "probe_point_id": point_id,
                                    "point_geom_local_m": local.tolist(), "geometry_only": True})
                    raw.append(contact)
                    key = (gid, point_id)
                    if transform_id == 0:
                        canonical[key] = local
                    elif key in canonical:
                        errors.append(float(np.linalg.norm(local - canonical[key])))
                fixture_index += 1
    with (output / "raw_contacts.jsonl").open("w", encoding="utf-8") as stream:
        for record in raw:
            stream.write(json.dumps(record) + "\n")
    report = {"provenance": "controlled_geometry_fixture_not_navigation_trials",
              "collision_mode": "native_shoulder_cylinder", "attempted_fixture_poses": fixture_index,
              "raw_contact_records": len(raw), "missed_fixture_poses": misses,
              "matched_pose_comparisons": len(errors),
              "max_local_point_difference_m": max(errors) if errors else None,
              "passes_transform_check": bool(errors) and max(errors) < 1e-5 and not misses,
              "force_valid": False, "task_contact_rates_valid": False,
              "navigation_recommendations_valid": False,
              "note": "Balanced prescribed probes demonstrate coordinate mapping only; hotspot colors are not empirical placement evidence."}
    (output / "fixture_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
