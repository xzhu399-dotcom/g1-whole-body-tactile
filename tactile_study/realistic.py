"""Reproducible, contextual MuJoCo scene previews with unchanged study colliders.

The extra structure is visual-only, named decor__*, group 4, with both collision
masks zero. It makes the proposed scenes legible; it is not an added validated
task or a source of contact evidence. The original scene geoms remain physical.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .catalog import get_scenes
from .sim import model_tree


REPRESENTATIVES = {f"F{i:02d}": f"F{i:02d}-V01" for i in range(1, 13)}
REPRESENTATIVES["F05"] = "F05-V03"
REPRESENTATIVES["F07"] = "F07-V03"

PALETTE = {
    "concrete": (0.57, 0.59, 0.60, 1), "wall": (0.85, 0.84, 0.79, 1),
    "steel": (0.24, 0.29, 0.33, 1), "silver": (0.62, 0.67, 0.68, 1),
    "blue": (0.14, 0.33, 0.48, 1), "yellow": (0.97, 0.68, 0.12, 1),
    "orange": (0.89, 0.36, 0.12, 1), "rubber": (0.055, 0.063, 0.07, 1),
    "wood": (0.55, 0.35, 0.19, 1), "cardboard": (0.65, 0.47, 0.28, 1),
    "glass": (0.12, 0.24, 0.29, 1), "white": (0.92, 0.94, 0.92, 1),
}


def _values(values):
    return " ".join(f"{float(value):.9g}" for value in values)


def _yaw(angle):
    return (math.cos(angle / 2), 0, 0, math.sin(angle / 2))


class Decoration:
    def __init__(self, world):
        self.world = world
        self.count = 0

    def geom(self, name, kind, pos, size, color="steel", *, quat=None, fromto=None):
        self.count += 1
        attributes = {
            "name": f"decor__{name}__{self.count:03d}", "type": kind,
            "size": _values(size), "rgba": _values(PALETTE[color] if isinstance(color, str) else color),
            "contype": "0", "conaffinity": "0", "group": "4", "mass": "0",
        }
        if fromto is not None:
            attributes["fromto"] = _values(fromto)
        else:
            attributes["pos"] = _values(pos)
        if quat is not None:
            attributes["quat"] = _values(quat)
        return ET.SubElement(self.world, "geom", **attributes)

    def box(self, name, pos, half, color="steel", **kwargs):
        return self.geom(name, "box", pos, half, color, **kwargs)

    def rod(self, name, start, end, radius=0.018, color="steel"):
        return self.geom(name, "capsule", None, (radius,), color, fromto=tuple(start) + tuple(end))

    def cylinder(self, name, pos, radius, halfheight, color="steel", **kwargs):
        return self.geom(name, "cylinder", pos, (radius, halfheight), color, **kwargs)

    def crate(self, name, x, y, z, width=0.34, depth=0.28, height=0.3):
        self.box(name, (x, y, z), (width / 2, depth / 2, height / 2), "cardboard")
        self.box(name + "_tape_top", (x, y, z + height / 2 + 0.001), (width / 2, 0.024, 0.001), (0.78, 0.65, 0.43, 1))
        self.box(name + "_tape_front", (x - width / 2 - 0.001, y, z), (0.001, 0.024, height / 2), (0.78, 0.65, 0.43, 1))
        self.box(name + "_label", (x - width / 2 - 0.002, y + depth * 0.24, z + height * 0.16), (0.001, depth * 0.12, height * 0.14), "white")

    def floor_mark(self, x, y, length=0.45, width=0.025, color="yellow", yaw=0):
        self.box("floor_mark", (x, y, 0.0015), (length / 2, width / 2, 0.001), color, quat=_yaw(yaw))

    def rack(self, name, x, y, width=0.45, depth=0.75, height=1.8):
        for dx in (-width / 2, width / 2):
            for dy in (-depth / 2, depth / 2):
                self.box(name + "_upright", (x + dx, y + dy, height / 2), (0.025, 0.025, height / 2), "blue")
        levels = np.linspace(0.15, height - 0.05, 4)
        for index, level in enumerate(levels):
            self.box(name + "_shelf", (x, y, level), (width / 2, depth / 2, 0.025), "silver")
            if index < 3:
                self.crate(name + "_stock", x, y + 0.12, level + 0.19, width=0.30, depth=0.34, height=0.32)


def _set_core_colors(tree, scene):
    for item in scene["obstacles"]:
        geom = tree.find(f"./worldbody/geom[@name='scene__{item['role']}__{item['name']}']")
        if geom is None:
            continue
        name = item["name"]
        family = scene["family_id"]
        if item["role"] == "held_object":
            color = "cardboard"
        elif family in {"F01", "F09"}:
            color = "steel"
        elif family == "F02" or family == "F05":
            color = "concrete"
        elif family in {"F03", "F04"}:
            color = "wall" if "wall" in name else "white"
        elif family in {"F10", "F11"}:
            color = "wood" if item["role"] == "support" else "silver"
        elif family == "F12":
            color = "blue"
        elif family == "F08":
            color = "concrete"
        else:
            color = "blue"
        if any(term in name for term in ("lip", "crossbeam", "probe_block")):
            color = "orange"
        geom.set("rgba", _values(PALETTE[color]))


def embellish_tree(tree: ET.Element, scene: dict) -> ET.Element:
    """Return a deep-copied enhanced tree; core collision poses/masks stay intact."""
    tree = deepcopy(tree)
    asset = tree.find("asset")
    world = tree.find("worldbody")
    if asset is None or world is None:
        raise ValueError("Expected a complete MuJoCo model with asset/worldbody")
    visual = tree.find("visual")
    if visual is None:
        visual = ET.SubElement(tree, "visual")
    global_options = visual.find("global")
    if global_options is None:
        global_options = ET.SubElement(visual, "global")
    global_options.set("offwidth", "1600")
    global_options.set("offheight", "1100")
    ET.SubElement(visual, "headlight", ambient="0.30 0.30 0.30", diffuse="0.6 0.6 0.6", specular="0.10 0.10 0.10")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "rgba", haze="0.83 0.88 0.92 1")
    ET.SubElement(asset, "texture", name="context_sky", type="skybox", builtin="gradient", rgb1="0.77 0.84 0.90", rgb2="0.95 0.96 0.97", width="512", height="3072")
    ET.SubElement(asset, "texture", name="context_floor", type="2d", builtin="checker", rgb1="0.59 0.62 0.64", rgb2="0.64 0.66 0.67", mark="edge", markrgb="0.54 0.57 0.59", width="512", height="512")
    ET.SubElement(asset, "material", name="context_floor_mat", texture="context_floor", texrepeat="8 8", texuniform="true", reflectance="0.03", shininess="0.08", specular="0.15")
    floor = world.find("geom[@name='world_floor']")
    if floor is not None:
        floor.set("material", "context_floor_mat")
        floor.set("rgba", "1 1 1 1")
    for light in list(world.findall("light")):
        world.remove(light)
    ET.SubElement(world, "light", name="context_key", pos="-3 -4 7", dir="0.35 0.5 -1", directional="true", castshadow="true", diffuse="0.72 0.70 0.66", specular="0.25 0.25 0.25")
    ET.SubElement(world, "light", name="context_fill", pos="2 4 4", dir="-0.2 -0.4 -1", directional="true", castshadow="false", diffuse="0.30 0.34 0.39")
    _set_core_colors(tree, scene)
    d = Decoration(world)
    family = scene["family_id"]

    # Background ends beyond all task geometry. There is no invisible physical wall.
    background_x = 3.5 if family != "F08" else -2.8
    d.box("background_wall", (background_x, 0.6, 1.35), (0.06, 2.5, 1.35), "wall")
    for y in (-1.6, 0, 1.6):
        d.box("wall_joint", (background_x - (0.065 if family != "F08" else -0.065), y, 1.35), (0.002, 0.006, 1.35), "concrete")

    if family == "F01":
        d.box("vehicle_body", (1.65, 0, 0.96), (1.04, 0.69, 0.22), "blue")
        d.box("vehicle_hood", (0.94, 0, 1.20), (0.32, 0.67, 0.035), "blue")
        d.box("vehicle_cabin", (1.77, 0, 1.39), (0.40, 0.58, 0.21), "blue")
        for y in (-0.588, 0.588):
            d.box("side_window", (1.77, y, 1.43), (0.34, 0.007, 0.13), "glass")
            d.box("door_handle", (1.97, y * 1.12, 1.04), (0.07, 0.012, 0.012), "silver")
        d.box("windshield", (1.362, 0, 1.43), (0.008, 0.52, 0.14), "glass")
        for x in (0.81, 2.49):
            for y in (-0.76, 0.76):
                wheel_q = (math.sqrt(0.5), math.sqrt(0.5), 0, 0)
                d.cylinder("tire", (x, y, 0.34), 0.33, 0.105, "rubber", quat=wheel_q)
                d.cylinder("wheel_hub", (x, y + (0.109 if y > 0 else -0.109), 0.34), 0.20, 0.012, "silver", quat=wheel_q)
        for y in (-0.46, 0.46):
            d.box("headlamp", (0.601, y, 0.97), (0.006, 0.12, 0.06), (0.96, 0.91, 0.69, 1))
        d.box("bumper", (0.59, 0, 0.78), (0.04, 0.69, 0.045), "rubber")
        d.floor_mark(1.65, -1.11, 2.8)
        d.floor_mark(1.65, 1.11, 2.8)
    elif family == "F02":
        for side in (-1, 1):
            for index in range(6):
                x = 0.9 + index * 0.28
                y = side * (0.61 + 0.10 * (index % 2))
                d.box("fallen_concrete", (x, y, 0.08 + 0.04 * (index % 3)), (0.16, 0.12, 0.08 + 0.04 * (index % 3)), "concrete", quat=_yaw(0.28 * index))
                if index % 2:
                    d.rod("exposed_rebar", (x - 0.08, y, 0.18), (x + 0.16, y + side * 0.08, 0.29), 0.006, "steel")
        d.box("rear_slab", (2.38, 0.68, 0.70), (0.14, 0.18, 0.70), "concrete", quat=_yaw(-0.19))
        for x in (0.9, 1.4, 1.9, 2.4):
            for y in (-0.398, 0.398):
                d.box("formwork_joint", (x, y, 0.65), (0.003, 0.002, 0.64), "steel")
    elif family == "F03":
        d.box("upper_guide_wall", (1.4, 0.5, 1.67), (1.1, 0.05, 0.47), "wall")
        d.box("wall_baseboard", (1.4, 0.444, 0.055), (1.1, 0.008, 0.055), "white")
        d.box("wall_dado", (1.4, 0.443, 0.80), (1.1, 0.006, 0.025), "blue")
        d.box("electrical_panel", (1.95, 0.437, 1.12), (0.11, 0.012, 0.13), "silver")
        d.box("panel_label", (1.95, 0.423, 1.16), (0.07, 0.001, 0.025), "white")
        for x in (0.55, 1.3, 2.05):
            d.floor_mark(x, -0.35, 0.35, 0.02, "white")
    elif family == "F04":
        for sign in (-1, 1):
            d.box("door_wall", (1.4, sign * 1.08, 1.10), (0.085, 0.58, 1.10), "wall")
            d.box("door_trim", (1.299, sign * 0.50, 0.80), (0.018, 0.035, 0.80), "white")
            d.box("wall_baseboard", (1.30, sign * 1.08, 0.06), (0.018, 0.58, 0.06), "white")
        d.box("above_door", (1.4, 0, 1.89), (0.085, 0.50, 0.31), "wall")
        d.box("door_top_trim", (1.299, 0, 1.60), (0.018, 0.535, 0.03), "white")
        d.box("room_number_plate", (1.294, -0.72, 1.36), (0.009, 0.09, 0.05), "blue")
        d.floor_mark(1.03, 0, 0.50, 0.018, "yellow", yaw=math.pi / 2)
    elif family == "F05":
        d.box("landing_platform", (2.02, 0, 0.15), (0.32, 0.50, 0.15), "concrete")
        for x, height in ((0.82, 0.88), (1.25, 1.02), (1.67, 1.16), (2.30, 1.16)):
            d.rod("stair_baluster", (x, 0.59, max(0.02, height - 0.85)), (x, 0.59, height), 0.018, "silver")
        d.rod("stair_handrail", (0.72, 0.59, 0.85), (1.67, 0.59, 1.16), 0.026, "blue")
        d.rod("landing_handrail", (1.67, 0.59, 1.16), (2.36, 0.59, 1.16), 0.026, "blue")
        for x, z in ((0.803, 0.1005), (1.103, 0.2005), (1.403, 0.3005)):
            d.box("step_nosing_stripe", (x + 0.024, 0, z), (0.022, 0.49, 0.001), "yellow")
    elif family == "F06":
        # The catalog's box is a static carried-pose proxy, not a simulated grasp.
        for y in (-0.07, 0.07):
            d.box("payload_tape", (0.32, y, 1.061), (0.22, 0.018, 0.001), (0.82, 0.68, 0.43, 1))
        d.box("payload_label", (0.542, -0.10, 0.90), (0.001, 0.09, 0.06), "white")
        d.rack("storage", 2.45, 0.95, width=0.55, depth=0.75, height=1.75)
        d.crate("floor_carton", 1.85, -0.85, 0.20, width=0.45, depth=0.42, height=0.4)
        for x in (0.60, 1.10, 1.60):
            d.floor_mark(x, -0.47, 0.30, 0.018, "white")
    elif family == "F07":
        d.rack("left_storage", 2.10, 1.12, width=0.60, depth=0.65, height=1.82)
        d.rack("right_storage", 2.70, -1.0, width=0.55, depth=0.65, height=1.62)
        d.crate("aisle_stock", 2.45, 0.56, 0.16)
        for x in (0.60, 1.3, 2.0):
            d.floor_mark(x, -0.80, 0.50, 0.025)
        for geom in world.findall("geom"):
            if geom.get("name", "").startswith("scene__") and geom.get("type") == "cylinder":
                pos = list(map(float, geom.get("pos").split()))
                size = list(map(float, geom.get("size").split()))
                for z in (0.15, 0.48):
                    d.cylinder("column_band", (pos[0], pos[1], z), size[0] + 0.001, 0.026, "yellow")
    elif family == "F08":
        for y in (-0.57, 0.57):
            d.box("docking_bumper", (-1.232, y, 0.42), (0.014, 0.05, 0.32), "rubber")
        d.box("dock_frame", (-1.29, 0, 1.37), (0.08, 0.72, 0.06), "steel")
        for y in (-0.75, 0.75):
            d.floor_mark(-0.62, y, 1.65, 0.04)
        d.floor_mark(-1.0, 0, 1.46, 0.04, yaw=math.pi / 2)
        d.box("bay_signal", (-1.19, -0.58, 1.15), (0.025, 0.05, 0.08), "steel")
        d.cylinder("bay_green_light", (-1.159, -0.58, 1.17), 0.025, 0.006, (0.1, 0.65, 0.28, 1), quat=(math.sqrt(0.5), 0, math.sqrt(0.5), 0))
    elif family == "F09":
        for x in (0.9, 2.1):
            for y in (-0.73, 0.73):
                d.box("overhang_post", (x, y, 0.53), (0.035, 0.035, 0.53), "blue")
        for y in (-0.42, -0.12, 0.18, 0.45):
            d.rod("service_pipe", (0.95, y, 1.17), (2.07, y, 1.17), 0.055, "silver")
        for y in (-0.74, 0.74):
            d.floor_mark(1.5, y, 1.55)
        for i in range(8):
            d.box("roof_edge_hazard", (0.897, -0.55 + i * 0.16, 1.015), (0.004, 0.055, 0.055), "yellow" if i % 2 == 0 else "rubber")
    elif family == "F10":
        for y in (-0.45, 0.45):
            d.box("shelf_side", (1.18, y, 0.75), (0.40, 0.025, 0.75), "blue")
        for z in (0.15, 0.40, 1.45):
            d.box("extra_shelf", (1.18, 0, z), (0.40, 0.45, 0.022), "silver")
        for index in range(4):
            d.box("file_binder", (1.20, -0.28 + index * 0.16, 1.31), (0.21, 0.055, 0.12), "blue" if index % 2 else "wood")
        d.crate("bottom_bin", 1.16, 0.13, 0.27, width=0.44, depth=0.46, height=0.18)
        d.box("shelf_label", (0.774, 0, 0.70), (0.002, 0.12, 0.023), "white")
    elif family == "F11":
        for x in (0.65, 1.05):
            for y in (0.04, 0.40):
                d.box("bench_leg", (x, y, 0.34), (0.025, 0.025, 0.34), "steel")
        d.box("bench_lower_shelf", (0.85, 0.22, 0.20), (0.25, 0.22, 0.02), "silver")
        d.box("workbench_back_panel", (1.15, 0.22, 1.05), (0.025, 0.44, 0.31), "blue")
        for y in (-0.1, 0.1, 0.3, 0.5):
            d.rod("tool_hook", (1.115, y, 1.12), (1.05, y, 1.12), 0.008, "silver")
        d.rack("equipment_rack", 2.0, 1.0, width=0.5, depth=0.7, height=1.6)
    elif family == "F12":
        for y in (-0.67, 0.77):
            d.box("door_frame_post", (1.42, y, 0.81), (0.075, 0.065, 0.81), "white")
        d.box("door_frame_lintel", (1.42, 0.05, 1.64), (0.075, 0.78, 0.04), "white")
        for y in (-1.17, 1.27):
            d.box("door_side_wall", (1.42, y, 1.08), (0.07, 0.43, 1.08), "wall")
        d.box("door_upper_wall", (1.42, 0.05, 1.91), (0.07, 0.78, 0.23), "wall")
        leaf = scene["obstacles"][0]
        pos = np.asarray(leaf["pos"])
        angle = 2 * math.atan2(leaf["quat"][3], leaf["quat"][0])
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        handle = pos + rotation @ np.array([-0.065, -0.31, 0.06])
        d.rod("door_handle", handle + rotation @ np.array([0, -0.065, 0]), handle + rotation @ np.array([0, 0.065, 0]), 0.015, "silver")
        for z in (0.20, 1.18):
            hinge = pos + rotation @ np.array([0, 0.45, z - 0.7])
            d.cylinder("door_hinge", hinge, 0.022, 0.055, "silver")
    else:
        raise ValueError(f"Unknown family {family}")
    return tree


def build_realistic_tree(scene: dict, collision_mode: str = "shell_proxy") -> ET.Element:
    return embellish_tree(model_tree(scene, collision_mode), scene)


def _font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def _camera(family):
    settings = {
        "F01": ((1.10, 0, 0.72), 4.50, 45, -12),
        "F02": ((1.08, 0, 0.65), 3.85, 45, -24),
        "F03": ((1.10, 0.12, 0.83), 3.75, 45, -20),
        "F04": ((0.96, 0, 0.88), 4.0, 35, -18),
        "F05": ((1.05, 0, 0.70), 3.70, 40, -22),
        "F06": ((0.95, 0, 0.72), 3.70, 40, -20),
        "F07": ((1.25, 0, 0.80), 4.75, 45, -24),
        "F08": ((-0.62, 0, 0.72), 3.60, 145, -20),
        "F09": ((1.08, 0, 0.72), 3.90, 45, -18),
        "F10": ((0.72, 0, 0.74), 3.45, 35, -18),
        "F11": ((0.80, 0.20, 0.75), 3.50, 45, -22),
        "F12": ((0.95, 0.10, 0.87), 4.00, 35, -18),
    }
    lookat, distance, azimuth, elevation = settings[family]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def render_scene(tree, scene, destination, *, width=1400, height=900):
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    options = mujoco.MjvOption()
    options.geomgroup[:] = 1
    options.geomgroup[3] = 0
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(data, camera=_camera(scene["family_id"]), scene_option=options)
        pixels = renderer.render().copy()
    canvas = Image.new("RGB", (width, height + 134), (247, 249, 251))
    canvas.paste(Image.fromarray(pixels), (0, 92))
    draw = ImageDraw.Draw(canvas)
    title = f"{scene['family_id']}  |  {scene['family_name']}"
    draw.text((32, 16), title, fill=(24, 40, 54), font=_font(31, True))
    draw.text((34, 56), f"{scene['scene_id']}  /  {scene['name']}  /  proposed geometry", fill=(77, 96, 112), font=_font(20))
    note = "SCENE PREVIEW  |  G1 standing for scale; no task rollout  |  Context details are visual-only"
    if scene["family_id"] == "F06":
        note = "SCENE PREVIEW  |  Box is a static pose proxy; no grasp or carry executed  |  Context details are visual-only"
    if scene["family_id"] == "F12":
        note = "SCENE PREVIEW  |  Door is a fixed snapshot; hinge dynamics not yet implemented  |  Context details are visual-only"
    draw.text((30, height + 103), note, fill=(81, 93, 103), font=_font(18))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return model


def generate(output: Path, models: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    scenes = {scene["scene_id"]: scene for scene in get_scenes()}
    metadata = []
    for family, scene_id in REPRESENTATIVES.items():
        scene = scenes[scene_id]
        tree = build_realistic_tree(scene)
        ET.indent(tree, space="  ")
        xml_path = models / f"{family}_{scene_id}.xml"
        ET.ElementTree(tree).write(xml_path, encoding="utf-8", xml_declaration=True)
        image_path = output / f"{family}_{scene_id}.png"
        model = render_scene(tree, scene, image_path)
        decorative = [geom for geom in tree.findall("./worldbody/geom") if geom.get("name", "").startswith("decor__")]
        metadata.append({
            "family_id": family, "scene_id": scene_id, "family_name": scene["family_name"],
            "image": image_path.name, "model": str(xml_path.resolve()),
            "model_sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
            "compiled_ngeom": model.ngeom, "decorative_geoms": len(decorative),
            "decorative_collision": False, "decorative_group": 4,
            "original_experiment_colliders_preserved": True,
            "robot_self_collision_exclusions": [dict(exclusion.attrib) for exclusion in tree.findall("./contact/exclude")],
            "executed_task_rollouts": 0, "robot_pose": "upstream standing keyframe at origin",
            "limitations": ["Scene dimensions uncalibrated", "Decorative details affect rendering/visibility, not contact physics", "No controller or motion capability is established by this image"],
        })
        print(f"Rendered {family}: {scene_id}", flush=True)
    tile_w, tile_h = 700, 517
    sheet = Image.new("RGB", (tile_w * 3, tile_h * 4), "white")
    for index, row in enumerate(metadata):
        with Image.open(output / row["image"]) as frame:
            thumb = frame.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, ((index % 3) * tile_w, (index // 3) * tile_h))
    sheet.save(output / "all_groups.png")
    report = {"mujoco_version": mujoco.__version__, "scene_images": 12,
              "source_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sim_sha256": hashlib.sha256(Path(__file__).with_name("sim.py").read_bytes()).hexdigest(),
              "scope": "Enhanced scene previews; fixed task geometry with explicitly visual-only context", "scenes": metadata}
    (output / "gallery_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Enhanced scene gallery", "", "Twelve actual MuJoCo renderings, one per task family. These are geometry previews, not executed task results.", "",
             "Original experiment colliders remain at the catalog poses/dimensions. Added contextual structures are named `decor__*`, rendered in group 4, and have zero collision masks. They can affect camera images but do not add contact physics. Enable and validate any needed physical detail before using it as a task obstacle.", "",
             "The G1 uses its standing keyframe. The box is a fixed pose proxy; the door is a fixed snapshot. No crawl, carry or door action is claimed.", ""]
    for row in metadata:
        lines += [f"## {row['family_id']} — {row['family_name']}", "", f"![{row['scene_id']}]({row['image']})", ""]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("study/realistic_gallery"))
    parser.add_argument("--models", type=Path, default=Path("study/realistic_scenes"))
    args = parser.parse_args()
    report = generate(args.output, args.models)
    print(json.dumps({"scene_images": report["scene_images"], "output": str(args.output), "models": str(args.models)}, indent=2))


if __name__ == "__main__":
    main()
