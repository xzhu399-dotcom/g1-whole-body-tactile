"""Seven new tactile-navigation families, with public prior maps kept separate.

Construction is not motion execution. The prior has nominal geometry and an
uncertain initial pose; exact simulator pose, contact counterpart IDs and the
actual scene registration are evaluator-only information.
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

from ..occluded_scene import (CAMERA_FORWARD, CAMERA_NAME, CAMERA_POSITION,
    CAMERA_XYAXES, COVER_DISTANCE, COVER_GROUP, COVER_HALF_SIZE, COVER_NAME,
    camera_metadata)
from ..sim import model_tree, ASSET


FAMILIES = (
    {"id": "W01", "action_group": "walking", "name": "Raised-hand wall following around a corner",
     "motion": "Raise hands, establish light wall touch, walk while probing, turn with the corner, reacquire the next wall segment.",
     "touch": "Hand/body surface position and contact normal update map-relative pose; sustained contact and loss of contact distinguish inside and outside corners.",
     "controller_requirement": "Qualified walking with active arms, compliant hand contact, yaw turning and contact-based localization."},
    {"id": "W02", "action_group": "walking", "name": "Localize in a room and find its exit",
     "motion": "Orient from the prior map, deliberately touch useful boundaries, approach the entrance, feel its jambs and walk fully outside.",
     "touch": "Wall and jamb contacts correct uncertain pose; probing resolves whether the body is aligned with the opening.",
     "controller_requirement": "Qualified walking/turning with a belief-based route to the mapped entrance; no ground-truth pose feedback."},
    {"id": "W03", "action_group": "walking", "name": "Probe and walk up a staircase",
     "motion": "Approach slowly, probe riser and tread with the leading foot, establish support, transfer weight, then repeat for at least three steps.",
     "touch": "Foot, ankle and optional handrail contacts identify tread height/edge and support before weight transfer. Support contact is task evidence.",
     "controller_requirement": "Qualified stair/foot-probe controller and contact-aware support-state estimation; flat walking alone is insufficient."},
    {"id": "W04", "action_group": "walking", "name": "Navigate between room locations through clutter",
     "motion": "Plan from the prior, walk with raised protective hands, touch informative obstacles, turn or sidestep and relocalize toward the target.",
     "touch": "Contacts update pose and local geometry discrepancy; the route is revised when a mapped clearance is uncertain or blocked.",
     "controller_requirement": "Qualified walking/turning/active-arm probing and belief-space obstacle navigation."},
    {"id": "C01", "action_group": "crawling_low_posture", "name": "Crawl beneath a raised rescue vehicle",
     "motion": "Approach upright, lower into supported crawling, feel the underbody and sides, crawl through, then stand after clearing the rear.",
     "touch": "Knee/forearm/hand support and head/back/shoulder clearance contacts constrain body pose under the vehicle.",
     "controller_requirement": "Qualified stand-to-crawl, supported crawl and crawl-to-stand control; vehicle clearance is not enlarged to fit upright walking."},
    {"id": "C02", "action_group": "crawling_low_posture", "name": "Duck under an overhead obstruction",
     "motion": "Probe overhead clearance, crouch or bend without kneeling, walk under the obstruction and return upright after the far edge.",
     "touch": "Head/back/shoulder contact regulates clearance and posture; foot support remains recorded independently.",
     "controller_requirement": "Qualified variable-height walking and upper-body posture control; this task does not permit full crawling as its intended solution."},
    {"id": "C03", "action_group": "crawling_low_posture", "name": "Change posture through a tight bar passage",
     "motion": "Probe the first bar, lower posture, crawl through the low section, change lateral alignment around an offset post, and crouch/stand when clearance increases.",
     "touch": "Distributed body clearance and support contacts select posture and localization corrections; required checkpoints prevent bypass around the bars.",
     "controller_requirement": "Qualified crawl/crouch transitions with contact-aware whole-body clearance control and constrained-route planning."},
)
FAMILY_IDS = tuple(f["id"] for f in FAMILIES)
COLORS = {"wall": (.69, .73, .75, 1), "fixture": (.81, .40, .14, 1),
          "step": (.44, .52, .59, 1), "rail": (.85, .67, .20, 1),
          "vehicle": (.15, .36, .52, 1), "rubber": (.055, .06, .065, 1)}


def _box(name, pos, size, color="fixture", role="obstacle", yaw=0.):
    result = {"name": name, "kind": "box", "pos": list(pos), "size": list(size),
              "rgba": list(COLORS.get(color, color)), "role": role}
    if yaw:
        result["quat"] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    return result


def _cylinder(name, pos, radius, half_height, color="fixture", quat=None, role="obstacle"):
    result = {"name": name, "kind": "cylinder", "pos": list(pos), "size": [radius, half_height],
              "rgba": list(COLORS.get(color, color)), "role": role}
    if quat is not None:
        result["quat"] = list(quat)
    return result


def _segment(name, start, end, *, width=.09, height=1.65, color="wall"):
    start, end = np.asarray(start, float), np.asarray(end, float)
    delta = end-start
    return _box(name, [*((start+end)/2), height/2], [float(np.linalg.norm(delta))/2, width/2, height/2],
                color, yaw=float(math.atan2(delta[1], delta[0])))


def _room(length, half_width, *, entrance_y=None, entrance_width=.90, height=2.05):
    thickness = .10
    obstacles = [_box("room_rear_wall", [-.70-thickness/2, 0, height/2], [thickness/2, half_width+thickness, height/2], "wall")]
    for side in (-1, 1):
        obstacles.append(_box(f"room_side_{side}", [(length-.70)/2, side*(half_width+thickness/2), height/2],
                              [(length+.70)/2+thickness, thickness/2, height/2], "wall"))
    if entrance_y is None:
        obstacles.append(_box("room_far_wall", [length+thickness/2, 0, height/2], [thickness/2, half_width+thickness, height/2], "wall"))
    else:
        lo, hi = entrance_y-entrance_width/2, entrance_y+entrance_width/2
        for name, a, b in (("negative", -half_width-thickness, lo), ("positive", hi, half_width+thickness)):
            obstacles.append(_box(f"exit_{name}_jamb", [length+thickness/2, (a+b)/2, height/2], [thickness/2, (b-a)/2, height/2], "wall"))
        obstacles.append(_box("exit_lintel", [length+thickness/2, entrance_y, 1.90], [thickness/2, entrance_width/2, .15], "wall"))
    return obstacles


def _corridor(length, half_width, height=1.65):
    return [_box(f"corridor_side_{side}", [(length-.65)/2, side*(half_width+.05), height/2],
                 [(length+.65)/2, .05, height/2], "wall") for side in (-1, 1)]


def _nominal(family_id, variant):
    i = variant-1
    family = next(f for f in FAMILIES if f["id"] == family_id)
    result = {"scene_id": f"{family_id}-V{variant:02d}", "family_id": family_id,
              "family_name": family["name"], "action_group": family["action_group"], "variant": variant,
              "required_motion": family["motion"], "tactile_decision": family["touch"],
              "controller_requirement": family["controller_requirement"], "start_pose": [0., 0., 0.],
              "goal": {}, "checkpoints": [], "motion_regions": [], "topology_hint": [],
              "supports_must_be_retained": family_id in ("W03", "C01", "C02", "C03")}
    if family_id == "W01":
        turn = 1 if i % 2 == 0 else -1
        corner_x = 1.35+.13*(i//2)
        wall_y = .45+.025*(i % 3)
        after = 1.25+.10*((i+2) % 5)
        corner = [corner_x, wall_y]
        end = [corner_x, wall_y+turn*after]
        result["obstacles"] = [_segment("wall_before_corner", [-.5-.05*i, wall_y], corner),
                                 _segment("wall_after_corner", corner, end)]
        clearance = .44
        turn_point = [corner_x+turn*clearance, wall_y-clearance]
        goal = [corner_x+turn*clearance, end[1]-turn*.10]
        result.update(goal={"kind": "pose_region", "center_xy": goal, "radius_m": .22,
                            "heading_rad": turn*math.pi/2, "heading_tolerance_rad": .30},
                      topology_hint=[[0., 0.], turn_point, goal],
                      corner={"point_xy": corner, "bend_direction": "left" if turn > 0 else "right",
                              "bend_angle_rad": turn*math.pi/2, "wall_side_at_start": "left", "segment_length_after_m": after},
                      varied_feature=f"{'Left/outside' if turn > 0 else 'Right/inside'} corner; x={corner_x:.2f}m, wall y={wall_y:.2f}m, second segment={after:.2f}m",
                      structural_constraint="Goal requires an approximately 90 degree body-heading turn after wall following; fixed-heading lateral translation is not a completed W01 action.")
    elif family_id == "W02":
        length, half = 3.5+.10*(i % 5), 1.55+.08*(i//5)
        ey = (-1 if i % 2 else 1)*(.50+.10*(i % 3))
        width = .85+.03*(i % 5)
        result["obstacles"] = _room(length, half, entrance_y=ey, entrance_width=width)
        start = [.15+.14*(i % 4), -.55+.16*(i % 7), (-.6, .4, 1., -.9, 0.)[i % 5]]
        goal = [length+.65, ey]
        result.update(start_pose=start, goal={"kind": "exterior_exit", "center_xy": goal, "radius_m": .32,
                      "plane_point_xy": [length+.10, ey], "outward_normal_xy": [1., 0.],
                      "opening_width_m": width, "whole_body_clearance_m": .02},
                      topology_hint=[start[:2], [length-.55, ey], goal], room_interior_bounds_xy_m=[[-.7, length], [-half, half]],
                      varied_feature=f"Start({start[0]:.2f},{start[1]:.2f}), heading{start[2]:.2f}rad; exit y={ey:.2f}m,width={width:.2f}m",
                      structural_constraint="Closed room boundaries have exactly one ground-level exterior opening; whole-body crossing is required.")
    elif family_id == "W03":
        count, rise, tread = 3+i % 3, .10+.012*(i % 5), .28+.015*(i//3)
        half, first = .58, .90+.03*(i % 3)
        obstacles = []
        for step in range(count):
            h = (step+1)*rise
            obstacles.append(_box(f"stair_{step+1}", [first+(step+.5)*tread, 0, h/2], [tread/2, half, h/2], "step", role="support"))
        end = first+count*tread
        obstacles.append(_box("upper_landing", [end+.65, 0, count*rise/2], [.65, half, count*rise/2], "step", role="support"))
        # Tall side stringers make walking around the stairs fail the task route.
        obstacles += _corridor(end+1.3, half, height=max(1.65, count*rise+.95))
        rail_z = count*rise+.80
        for side in (-1, 1):
            obstacles.append(_box(f"handrail_{side}", [(first+end+1.3)/2, side*.49, rail_z], [(end+1.3-first)/2, .025, .025], "rail"))
        goal = [end+.85, 0.]
        result.update(obstacles=obstacles, goal={"kind": "upper_landing", "center_xy": goal, "radius_m": .22,
                      "support_height_m": count*rise, "minimum_base_height_m": count*rise+.40},
                      topology_hint=[[0., 0.], [first-.30, 0.], goal],
                      staircase={"step_count": count, "rise_m": rise, "tread_m": tread, "width_m": 2*half,
                                 "first_riser_x_m": first, "landing_height_m": count*rise},
                      checkpoints=[{"name": f"tread_{n+1}", "kind": "foot_support", "center_xy": [first+(n+.5)*tread,0.],
                                    "height_m": (n+1)*rise, "half_extent_xy": [tread/2,half]} for n in range(count)],
                      varied_feature=f"{count}steps; rise={rise:.3f}m,tread={tread:.3f}m,first riser x={first:.2f}m",
                      structural_constraint="Reach the elevated landing after contact-confirmed tread progression; neither walking beside the staircase nor a base-XY-only crossing counts.")
    elif family_id == "W04":
        length, half = 4.1+.08*(i % 5), 1.65+.06*(i//5)
        sign = 1 if i % 2 == 0 else -1
        obstacles = _room(length, half)
        obstacles += [_box("cabinet", [1.2+.04*i, sign*.30, .65], [.32, .38+.02*(i % 3), .65]),
                      _cylinder("round_post", [2.35+.03*(i % 3), -sign*.48, .70], .17+.01*(i % 3), .70),
                      _box("offset_shelf", [3.05+.04*(i % 5), sign*.68, .83], [.30,.26,.83], yaw=sign*(.12+.025*i))]
        start = [.05, -sign*.38, sign*.12]
        goal = [length-.50, -sign*.55]
        result.update(obstacles=obstacles, start_pose=start, goal={"kind": "position_region", "center_xy": goal,"radius_m":.24},
                      topology_hint=[start[:2], [.65,-sign*.65], [1.9,-sign*.80], [2.65,sign*.25], goal],
                      room_interior_bounds_xy_m=[[-.7,length],[-half,half]],
                      varied_feature=f"Mirrored clutter side={sign:+d}; cabinet x={1.2+.04*i:.2f}m, rotated shelf and varying post radius",
                      structural_constraint="Start and target are inside the same enclosed cluttered room. The straight start-target segment is obstructed by physical furniture.")
    elif family_id == "C01":
        clearance = .48+.018*i
        front, length, half_width = 1.0+.025*(i % 3), 3.25+.05*(i % 4), .86+.015*(i % 3)
        rear, center = front+length, front+length/2
        obstacles = _corridor(rear+1.0, half_width+.09, height=1.95)
        # A raised off-road/rescue-vehicle fixture, not a dimensional claim about any production car.
        obstacles += [_box("vehicle_underbody", [center,0,clearance+.10], [length/2,half_width,.10], "vehicle"),
                      _box("vehicle_hood", [front+.47,0,clearance+.42], [.47,half_width,.22], "vehicle"),
                      _box("vehicle_rear_body", [rear-.42,0,clearance+.43], [.42,half_width,.23], "vehicle"),
                      _box("vehicle_cabin", [center+.05,0,clearance+.70], [.83,half_width-.10,.43], "vehicle"),
                      _box("vehicle_windshield", [center-.69,0,clearance+.87], [.035,half_width-.12,.22], (.12,.20,.25,1), yaw=0.)]
        wheel_r = .42+.01*(i % 3)
        wheel_q = [math.sqrt(.5), math.sqrt(.5),0.,0.]
        for axle,x in (("front",front+.55),("rear",rear-.55)):
            for side in (-1,1):
                obstacles.append(_cylinder(f"wheel_{axle}_{side}", [x,side*(half_width-.03),wheel_r],wheel_r,.115,"rubber",wheel_q))
        goal = [rear+.65,0.]
        result.update(obstacles=obstacles, goal={"kind":"position_region","center_xy":goal,"radius_m":.25,"final_posture":"upright"},
                      topology_hint=[[0.,0.],[front-.45,0.],[center,0.],goal],
                      vehicle={"underbody_clearance_m":clearance,"length_m":length,"width_m":2*half_width,
                               "fixture_type":"parameterized raised rescue/off-road vehicle; not calibrated production-car CAD"},
                      checkpoints=[{"name":"under_vehicle","kind":"low_passage","plane_x_m":center,"y_interval_m":[-.50,.50],
                                    "maximum_robot_surface_z_m":clearance-.01,"required_posture":"supported_crawl"}],
                      motion_regions=[{"x_interval_m":[front,rear],"clearance_m":clearance,"posture":"crawl"}],
                      varied_feature=f"Underbody={clearance:.3f}m, vehicle length={length:.2f}m, wheelbase/width vary",
                      structural_constraint="Side boundaries leave no humanoid-width path around the vehicle; the mandatory underbody checkpoint requires low passage, then upright recovery outside.")
    elif family_id == "C02":
        clearance, first, span = .88+.022*i, 1.2+.03*(i % 4), .65+.07*(i % 3)
        half, end = .64, first+span
        obstacles = _corridor(end+1.4,half)
        obstacles += [_box("overhead_duct", [(first+end)/2,0,clearance+.15], [span/2,half+.10,.15]),
                      _box("duct_left_support",[(first+end)/2,half+.025,clearance/2],[span/2,.045,clearance/2],"wall"),
                      _box("duct_right_support",[(first+end)/2,-half-.025,clearance/2],[span/2,.045,clearance/2],"wall")]
        goal = [end+.95,0.]
        result.update(obstacles=obstacles,goal={"kind":"position_region","center_xy":goal,"radius_m":.24,"final_posture":"upright"},
                      topology_hint=[[0.,0.],[first-.45,0.],goal],
                      checkpoints=[{"name":"duck_under_duct","kind":"low_passage","plane_x_m":(first+end)/2,
                                    "y_interval_m":[-.43,.43],"maximum_robot_surface_z_m":clearance-.01,"required_posture":"crouch_no_kneeling"}],
                      motion_regions=[{"x_interval_m":[first,end],"clearance_m":clearance,"posture":"crouch_no_kneeling"}],
                      varied_feature=f"Duct clearance={clearance:.3f}m,length={span:.2f}m,entry x={first:.2f}m",
                      structural_constraint="Duct joins side supports and corridor boundaries; its checkpoint must be traversed in crouched walking, not a full crawl or an outside bypass.")
    else:
        sign = 1 if i % 2 == 0 else -1
        low, high = .57+.012*(i % 5), .96+.025*(i//2)
        half, end = .68, 4.65+.04*(i % 4)
        obstacles = _corridor(end,half,height=1.8)
        obstacles += [_box("low_crossbar",[1.25+.025*i,0,low+.06],[.15,half+.08,.06]),
                      _box("overhead_slab",[2.05+.02*i,0,low+.18],[.37,half+.08,.18]),
                      _cylinder("offset_vertical_bar",[2.85+.025*(i % 3),sign*.24,.73],.09,.73),
                      _box("higher_crossbar",[3.6+.025*(i % 4),0,high+.06],[.13,half+.08,.06]),
                      _box("narrow_side_rail",[3.22,-sign*.57,.48],[.43,.07,.10],"rail")]
        goal = [end-.18,0.]
        result.update(obstacles=obstacles,goal={"kind":"position_region","center_xy":goal,"radius_m":.22,"final_posture":"upright"},
                      topology_hint=[[0.,0.],[1.1,0.],[2.35,-sign*.25],[3.25,-sign*.23],goal],
                      checkpoints=[{"name":"low_bar_section","kind":"low_passage","plane_x_m":1.8+.02*i,
                                    "y_interval_m":[-.43,.43],"maximum_robot_surface_z_m":low-.01,"required_posture":"supported_crawl"},
                                   {"name":"higher_bar_section","kind":"low_passage","plane_x_m":3.6+.025*(i % 4),
                                    "y_interval_m":[-.43,.43],"maximum_robot_surface_z_m":high-.01,"required_posture":"crouch"}],
                      motion_regions=[{"x_interval_m":[1.1,2.45+.02*i],"clearance_m":low,"posture":"crawl"},
                                      {"x_interval_m":[3.45,3.85+.025*(i % 4)],"clearance_m":high,"posture":"crouch"}],
                      varied_feature=f"Low clearance={low:.3f}m,higher bar={high:.3f}m,post side={sign:+d}; bar spacing varies",
                      structural_constraint="Side boundaries and full-width overhead bars force passage through both checkpoint sections; a changed lateral alignment around the post and multiple posture modes are required.")
    return result


def _validate(family_id, variant):
    if family_id not in FAMILY_IDS or isinstance(variant,bool) or not isinstance(variant,int) or not 1 <= variant <= 10:
        raise ValueError("Expected W01..W04 or C01..C03 and integer variant1..10")


def prior_map(family_id, variant):
    """Public nominal map. It contains no simulator IDs or actual registration."""
    _validate(family_id,variant)
    nominal = _nominal(family_id,variant)
    surfaces = []
    for item in nominal["obstacles"]:
        # Preserve stair heights and aperture topology. XY map geometry is
        # coarsened to2cm; actual scene registration below is withheld.
        surface = {k:deepcopy(item[k]) for k in ("name","kind","pos","size")}
        surface["pos"][:2] = [round(v/.02)*.02 for v in surface["pos"][:2]]
        surface["quat"] = deepcopy(item.get("quat",[1.,0.,0.,0.]))
        surface["map_role"] = item["role"]
        surfaces.append(surface)
    return {"map_id":nominal["scene_id"]+"-PRIOR", "family_id":family_id,"variant":variant,
            "schema":"g1_tactile_prior_map_v1","surfaces":surfaces,"ground_height_m":0.,
            "prior_start_pose_xy_yaw":deepcopy(nominal["start_pose"]),"initial_pose_std":[.10,.10,.10],
            "goal_region":deepcopy(nominal["goal"]),"topology_hint":deepcopy(nominal["topology_hint"]),
            "motion_regions":deepcopy(nominal["motion_regions"]),"map_position_std_m":.025,"map_xy_resolution_m":.02,
            "provenance":"Nominal task map given before motion; not a live observation, simulator pose feed or current camera image.",
            "unknowns":"Actual map-to-world registration and robot initial/runtime pose are uncertain; touch and proprioception must estimate them."}


def specification(family_id, variant):
    """Actual geometry and evaluator truth; never pass this to navigation."""
    _validate(family_id,variant)
    result = _nominal(family_id,variant)
    rng = np.random.default_rng(41000+100*FAMILY_IDS.index(family_id)+variant)
    shift = rng.uniform(-.022,.022,size=2)
    for item in result["obstacles"]:
        item["pos"][:2] = (np.asarray(item["pos"][:2])+shift).tolist()
    result["goal"]["center_xy"] = (np.asarray(result["goal"]["center_xy"])+shift).tolist()
    if "plane_point_xy" in result["goal"]:
        result["goal"]["plane_point_xy"] = (np.asarray(result["goal"]["plane_point_xy"])+shift).tolist()
    for checkpoint in result["checkpoints"]:
        if "center_xy" in checkpoint:
            checkpoint["center_xy"] = (np.asarray(checkpoint["center_xy"])+shift).tolist()
        if "plane_x_m" in checkpoint:
            checkpoint["plane_x_m"] += float(shift[0])
        if "y_interval_m" in checkpoint:
            checkpoint["y_interval_m"] = [v+float(shift[1]) for v in checkpoint["y_interval_m"]]
    if "corner" in result:
        result["corner"]["point_xy"] = (np.asarray(result["corner"]["point_xy"])+shift).tolist()
    if "staircase" in result:
        result["staircase"]["first_riser_x_m"] += float(shift[0])
    if "room_interior_bounds_xy_m" in result:
        result["room_interior_bounds_xy_m"] = [[value+float(shift[axis]) for value in interval]
            for axis,interval in enumerate(result["room_interior_bounds_xy_m"])]
    result.update(schema="g1_restarted_tactile_scene_v1", evaluation_only=True,
                  actual_map_registration_xy_m=shift.tolist(), public_prior_map_file=f"{result['scene_id']}.prior.json",
                  geometry_units="meters; box size entries are half extents; cylinder size is radius,half-height",
                  initial_pose_contract="start_pose is nominal only; runner samples actual reset from its separately declared prior distribution. The exact reset is not given to the planner.",
                  camera_control="Opaque physical render cap; no RGB/depth/segmentation or global simulator position is delivered to navigation.",
                  construction_status="scene_design_only_not_executed", executed_trials=0,
                  collision_mode="revision02_shells_native_sole_support_foot_shell_obstacle_contacts",
                  physics_revision=2,
                  sole_contact_contract="Upstream sole spheres contact floor/stair support; foot mesh contacts walls/furniture. Collision masks prevent duplicate support forces. Surface resolution remains a proxy.",
                  limitations=["Static construction does not establish controller feasibility or success.",
                               "All contacts, including foot/hand/knee/forearm support, must be logged; task-specific analysis decides their role.",
                               "Vehicle, furniture and bars are parameterized rigid research fixtures, not certified physical-environment CAD."])
    # Root start/route fields remain nominal and are only for reset/display.
    return result


def build_tree(family_id, variant):
    scene = specification(family_id,variant)
    tree = model_tree(scene,collision_mode="shell_proxy")
    # Revision 02 keeps the upstream sole support primitives used in controller
    # qualification. The curved full-foot mesh previously rolled/slid strongly
    # enough to invalidate a no-slip odometry assumption. Skin over the full
    # foot mesh still detects walls/furniture. These are declared collision
    # proxies, not measurements of a manufactured sole or compliant skin.
    # Regular shells: bit1; support: bit2; foot shell: bit4; obstacle: bit8;
    # native sole primitives: bit16. Support and obstacle contacts are disjoint.
    for geom in tree.findall('.//worldbody//geom'):
        name=geom.get('name','')
        if name.startswith('robot__') and geom.get('class') != 'visual':
            geom.set('contype','1');geom.set('conaffinity','11')
            if 'ankle_roll_link' in name:
                geom.set('contype','4');geom.set('conaffinity','8')
        elif name=='world_floor' or name.startswith('scene__support__'):
            geom.set('contype','2');geom.set('conaffinity','17')
        elif name.startswith('scene__obstacle__'):
            geom.set('contype','8');geom.set('conaffinity','5')
    original=ET.parse(ASSET).getroot()
    for side in ('left','right'):
        name=f'{side}_ankle_roll_link'
        destination=tree.find(f'.//body[@name="{name}"]')
        for index,source in enumerate(original.findall(f'.//body[@name="{name}"]/geom[@class="foot"]')):
            sole=deepcopy(source);sole.set('name',f'robot__{name}__native_sole__{index}')
            sole.set('contype','16');sole.set('conaffinity','2');destination.append(sole)
    tree.set("model","restart_"+scene["scene_id"])
    visual = tree.find("visual")
    ET.SubElement(visual,"map",znear="0.0001",zfar="50")
    torso = tree.find(".//body[@name='torso_link']")
    ET.SubElement(torso,"camera",name=CAMERA_NAME,pos=" ".join(map(str,CAMERA_POSITION)),xyaxes=CAMERA_XYAXES,fovy="70")
    position = CAMERA_POSITION+COVER_DISTANCE*CAMERA_FORWARD
    ET.SubElement(torso,"geom",name=COVER_NAME,type="box",pos=" ".join(map(str,position)),xyaxes=CAMERA_XYAXES,
                  size=" ".join(map(str,COVER_HALF_SIZE)),rgba="0.015 0.015 0.015 1",contype="0",conaffinity="0",density="0",group=str(COVER_GROUP))
    return tree


def build_scene(family_id, variant=1):
    scene = specification(family_id,variant)
    model = mujoco.MjModel.from_xml_string(ET.tostring(build_tree(family_id,variant),encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    data.qpos[:7] = model.qpos0[:7]
    data.qpos[:2] = scene["start_pose"][:2]
    yaw = scene["start_pose"][2]
    data.qpos[3:7] = [math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    mujoco.mj_forward(model,data)
    scene.update(obstacle_geom_ids=[model.geom(f"scene__{o['role']}__{o['name']}").id for o in scene["obstacles"]],
                 initial_qpos=data.qpos.tolist(), initial_qvel=data.qvel.tolist(), camera=camera_metadata(model,data),
                 cover={"geom_id":model.geom(COVER_NAME).id,"name":COVER_NAME,"distance_m":COVER_DISTANCE,
                        "collision_masks":[0,0],"adds_mass":False}, construction_status="compiled_static_scene_not_executed")
    return model,data,scene


def export_scenes(root):
    """Export70 XML scenes and separate truth/prior recipes; no fabricated data."""
    root = Path(root)
    manifest = {"schema":"g1_restarted_scene_manifest_v1","families":deepcopy(FAMILIES),"scenes":[],
                "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"executed_trials":0}
    for family in FAMILIES:
        folder = root/"scenes"/family["action_group"]/family["id"]
        folder.mkdir(parents=True,exist_ok=True)
        (root/"example_videos"/family["id"]).mkdir(parents=True,exist_ok=True)
        for variant in range(1,11):
            scene = specification(family["id"],variant)
            base = folder/scene["scene_id"]
            files = {"xml":base.with_suffix(".xml"),"truth":base.with_suffix(".truth.json"),"prior":base.with_suffix(".prior.json")}
            for path in files.values():
                if path.exists(): raise FileExistsError(f"Preserving existing scene artifact: {path}")
            files["xml"].write_text(ET.tostring(build_tree(family["id"],variant),encoding="unicode"),encoding="utf-8")
            files["truth"].write_text(json.dumps(scene,indent=2)+"\n",encoding="utf-8")
            files["prior"].write_text(json.dumps(prior_map(family["id"],variant),indent=2)+"\n",encoding="utf-8")
            manifest["scenes"].append({"scene_id":scene["scene_id"],"family_id":family["id"],"variant":variant,
                                      "files":{k:p.relative_to(root).as_posix() for k,p in files.items()},
                                      "sha256":{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}})
    (root/"scene_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("study/tactile_navigation_restart"))
    args = parser.parse_args()
    manifest = export_scenes(args.output)
    print(json.dumps({"families":len(manifest["families"]),"scenes":len(manifest["scenes"]),"executed_trials":0}))


if __name__ == "__main__": main()
