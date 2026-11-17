"""Deterministic, uncalibrated scene designs for a G1 tactile placement study.

The 120 recipes are geometry specifications, not successful robot behaviors or
measurements. Coordinates are +X forward, +Y left, +Z up, in meters. Box sizes
are half extents; cylinders use radius and half height. MuJoCo quaternions are
stored as w, x, y, z. All obstacles are static fixture geometry in this catalog.
"""

from __future__ import annotations

from copy import deepcopy
import math


OBSTACLE_COLOR = [0.68, 0.44, 0.24, 1.0]
SUPPORT_COLOR = [0.36, 0.48, 0.62, 1.0]
PAYLOAD_COLOR = [0.65, 0.58, 0.40, 1.0]


def _box(name, pos, size, role="obstacle", yaw=0.0):
    result = {
        "name": name, "kind": "box", "pos": list(pos), "size": list(size),
        "rgba": list(SUPPORT_COLOR if role == "support" else PAYLOAD_COLOR if role == "held_object" else OBSTACLE_COLOR),
        "role": role,
    }
    if yaw:
        angle = math.radians(yaw) / 2
        result["quat"] = [math.cos(angle), 0.0, 0.0, math.sin(angle)]
    return result


def _cylinder(name, pos, radius, half_height, role="obstacle", quat=None):
    result = {
        "name": name, "kind": "cylinder", "pos": list(pos),
        "size": [radius, half_height], "rgba": list(OBSTACLE_COLOR), "role": role,
    }
    if quat is not None:
        result["quat"] = list(quat)
    return result


FAMILIES = [
    {
        "family_id": "F01", "family_name": "Under-vehicle rescue crawl",
        "task": "Enter beneath a vehicle mock-up, crawl past an obstruction, and exit or retreat.",
        "motion_requirement": "Demonstrated crawl plus standing-to-crawl, exit and reverse transitions.",
        "target_regions": ["shoulder", "upper_back", "head", "upper_arm", "elbow", "knee"],
        "tactile_question": "Does the first overhead or side touch distinguish lowering the trunk from shifting sideways or retreating?",
        "deadline_rule": "Before the trunk reference crosses the selected beam or pillar plane.",
        "visibility_mechanism": "Vehicle underside and trunk posture can hide the overhead surface or lateral support; verify recorded head-camera history.",
        "feasibility": "requires_crawl_policy",
    },
    {
        "family_id": "F02", "family_name": "Confined rescue passages",
        "task": "Traverse a narrow passage, rubble opening or constrained tunnel without trapping the body.",
        "motion_requirement": "Demonstrated crouch/crawl, side-step and retreat suitable for the selected passage.",
        "target_regions": ["shoulder", "upper_back", "torso", "hip", "thigh", "shin", "head"],
        "tactile_question": "Which surface detects a local narrowing before the trunk or pelvis commits to the passage?",
        "deadline_rule": "Before the torso or pelvis reference crosses the marked constriction plane; choose and freeze one per trial.",
        "visibility_mechanism": "Passage walls, rubble corners and body posture limit views of local protrusions; visibility is measured, not assumed.",
        "feasibility": "requires_confined_motion_policy",
    },
    {
        "family_id": "F03", "family_name": "Hand-guided wall and corner navigation",
        "task": "Establish hand or forearm contact and use its onset, continuation or loss while navigating a room boundary.",
        "motion_requirement": "Coordinated walking and controlled arm placement; feedback evaluation additionally needs a tactile controller.",
        "target_regions": ["hand", "wrist", "forearm", "elbow", "shoulder"],
        "tactile_question": "Which palm, finger-edge, wrist or forearm region best distinguishes boundary continuation, a gap and a corner?",
        "deadline_rule": "Before the next forward or turning commitment beyond the marked boundary feature.",
        "visibility_mechanism": "The near-side wall can leave the head-camera field; corners and recess interiors may be occluded.",
        "feasibility": "requires_arm_guided_walking",
    },
    {
        "family_id": "F04", "family_name": "Doorways and pinch points",
        "task": "Pass a narrow opening with controlled offset, yaw and approach direction.",
        "motion_requirement": "Forward/sideways walking and controlled yaw with collision-compatible G1 geometry.",
        "target_regions": ["shoulder", "upper_arm", "forearm", "hand", "torso", "hip"],
        "tactile_question": "Which leading or trailing body surface signals recentering or yaw adjustment before a larger collision?",
        "deadline_rule": "Before the torso reference crosses the opening plane or selected deep-jamb exit plane.",
        "visibility_mechanism": "Jamb edges may be visible earlier but leave the field during passage; retain prior-seen history.",
        "feasibility": "requires_walking_policy",
    },
    {
        "family_id": "F05", "family_name": "Stairs and curbs with foot probing",
        "task": "Probe a step edge or landing before committing weight, then ascend or descend supported terrain.",
        "motion_requirement": "Verified stair/curb control, stable single support, foot probing and load-transfer timing.",
        "target_regions": ["foot", "shin", "knee", "hand", "forearm"],
        "tactile_question": "Which toe, medial/lateral edge, heel or sole region reveals a riser or support boundary before load transfer?",
        "deadline_rule": "Before declared probing-foot load transfer or next-step commitment.",
        "visibility_mechanism": "Risers and near-floor edges may be hidden by the body or camera pitch; validate depth and prior views.",
        "feasibility": "requires_stair_and_probe_policy",
    },
    {
        "family_id": "F06", "family_name": "Box-carry occluded foot exploration",
        "task": "Retain a payload while an unloaded foot probes the next travel corridor.",
        "motion_requirement": "Stable box carry, single-support foot sweep, retraction and subsequent step.",
        "target_regions": ["foot", "shin", "knee", "hand", "forearm", "torso"],
        "tactile_question": "Which foot-edge patch detects an obscured obstacle before stepping, independent of grasp and ordinary support contacts?",
        "deadline_rule": "Before next-step commitment or swing-to-stance load transfer.",
        "visibility_mechanism": "An opaque carried box can obscure the next foot corridor; actual onboard visibility must be measured.",
        "feasibility": "requires_carry_and_probe_policy",
    },
    {
        "family_id": "F07", "family_name": "Clutter and slalom navigation",
        "task": "Walk or turn through mixed-height obstacles while maintaining progress through a known route.",
        "motion_requirement": "Verified forward walking and turning with deterministic path/command replay.",
        "target_regions": ["shoulder", "hand", "forearm", "hip", "thigh", "shin", "foot"],
        "tactile_question": "Do small body protrusions identify a collision earlier than the torso or pelvis during clutter traversal?",
        "deadline_rule": "Before the torso or pelvis reaches the relevant obstacle station along the route.",
        "visibility_mechanism": "Foreground obstacles can occlude lower or downstream features; annotate each target separately.",
        "feasibility": "requires_walking_policy",
    },
    {
        "family_id": "F08", "family_name": "Reverse motion and docking",
        "task": "Back into a bay, stop at a rear boundary, or retreat through an offset opening.",
        "motion_requirement": "Demonstrated backward walking, stopping and reverse turning; initialization aligned with the reverse path.",
        "target_regions": ["upper_back", "shoulder", "torso", "hip", "thigh", "elbow", "foot"],
        "tactile_question": "Which posterior region warns of an unseen rear obstruction while preserving enough distance to stop?",
        "deadline_rule": "Before the rear trunk/pelvis reference crosses the declared stopping plane.",
        "visibility_mechanism": "Forward head-camera orientation leaves the current rear approach out of view; preserve any earlier mapping evidence.",
        "feasibility": "requires_reverse_walking_policy",
    },
    {
        "family_id": "F09", "family_name": "Crouch and overhead transitions",
        "task": "Crouch beneath an overhang and stand or turn only after clearing it.",
        "motion_requirement": "Stable crouch-walking, controlled rise and turn transitions.",
        "target_regions": ["head", "shoulder", "upper_back", "torso", "upper_arm"],
        "tactile_question": "Does top or rear body contact warn that standing up or turning remains obstructed?",
        "deadline_rule": "Before the declared rise/turn commitment or trunk crossing of the overhang exit plane.",
        "visibility_mechanism": "The roof underside or return lip can disappear from the camera after entry.",
        "feasibility": "requires_crouch_transition_policy",
    },
    {
        "family_id": "F10", "family_name": "Shelf reach and withdrawal",
        "task": "Insert and withdraw an arm through a confined shelf opening while preserving stance.",
        "motion_requirement": "Reach/withdraw trajectories with stable balance and verified arm collision geometry.",
        "target_regions": ["hand", "wrist", "forearm", "elbow", "upper_arm", "shoulder"],
        "tactile_question": "Which dorsal, lateral or posterior arm region identifies an interior obstruction before the elbow/shoulder commits?",
        "deadline_rule": "Before the relevant wrist/elbow insertion plane or declared withdrawal/yaw commitment.",
        "visibility_mechanism": "Shelf fascia, contents and the reaching arm can occlude the target surface.",
        "feasibility": "requires_reaching_policy",
    },
    {
        "family_id": "F11", "family_name": "Intentional bracing and support",
        "task": "Acquire and maintain a hand, forearm, elbow or knee support before controlled weight shift.",
        "motion_requirement": "Verified multi-contact balance, controlled approach and support/load-transfer labels.",
        "target_regions": ["hand", "forearm", "elbow", "knee", "shin", "foot", "thigh"],
        "tactile_question": "Which contact area confirms usable support or detects a missing support edge before loading?",
        "deadline_rule": "Before the support-dependent weight shift begins.",
        "visibility_mechanism": "The approaching limb or support fascia may hide the exact contact footprint.",
        "feasibility": "requires_multicontact_controller",
    },
    {
        "family_id": "F12", "family_name": "Doors and moving obstacles",
        "task": "Negotiate a door or moving obstruction while distinguishing intentional push from incidental collision.",
        "motion_requirement": "Articulated/dynamic obstacle model, interaction controller and synchronized obstacle-state logging.",
        "target_regions": ["hand", "forearm", "elbow", "shoulder", "torso", "hip", "foot"],
        "tactile_question": "Which area detects unexpected door closure, a stop or a moving edge before the body commits?",
        "deadline_rule": "Before opening traversal, push continuation or next-step commitment, as declared for the variant.",
        "visibility_mechanism": "Door leaves can occlude stops and approaching edges; measure visibility together with obstacle motion.",
        "feasibility": "static_snapshot_requires_actuation_and_policy",
    },
]


def _variant(name, obstacles, change, control, parameters=None, note=""):
    return {
        "name": name, "obstacles": obstacles, "varied_feature": change,
        "paired_control": control, "parameters": parameters or {}, "geometry_notes": note,
    }


def _vehicle(deck_height=0.62, beam_height=None, pillar_side=None):
    result = [_box("vehicle_deck", (1.65, 0, deck_height + 0.06), (1.0, 0.68, 0.06))]
    for x in (0.8, 2.45):
        for y in (-0.75, 0.75):
            result.append(_box(f"support_{x}_{y}", (x, y, deck_height / 2), (0.10, 0.08, deck_height / 2)))
    if beam_height is not None:
        result.append(_box("crossbeam", (1.65, 0, beam_height + 0.045), (0.065, 0.68, 0.045)))
    if pillar_side is not None:
        result.append(_box("intruding_pillar", (1.65, pillar_side, 0.28), (0.10, 0.10, 0.28)))
    return result


def _f01():
    return [
        _variant("Central low crossbeam", _vehicle(0.62, 0.44), "Beam underside height", "Raise only the crossbeam above the measured crawl envelope.", {"beam_underside_m": 0.44}),
        _variant("Entry-edge beam", _vehicle() + [_box("entry_beam", (0.72, 0, 0.49), (0.09, 0.68, 0.05))], "Beam at crawl entry", "Raise only the entry beam; keep deck and transition motion fixed."),
        _variant("Exit-edge beam", _vehicle() + [_box("exit_beam", (2.52, 0, 0.49), (0.09, 0.68, 0.05))], "Beam at exit transition", "Raise only the exit beam; compare the same exit trajectory."),
        _variant("Left support intrusion", _vehicle(pillar_side=0.29), "Left pillar inward displacement", "Retract only the left pillar beyond the measured crawl envelope.", {"pillar_y_m": 0.29}),
        _variant("Right support intrusion", _vehicle(pillar_side=-0.29), "Right pillar inward displacement", "Retract only the right pillar beyond the measured crawl envelope.", {"pillar_y_m": -0.29}),
        _variant("Longitudinal underside rib", _vehicle() + [_box("longitudinal_rib", (1.65, 0, 0.49), (0.70, 0.045, 0.05))], "Central longitudinal rib", "Recess only the rib into the deck; preserve the crawl path."),
        _variant("Diagonal underside brace", _vehicle() + [_box("diagonal_brace", (1.65, 0, 0.50), (0.48, 0.055, 0.05), yaw=35)], "Diagonal overhead brace", "Raise only the brace; keep yaw and crawl command fixed.", {"brace_yaw_deg": 35}),
        _variant("Rounded axle obstruction", _vehicle() + [_cylinder("axle", (1.65, 0, 0.49), 0.07, 0.64, quat=[2**-0.5, 2**-0.5, 0, 0])], "Curved versus flat overhead feature", "Raise the same axle beyond the crawl envelope; hold its radius fixed.", {"axle_radius_m": 0.07}),
        _variant("Staggered overhead and side hazard", _vehicle(0.66, 0.48, 0.31), "Side intrusion after overhead beam", "Retract the pillar only while retaining the beam; analyze each target separately."),
        _variant("Rearward exit return lip", _vehicle() + [_box("return_lip", (0.92, 0, 0.50), (0.05, 0.68, 0.08))], "Reverse-entry rear-shoulder exposure", "Raise only the return lip; replay the same retreat motion.", note="Requires a reverse crawl; scene geometry alone does not specify a successful retreat."),
    ]


def _passage(width=0.68, length=1.6, roof_height=None):
    result = [_box("left_wall", (1.7, width / 2 + 0.06, 0.65), (length / 2, 0.06, 0.65)),
              _box("right_wall", (1.7, -width / 2 - 0.06, 0.65), (length / 2, 0.06, 0.65))]
    if roof_height is not None:
        result.append(_box("roof", (1.7, 0, roof_height + 0.05), (length / 2, width / 2 + 0.12, 0.05)))
    return result


def _f02():
    base = lambda: _passage()
    return [
        _variant("Straight shoulder-width slot", _passage(0.55), "Uniform passage width", "Move only the target wall outward; preserve opposite wall and path.", {"gap_m": 0.55}),
        _variant("Left shoulder-height rubble", base() + [_box("left_rubble", (1.55, 0.26, 0.94), (0.15, 0.10, 0.13))], "Local upper side protrusion", "Recess only the rubble block into the wall."),
        _variant("Right hip-height rubble", base() + [_box("right_rubble", (1.60, -0.26, 0.56), (0.15, 0.10, 0.12))], "Local pelvis-side protrusion", "Recess only the hip-height block."),
        _variant("Low enclosed duct", _passage(0.72, roof_height=0.62), "Low roof", "Raise only the roof beyond the measured crawl envelope.", {"roof_underside_m": 0.62}),
        _variant("Offset low doorway inside tunnel", _passage(0.80, roof_height=0.75) + [_box("offset_jamb", (1.70, 0.22, 0.32), (0.08, 0.12, 0.32))], "Off-center low opening", "Retract only the inner jamb; keep roof and walls fixed."),
        _variant("Floor rubble at knee station", base() + [_box("floor_rubble", (1.40, 0.14, 0.08), (0.12, 0.13, 0.08))], "Raised knee-path obstacle", "Replace only the rubble footprint by flush floor; label crawl support separately."),
        _variant("Converging slab opening", [_box("left_slab", (1.55, 0.40, 0.65), (0.70, 0.07, 0.65), yaw=-10), _box("right_slab", (1.55, -0.40, 0.65), (0.70, 0.07, 0.65), yaw=10)], "Tapered clearance", "Translate one slab outward without changing its yaw.", {"slab_yaw_abs_deg": 10}),
        _variant("Alternating left-right constrictions", base() + [_box("left_block", (1.20, 0.25, 0.70), (0.10, 0.11, 0.30)), _box("right_block", (2.10, -0.25, 0.70), (0.10, 0.11, 0.30))], "Staggered alternating squeeze", "Retract one designated block at a time; do not credit two changed hazards as one matched intervention."),
        _variant("Oblique rubble slit", [_box("slit_left", (1.60, 0.42, 0.65), (0.75, 0.08, 0.65), yaw=18), _box("slit_right", (1.60, -0.42, 0.65), (0.75, 0.08, 0.65), yaw=18)], "Oblique passage orientation", "Move the designated target slab outward along its normal; preserve approach yaw."),
        _variant("Low tunnel with exit-side ledge", _passage(0.80, roof_height=0.70) + [_box("exit_ledge", (2.35, -0.25, 0.46), (0.16, 0.15, 0.06))], "Side ledge at exit transition", "Retract only the exit ledge; keep the transition command fixed."),
    ]


def _wall(side=1, start=0.3, end=2.5, height=1.2):
    return _box("guide_wall", ((start + end) / 2, side * 0.50, height / 2), ((end - start) / 2, 0.05, height / 2))


def _f03():
    return [
        _variant("Left straight-wall following", [_wall()], "Left near-wall offset", "Move the guide wall outward beyond the same hand trajectory; preserve commands."),
        _variant("Right straight-wall following", [_wall(-1)], "Right near-wall offset", "Move only the right guide wall outward; retain matched arm motion."),
        _variant("Convex outside corner", [_wall(end=1.5), _box("corner_return", (1.5, 0.85, 0.60), (0.05, 0.30, 0.60))], "Guide surface turns away", "Continue the wall instead of the turn; predeclare the hand-path comparison."),
        _variant("Concave inside corner", [_wall(end=1.5), _box("corner_return", (1.5, 0.10, 0.60), (0.05, 0.35, 0.60))], "Guide surface turns into route", "Retract only the return wall away from the route."),
        _variant("Short doorway gap in guide wall", [_wall(end=1.05), _box("wall_after_gap", (1.95, 0.50, 0.60), (0.45, 0.05, 0.60))], "Loss and reacquisition of hand contact", "Fill only the gap with the same wall surface; distinguish deliberate arm lift."),
        _variant("Shallow wall recess", [_wall(end=1.05), _box("recess_back", (1.4, 0.67, 0.60), (0.30, 0.05, 0.60)), _box("wall_after_recess", (2.15, 0.50, 0.60), (0.40, 0.05, 0.60))], "Contact loss over a shallow recess", "Move only the recess back flush with the wall."),
        _variant("Rounded column boundary", [_cylinder("guide_column", (1.35, 0.48, 0.60), 0.20, 0.60)], "Curved tactile guide", "Translate the same column laterally outward; preserve tangent approach."),
        _variant("Low handrail replacing broad wall", [_box("handrail", (1.4, 0.47, 0.85), (1.10, 0.045, 0.045)), _box("rail_post_a", (0.4, 0.47, 0.40), (0.04, 0.04, 0.40)), _box("rail_post_b", (2.4, 0.47, 0.40), (0.04, 0.04, 0.40))], "Narrow rail contact area", "Move only the rail out of reach; keep posts classified separately."),
        _variant("Protruding wall switch-box", [_wall(), _box("switch_box", (1.40, 0.405, 0.84), (0.10, 0.055, 0.12))], "Small convex interruption", "Recess only the switch-box flush with the wall."),
        _variant("Slanted guide wall", [_box("slanted_wall", (1.4, 0.60, 0.60), (1.10, 0.05, 0.60), yaw=-12)], "Changing lateral boundary with progress", "Translate the same wall outward normal to its face.", {"wall_yaw_deg": -12}),
    ]


def _doorway(gap=0.68, depth=0.18, height=1.45):
    return [_box("left_jamb", (1.40, gap / 2 + 0.08, height / 2), (depth / 2, 0.08, height / 2)),
            _box("right_jamb", (1.40, -gap / 2 - 0.08, height / 2), (depth / 2, 0.08, height / 2)),
            _box("lintel", (1.40, 0, height + 0.06), (depth / 2, gap / 2 + 0.16, 0.06))]


def _f04():
    return [
        _variant("Left leading jamb lip", _doorway() + [_box("left_lip", (1.28, 0.30, 1.02), (0.045, 0.08, 0.12))], "Anterior left shoulder lip", "Move only the left lip outward; keep the opposite jamb and offset fixed."),
        _variant("Right leading jamb lip", _doorway() + [_box("right_lip", (1.28, -0.30, 1.02), (0.045, 0.08, 0.12))], "Anterior right shoulder lip", "Move only the right lip outward; keep the opposite jamb and offset fixed."),
        _variant("Deep doorway shoulder brush", _doorway(depth=0.70), "Doorway depth", "Move only one designated jamb outward; depth remains identical within its pair.", {"jamb_depth_m": 0.70}),
        _variant("Hip-height inward jamb", _doorway() + [_box("hip_lip", (1.40, 0.28, 0.58), (0.12, 0.10, 0.12))], "Lower jamb projection", "Retract only the hip-height lip."),
        _variant("High handle-like protrusion", _doorway() + [_box("handle", (1.27, -0.29, 0.85), (0.08, 0.10, 0.035))], "Localized arm-height handle", "Retract only the handle into the right jamb."),
        _variant("Oblique left jamb corner", _doorway() + [_box("angled_lip", (1.32, 0.30, 1.00), (0.10, 0.06, 0.13), yaw=30)], "Angled contact normal", "Translate only the angled lip outward, preserving its yaw."),
        _variant("Two staggered doorways", _doorway() + [_box("second_left_jamb", (2.05, 0.50, 0.70), (0.09, 0.08, 0.70)), _box("second_right_jamb", (2.05, -0.22, 0.70), (0.09, 0.08, 0.70))], "Offset second opening", "Retract one designated second-jamb edge only; annotate first and second opportunities separately."),
        _variant("Rounded jamb shoulders", [_cylinder("left_round_jamb", (1.40, 0.46, 0.70), 0.14, 0.70), _cylinder("right_round_jamb", (1.40, -0.46, 0.70), 0.14, 0.70)], "Rounded jamb profile", "Move only the target cylinder outward, holding its radius fixed."),
        _variant("Trailing shoulder exit lip", _doorway(depth=0.55) + [_box("exit_lip", (1.73, -0.29, 1.00), (0.05, 0.09, 0.15))], "Rear shoulder catches exit edge", "Retract only the exit lip; preserve the yaw/exit motion."),
        _variant("Floor threshold within doorway", _doorway() + [_box("threshold", (1.40, 0, 0.055), (0.13, 0.34, 0.055))], "Foot interference independent of shoulder clearance", "Make only the threshold flush; keep jambs unchanged."),
    ]


def _steps(heights=(0.10, 0.20, 0.30), depths=(0.30, 0.30, 0.30), width=1.0):
    result, front = [], 0.80
    for index, (height, depth) in enumerate(zip(heights, depths), start=1):
        result.append(_box(f"step_{index}", (front + depth / 2, 0, height / 2), (depth / 2, width / 2, height / 2), "support"))
        front += depth
    return result


def _f05():
    return [
        _variant("Low isolated curb", _steps((0.08,), (0.60,)), "Low first riser", "Replace only the target curb footprint with flush floor; preserve the probing motion."),
        _variant("Tall isolated curb", _steps((0.18,), (0.60,)), "High first riser", "Lower only the target curb while preserving landing footprint.", {"curb_height_m": 0.18}),
        _variant("Regular three-step ascent", _steps(), "Regular repeated risers", "Lower only the designated target step; freeze the rest of the staircase."),
        _variant("Shallow second tread", _steps(depths=(0.30, 0.18, 0.42)), "Reduced support depth", "Extend only the target tread into the missing rear support area; keep its front riser unchanged."),
        _variant("Unexpected high second riser", _steps((0.10, 0.25, 0.35)), "One irregular rise", "Lower only the second step to its nominal level; hold the planned probe unchanged."),
        _variant("Narrow left landing strip", _steps((0.12,), (0.50,), 0.36) + [_box("left_landing", (1.60, 0.20, 0.12), (0.30, 0.18, 0.12), "support")], "Lateral support boundary", "Widen only the target landing to the right; compare the same foot placement."),
        _variant("Step with projecting nosing", _steps() + [_box("nosing", (1.07, 0, 0.20), (0.07, 0.50, 0.025))], "Toe snag under nosing", "Retract only the nosing flush with its riser."),
        _variant("Oblique stair approach", [_box(f"oblique_step_{i}", (0.90 + i * 0.30, 0.10 * i, 0.05 * (i + 1)), (0.16, 0.50, 0.05 * (i + 1)), "support", yaw=18) for i in range(3)], "Angled stair-edge contact", "Translate only the target edge away along its surface normal; retain oblique approach."),
        _variant("Descending landing edge", _steps((0.30, 0.18, 0.08), (0.60, 0.35, 0.35)), "Descending support height", "Raise only the target lower landing; retain the descent probe.", note="Requires an initialized stable pose on the first raised landing; default ground spawn cannot execute this task."),
        _variant("Handrail-assisted irregular stair", _steps((0.10, 0.24, 0.34)) + [_box("handrail", (1.35, 0.60, 0.95), (0.75, 0.04, 0.04), "support")], "Foot evidence with an independent arm support channel", "Change only the target step height; keep the rail and hand support identical."),
    ]


def _payload():
    return _box("payload_pose_proxy", (0.32, 0, 0.86), (0.22, 0.30, 0.20), "held_object")


def _f06():
    cases = [
        ("Left toe-path block", [_box("probe_block", (1.00, 0.18, 0.06), (0.12, 0.10, 0.06))], "Left toe obstacle"),
        ("Right toe-path block", [_box("probe_block", (1.00, -0.18, 0.06), (0.12, 0.10, 0.06))], "Right toe obstacle"),
        ("Medial foot-edge intrusion", [_box("probe_block", (1.00, 0.04, 0.07), (0.13, 0.06, 0.07))], "Medial sweep boundary"),
        ("Lateral foot-edge intrusion", [_box("probe_block", (1.00, 0.32, 0.07), (0.13, 0.06, 0.07))], "Lateral sweep boundary"),
        ("Thin floor threshold", [_box("probe_threshold", (1.10, 0, 0.04), (0.035, 0.42, 0.04))], "Narrow toe obstruction"),
        ("Rounded low post", [_cylinder("probe_post", (1.05, 0.18, 0.09), 0.07, 0.09)], "Curved foot-edge target"),
        ("Diagonal low rail", [_box("probe_rail", (1.05, 0.05, 0.065), (0.30, 0.045, 0.065), yaw=35)], "Oblique foot obstruction"),
        ("Paired blocks with a free middle arc", [_box("left_block", (1.05, 0.28, 0.07), (0.12, 0.08, 0.07)), _box("right_block", (1.05, -0.28, 0.07), (0.12, 0.08, 0.07))], "Foot sweep maps a bounded free corridor"),
        ("Higher shin-level box", [_box("probe_box", (1.05, 0.18, 0.18), (0.13, 0.10, 0.18))], "Early foot cue versus later shin impact"),
        ("Raised landing after free sweep arc", [_box("raised_landing", (1.35, 0.05, 0.09), (0.25, 0.30, 0.09), "support")], "Swept-region limits before foothold loading"),
    ]
    return [_variant(name, [_payload()] + obstacles, feature,
                     "Remove or lower only the designated probe target; keep payload, grasp, pose, load and foot motion identical.",
                     note="The payload is a STATIC pose proxy for geometry inspection. Stable grasp, attachment/load physics and actual carry must be implemented before task execution; object-world contacts are separate.")
            for name, obstacles, feature in cases]


def _f07():
    return [
        _variant("Shoulder-height narrow aisle", [_box("left_cabinet", (1.4, 0.43, 0.65), (0.50, 0.12, 0.65)), _box("right_cabinet", (1.4, -0.43, 0.65), (0.50, 0.12, 0.65))], "Tall clutter aisle", "Move only one target cabinet outward."),
        _variant("Low thigh-height aisle", [_box("left_crate", (1.4, 0.36, 0.32), (0.45, 0.12, 0.32)), _box("right_crate", (1.4, -0.36, 0.32), (0.45, 0.12, 0.32))], "Clutter below shoulder", "Move only one target crate outward."),
        _variant("Alternating cylinder slalom", [_cylinder(f"post_{i}", (0.9 + i * 0.55, (-1)**i * 0.30, 0.65), 0.12, 0.65) for i in range(3)], "Alternating curved obstacles", "Retract one designated post; freeze route and other posts."),
        _variant("Table corner at hip height", [_box("table_top", (1.35, 0.48, 0.72), (0.45, 0.35, 0.06)), _box("table_leg", (1.02, 0.20, 0.33), (0.05, 0.05, 0.33))], "Corner versus leg collision channels", "Retract only the target table corner while keeping the leg fixed in a parameterized fixture."),
        _variant("Low rail along walking side", [_box("side_rail", (1.4, 0.30, 0.32), (0.60, 0.06, 0.05))], "Thigh or shin lateral brushing", "Move only the rail outward."),
        _variant("Floor post below camera", [_cylinder("floor_post", (1.1, 0.16, 0.14), 0.075, 0.14)], "Near-floor obstacle discovery", "Remove only the post from its floor footprint."),
        _variant("Wide box concealing a narrow post", [_box("foreground_box", (1.15, 0.48, 0.50), (0.28, 0.25, 0.50)), _cylinder("hidden_post", (1.85, 0.16, 0.55), 0.06, 0.55)], "Occluded downstream target", "Retract only the downstream post; keep the occluding box fixed."),
        _variant("Staggered upper and lower clutter", [_box("upper_block", (1.1, 0.30, 1.00), (0.14, 0.12, 0.16)), _box("lower_block", (1.8, -0.25, 0.25), (0.15, 0.12, 0.25))], "Different surfaces at sequential hazards", "Retract one designated target at a time; retain separate encounter IDs."),
        _variant("Oblique hanging beam end", [_box("beam_end", (1.4, 0.26, 1.02), (0.40, 0.06, 0.07), yaw=25)], "Localized shoulder/arm end contact", "Move only the beam laterally outward; preserve angle."),
        _variant("Turn around a broad obstacle into low rail", [_box("turn_box", (1.20, 0.40, 0.55), (0.30, 0.30, 0.55)), _box("exit_rail", (1.85, -0.20, 0.38), (0.30, 0.06, 0.05))], "Trailing hip and thigh on turn exit", "Retract only the exit rail; keep the turn-box and route identical."),
    ]


def _f08():
    rear = lambda: _box("rear_wall", (-1.30, 0, 0.65), (0.06, 0.65, 0.65))
    return [
        _variant("Flat rear docking wall", [rear()], "Posterior stop contact", "Move the rear wall farther back; retain reverse command and stopping criterion."),
        _variant("Left rear shoulder bump", [rear(), _box("rear_bump", (-1.18, 0.20, 1.02), (0.07, 0.12, 0.12))], "Left posterior shoulder protrusion", "Recess only the shoulder bump flush with the rear wall."),
        _variant("Right rear shoulder bump", [rear(), _box("rear_bump", (-1.18, -0.20, 1.02), (0.07, 0.12, 0.12))], "Right posterior shoulder protrusion", "Recess only the shoulder bump flush with the rear wall."),
        _variant("Pelvis-height rear rail", [_box("rear_rail", (-1.15, 0, 0.56), (0.06, 0.55, 0.07))], "Low posterior trunk cue", "Move only the rail behind the stopping envelope."),
        _variant("Heel-height rear curb", [_box("rear_curb", (-1.05, 0, 0.06), (0.12, 0.55, 0.06))], "Heel collision before trunk contact", "Lower only the curb to flush floor."),
        _variant("Offset backing bay", [rear(), _box("left_bay_wall", (-0.85, 0.40, 0.65), (0.45, 0.06, 0.65)), _box("right_bay_wall", (-0.85, -0.28, 0.65), (0.45, 0.06, 0.65))], "Asymmetric reverse clearance", "Retract only the closer bay side wall; keep rear wall fixed."),
        _variant("Rear cylindrical column", [_cylinder("rear_column", (-1.1, 0.16, 0.65), 0.13, 0.65)], "Small curved rear target", "Move only the column farther behind the stopping envelope."),
        _variant("Diagonal rear wall", [_box("diagonal_rear", (-1.2, 0, 0.65), (0.06, 0.65, 0.65), yaw=20)], "Asymmetric posterior contact normal", "Translate the same wall outward along its normal."),
        _variant("Reverse turn past elbow-height post", [_cylinder("turn_post", (-0.85, -0.30, 0.48), 0.08, 0.48)], "Trailing elbow on reverse turn", "Retract only the post; preserve the reverse-turn command."),
        _variant("Rear overhang with clear pelvis path", [_box("rear_overhang", (-1.15, 0, 1.10), (0.16, 0.52, 0.08))], "Upper-back warning independent of pelvis", "Raise only the overhang above the measured posture envelope."),
    ]


def _roof(height=0.95, length=1.2):
    return _box("overhead_roof", (1.50, 0, height + 0.06), (length / 2, 0.62, 0.06))


def _f09():
    return [
        _variant("Flat low shelf underpass", [_roof()], "Uniform low clearance", "Raise only the roof; preserve crouch trajectory."),
        _variant("Lowered central roof segment", [_roof(1.08), _box("lowered_segment", (1.50, 0, 0.95), (0.18, 0.62, 0.06))], "Localized top-body contact", "Raise only the central segment flush with the main roof."),
        _variant("Entry fascia below roof", [_roof(1.08), _box("entry_fascia", (0.92, 0, 0.98), (0.04, 0.62, 0.10))], "Leading head/shoulder obstruction", "Raise only the entry fascia."),
        _variant("Exit return lip", [_roof(1.08), _box("exit_lip", (2.08, 0, 0.98), (0.05, 0.62, 0.10))], "Posterior shoulder during early rise", "Raise only the return lip; preserve the planned rise station."),
        _variant("Left side post during crouch", [_roof(1.05), _box("left_post", (1.55, 0.30, 0.52), (0.09, 0.09, 0.52))], "Overhead and lateral clearance channels", "Retract only the side post; keep roof fixed."),
        _variant("Right side post during crouch", [_roof(1.05), _box("right_post", (1.55, -0.30, 0.52), (0.09, 0.09, 0.52))], "Mirrored crouch lateral cue", "Retract only the side post; keep roof fixed."),
        _variant("Diagonal overhead beam", [_box("diagonal_roof_beam", (1.50, 0, 1.02), (0.60, 0.09, 0.07), yaw=35)], "Oblique top/outer shoulder contact", "Raise only the same beam; hold beam yaw fixed."),
        _variant("Short roof followed by delayed rise", [_roof(0.98, 0.65)], "Rear-body clearance after head exit", "Raise only the roof; compare the same delayed/declared rise trajectory."),
        _variant("Two-level roof step", [_box("roof_first", (1.1, 0, 1.15), (0.30, 0.62, 0.06)), _box("roof_second", (1.8, 0, 0.99), (0.40, 0.62, 0.06))], "Lower ceiling after initial passage", "Raise only the second roof to match the first."),
        _variant("Rise-and-turn beneath roof corner", [_box("roof_corner", (1.50, 0.28, 1.05), (0.55, 0.30, 0.06), yaw=20)], "Rear-to-top shoulder transition", "Raise only the roof corner; retain rise and turn schedule."),
    ]


def _shelf():
    return [_box("shelf_base", (1.18, 0, 0.70), (0.36, 0.42, 0.045), "support"),
            _box("shelf_roof", (1.18, 0, 1.10), (0.36, 0.42, 0.045)),
            _box("shelf_back", (1.55, 0, 0.90), (0.045, 0.42, 0.20))]


def _f10():
    return [
        _variant("Low internal ceiling lip", _shelf() + [_box("ceiling_lip", (1.20, 0, 1.02), (0.08, 0.35, 0.05))], "Dorsal hand/forearm obstruction", "Raise only the lip flush with the shelf roof."),
        _variant("Left interior divider", _shelf() + [_box("left_divider", (1.18, 0.16, 0.90), (0.25, 0.035, 0.16))], "Medial/lateral arm edge", "Move only the divider to the cubby side."),
        _variant("Right interior divider", _shelf() + [_box("right_divider", (1.18, -0.16, 0.90), (0.25, 0.035, 0.16))], "Mirrored arm edge", "Move only the divider to the cubby side."),
        _variant("Rear shelf stop", _shelf() + [_box("rear_stop", (1.38, 0, 0.88), (0.06, 0.16, 0.10))], "Hand-first depth limit", "Move only the rear stop flush with the back wall."),
        _variant("Front fascia hides interior lip", _shelf() + [_box("fascia", (0.80, 0, 1.02), (0.035, 0.42, 0.08)), _box("hidden_lip", (1.26, 0, 0.99), (0.06, 0.30, 0.05))], "Occluded internal obstruction", "Raise only the hidden lip; keep fascia and its occlusion fixed."),
        _variant("Thin vertical rod in cubby", _shelf() + [_cylinder("interior_rod", (1.17, 0.10, 0.90), 0.025, 0.15)], "Small curved arm contact", "Translate only the rod outside the reach corridor."),
        _variant("Raised shelf-floor block", _shelf() + [_box("floor_block", (1.12, 0, 0.79), (0.13, 0.13, 0.045))], "Palm/ventral forearm interference", "Lower only the block flush with the shelf floor."),
        _variant("Withdrawal catches return edge", _shelf() + [_box("return_hook_proxy", (0.94, 0.16, 0.98), (0.04, 0.12, 0.05))], "Posterior arm during withdrawal", "Retract only the return-edge block; preserve withdrawal orientation.", note="Box proxy models a rigid return edge, not an actual hook or entanglement mechanism."),
        _variant("Diagonal arm opening", _shelf() + [_box("diagonal_divider", (1.10, 0.10, 0.90), (0.25, 0.03, 0.15), yaw=25)], "Oblique arm side collision", "Move only the divider outward along its normal."),
        _variant("Two-depth confined reach", _shelf() + [_box("near_divider", (0.96, 0.20, 0.90), (0.07, 0.05, 0.15)), _box("deep_divider", (1.34, -0.12, 0.90), (0.07, 0.05, 0.15))], "Different arm sectors on insertion and withdrawal", "Move one designated divider at a time; retain separate target encounters."),
    ]


def _f11():
    return [
        _variant("Broad forearm brace shelf", [_box("brace_surface", (0.85, 0.22, 0.73), (0.25, 0.22, 0.05), "support")], "Distributed forearm support", "Move the target support beyond the same reach; do not perform an unsafe weight shift without confirmation."),
        _variant("Narrow forearm brace rail", [_box("brace_rail", (0.85, 0.22, 0.73), (0.30, 0.045, 0.045), "support")], "Small support footprint", "Retract only the rail beneath the intended brace point."),
        _variant("Missing central brace segment", [_box("brace_left", (0.85, 0.40, 0.73), (0.25, 0.10, 0.05), "support"), _box("brace_right", (0.85, 0.04, 0.73), (0.25, 0.10, 0.05), "support")], "Support loss in an apparent shelf", "Fill only the central gap; keep the approach unchanged."),
        _variant("Palm wall brace", [_box("brace_wall", (0.95, 0, 0.85), (0.06, 0.45, 0.30), "support")], "Palm support before lean", "Move only the wall beyond the target hand reach; compare acquisition, not unsupported falls."),
        _variant("Elbow on low ledge", [_box("elbow_ledge", (0.75, 0.25, 0.58), (0.23, 0.16, 0.05), "support")], "Elbow versus forearm acquisition", "Lower only the ledge beyond the planned contact height."),
        _variant("Knee on raised support tile", [_box("knee_tile", (0.95, 0.16, 0.10), (0.20, 0.16, 0.10), "support")], "Knee support footprint", "Lower only the tile to floor level; preserve crawl phase labels."),
        _variant("Foot-edge support strip", [_box("foot_support_strip", (0.95, 0.16, 0.08), (0.25, 0.06, 0.08), "support")], "Partial sole support", "Widen only the strip under the intended foot footprint."),
        _variant("Rounded handhold post", [_cylinder("handhold_post", (0.90, 0.28, 0.65), 0.055, 0.65, "support")], "Wrap contact versus flat palm", "Move only the post away from the planned hand acquisition."),
        _variant("Two supports at unequal heights", [_box("left_support", (0.85, 0.28, 0.78), (0.22, 0.13, 0.05), "support"), _box("right_support", (0.85, -0.28, 0.64), (0.22, 0.13, 0.05), "support")], "Asymmetric support confirmation", "Change only one target support height; retain both intended arm trajectories."),
        _variant("Brace acquisition beside incidental side block", [_box("brace_surface", (0.85, 0.22, 0.73), (0.25, 0.22, 0.05), "support"), _box("side_block", (0.55, 0.30, 0.98), (0.08, 0.10, 0.14))], "Intentional support versus incidental upper-arm collision", "Retract only the incidental side block; keep the support intact."),
    ]


def _f12():
    cases = [
        ("Partly open left-hinged door", [_box("door_leaf", (1.40, 0.24, 0.70), (0.04, 0.45, 0.70), yaw=-35)], "Door opening angle", "Open only the same leaf farther; match hinge state and controller."),
        ("Partly open right-hinged door", [_box("door_leaf", (1.40, -0.24, 0.70), (0.04, 0.45, 0.70), yaw=35)], "Mirrored door approach", "Open only the same leaf farther; match hinge state and controller."),
        ("Door with hidden early stop", [_box("door_leaf", (1.40, 0.24, 0.70), (0.04, 0.45, 0.70), yaw=-35), _box("stop_block", (1.50, 0.62, 0.20), (0.07, 0.07, 0.20))], "Unexpected push resistance", "Remove only the stop; preserve hinge damping and initial door angle."),
        ("Self-closing door edge", [_box("closing_leaf_snapshot", (1.40, 0.18, 0.70), (0.04, 0.45, 0.70), yaw=-18)], "Closing edge near shoulder", "Keep initial angle and geometry fixed; disable only the declared closing drive in the matched dynamic test."),
        ("Sliding doorway panel", [_box("sliding_panel_snapshot", (1.40, 0.30, 0.70), (0.06, 0.35, 0.70))], "Lateral closing edge", "Hold the same panel open instead of translating it; initial scene must match."),
        ("Swing gate at pelvis height", [_box("gate_snapshot", (1.30, 0.20, 0.55), (0.045, 0.45, 0.12), yaw=-25)], "Lower moving edge", "Hold the same gate open instead of swinging into the route."),
        ("Passing cart near thigh", [_box("cart_body_snapshot", (1.30, 0.25, 0.35), (0.35, 0.25, 0.25))], "Translating low obstacle", "Use an equally timed nonintersecting cart trajectory; keep robot command fixed."),
        ("Door handle sweeps into forearm", [_box("door_leaf", (1.40, 0.24, 0.70), (0.04, 0.45, 0.70), yaw=-35), _box("handle_snapshot", (1.22, 0.06, 0.87), (0.12, 0.035, 0.035))], "Localized moving protrusion", "Retract only the handle; preserve the same door motion."),
        ("Counter-moving double doors", [_box("left_leaf_snapshot", (1.40, 0.37, 0.70), (0.04, 0.28, 0.70), yaw=-15), _box("right_leaf_snapshot", (1.40, -0.37, 0.70), (0.04, 0.28, 0.70), yaw=15)], "Simultaneous opposing contact opportunities", "Disable only the designated target leaf's closure; label each moving surface independently."),
        ("Retreat from closing overhead hatch", [_box("hatch_snapshot", (1.40, 0, 1.05), (0.40, 0.55, 0.05))], "Overhead moving obstruction during withdrawal", "Hold the same hatch at its initial raised position; match retreat motion and initial state."),
    ]
    return [_variant(name, obstacles, feature, control,
                     note="STATIC SNAPSHOT ONLY: primitives do not include hinges, inertia, actuators, spring/damping or motion. Add and validate the actual dynamic mechanism before studying moving-obstacle timing or forces.")
            for name, obstacles, feature, control in cases]


def get_families() -> list[dict]:
    """Return twelve independent family definitions without shared mutable state."""
    return deepcopy(FAMILIES)


def get_scenes() -> list[dict]:
    """Return 120 distinct static geometry recipes, never simulated outcomes.

    V01-V07 are designated development geometries; V08-V10 are reserved validation
    geometries. This split is declared before any patch selection. Do not use
    held-out contacts to select a patch and then report them as held-out evidence.
    """
    scenes = []
    builders = (_f01, _f02, _f03, _f04, _f05, _f06, _f07, _f08, _f09, _f10, _f11, _f12)
    for family, build in zip(FAMILIES, builders):
        for index, variant in enumerate(build(), start=1):
            scene = deepcopy(family)
            scene.update(variant)
            scene.update({
                "scene_id": f"{family['family_id']}-V{index:02d}",
                "variant_index": index,
                "split": "development" if index <= 7 else "held_out",
                "execution_status": "not_run",
                "dimension_status": "proposed_uncalibrated",
                "length_unit": "m",
                "world_axes": "+X forward, +Y left, +Z up",
                "geometry_mode": "static_fixture",
                "initialization_requirement": "Calibrate root pose, joint posture and obstacle clearance against the actual supported motion before execution.",
                "contact_rates": None,
                "best_sensor_area": None,
            })
            scenes.append(scene)
    return scenes
