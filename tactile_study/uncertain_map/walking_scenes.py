"""Existing walking geometry with variant-independent initial/destination hints."""
import math
import xml.etree.ElementTree as ET

import mujoco

from ..restart.scenes import build_tree, specification


def walking_specification(family, variant):
    if family not in ('W01', 'W02', 'W04'):
        raise ValueError('Walking families only')
    truth = specification(family, variant)
    truth['start_pose'] = [0., 0., 0.]
    truth['physics_revision'] = 3
    truth['revision_scope'] = 'Same scene collision geometry; shared reset prior and hidden layout. W04 destination fixed across variants.'
    if family == 'W04':
        truth['goal'] = {'kind': 'position_region', 'center_xy': [3.8, 0.], 'radius_m': .35}
    return truth


def build_walking_tree(family, variant):
    return build_tree(family, variant)


def build_walking_scene(family, variant):
    truth = walking_specification(family, variant)
    model = mujoco.MjModel.from_xml_string(ET.tostring(build_walking_tree(family, variant), encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:7] = model.qpos0[:7]
    data.qpos[:2] = truth['start_pose'][:2]
    yaw = truth['start_pose'][2]
    data.qpos[3:7] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    mujoco.mj_forward(model, data)
    return model, data, truth
