"""Physical low-task realizations hidden from the family-wide public prior."""
from copy import deepcopy
import xml.etree.ElementTree as ET
import mujoco

from tactile_study.restart.scenes import build_tree, specification, camera_metadata, CAMERA_NAME, COVER_NAME


def _offset(family, variant):
    sign = 1. if (variant - 1) % 2 == 0 else -1.
    return sign * ((.20 + .02 * ((variant - 1) // 2)) if family == 'C01'
                   else (.16 + .02 * ((variant - 1) // 2))) if family in ('C01', 'C02') else 0.


def _moved(name, family):
    if family == 'C01':
        return name.startswith(('vehicle_', 'wheel_'))
    return family == 'C02' and name in ('overhead_duct', 'duct_left_support', 'duct_right_support')


def low_specification(family, variant):
    if family not in ('C01', 'C02', 'C03'):
        raise ValueError('Low task family required')
    result = deepcopy(specification(family, variant))
    offset = _offset(family, variant)
    for obstacle in result['obstacles']:
        if _moved(obstacle['name'], family):
            obstacle['pos'][1] += offset
    if family in ('C01', 'C02'):
        for checkpoint in result['checkpoints']:
            checkpoint['y_interval_m'] = [y + offset for y in checkpoint['y_interval_m']]
    result.update(physics_revision=3, geometry_revision='uncertain_low_lateral_registration_qualified_v3',
                  evaluator_only_lateral_offset_m=offset,
                  public_prior_contract='Identical family-level prior across all ten variants; this realization is evaluator-only.',
                  executed_scope='Prone entry and exit' if family != 'C02' else 'Feet-supported crouch and upright recovery')
    return result


def build_low_tree(family, variant):
    tree = build_tree(family, variant)
    offset = _offset(family, variant)
    for geom in tree.findall('.//worldbody//geom'):
        name = geom.get('name', '')
        item_name = name.split('__', 2)[-1]
        if name.startswith('scene__') and _moved(item_name, family):
            values = [float(v) for v in geom.get('pos', '0 0 0').split()]
            values[1] += offset
            geom.set('pos', ' '.join(map(str, values)))
    tree.set('model', f'uncertain_{family}_{variant:02d}')
    return tree


def build_low_scene(family, variant):
    truth = low_specification(family, variant)
    model = mujoco.MjModel.from_xml_string(ET.tostring(build_low_tree(family, variant), encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    truth.update(camera=camera_metadata(model, data),
                 cover={'geom_id': model.geom(COVER_NAME).id, 'name': COVER_NAME,
                        'collision_masks': [0, 0], 'adds_mass': False},
                 obstacle_geom_ids=[model.geom(f"scene__{o['role']}__{o['name']}").id for o in truth['obstacles']])
    return model, data, truth
