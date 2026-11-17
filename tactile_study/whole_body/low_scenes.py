"""Hidden underbody debris and partial overhead features for whole-body touch.

These are declared rigid rescue fixtures. New protrusions have an alternate
lateral lane; their presence is not permission to teleport or push the robot.
"""
from __future__ import annotations
from copy import deepcopy
import math
import xml.etree.ElementTree as ET
import mujoco

from tactile_study.uncertain_map.low_scenes import low_specification as previous_specification, build_low_tree as previous_tree
from tactile_study.restart.scenes import camera_metadata, COVER_NAME

GEOMETRY_REVISION = 'whole_body_longitudinal_debris_and_rounded_back_rails_v03'


def additional_features(family, variant):
    index = variant-1
    sign = 1. if index % 2 == 0 else -1.
    if family not in ('C01', 'C02', 'C03'):
        raise ValueError('Expected a low-posture family')
    if family == 'C02':
        # Shoulder-height intrusion downstream of the main crouch aperture.
        return [{'name': 'shoulder_side_baffle', 'kind': 'box', 'role': 'obstacle',
                 'pos': [1.85+.035*(index%4), sign*(.43+.015*(index//2)), .72],
                 'size': [.18, .13, .13], 'rgba': [.68, .43, .20, 1.],
                 'meaning': 'Partial shoulder-height wall bracket; opposite side remains open'}]
    first = 1.35+.055*(index%5) if family == 'C01' else 1.62+.04*(index%5)
    radius = .060+.004*(index%3)
    return [
        {'name': 'rounded_floor_debris', 'kind': 'capsule', 'role': 'obstacle',
         'pos': [first, -sign*(.15+.01*(index//2)), radius],
         'size': [radius, .20, 0.], 'quat': [math.sqrt(.5), 0., math.sqrt(.5), 0.],
         'rgba': [.42, .32, .22, 1.],
         'meaning': 'Longitudinal rounded floor pipe; a narrower head path and a wider chest/limb path can differ'},
        {'name': 'partial_overhead_protrusion', 'kind': 'capsule', 'role': 'obstacle',
         'pos': [first+.63, sign*(.10+.02*(index//2)), .350+.006*(index%3)+.07],
         'size': [.07, .10, 0.], 'quat': [math.sqrt(.5), math.sqrt(.5), 0., 0.],
         'rgba': [.42, .49, .54, 1.],
         'meaning': 'Rounded partial-width underbody rail, with an alternate lateral lane; no sharp-edged capture pocket'},
    ]


def low_specification(family, variant):
    result = deepcopy(previous_specification(family, variant))
    if family == 'C02':
        clearance = .94+.009*(variant-1)
        for item in result['obstacles']:
            if item['name'] == 'overhead_duct':
                item['pos'][2] = clearance+item['size'][2]
            elif item['name'] in ('duct_left_support', 'duct_right_support'):
                item['pos'][2] = item['size'][2] = clearance/2
        for checkpoint in result['checkpoints']:
            checkpoint['maximum_robot_surface_z_m'] = clearance-.01
        for region in result['motion_regions']:
            region['clearance_m'] = clearance
        result['varied_feature'] = f'Duct clearance={clearance:.3f}m; hidden lateral aperture offset and shoulder baffle side'
        result['qualified_clearance_design'] = '0.94..1.021m chosen from empty-floor compact-guard deep-fold envelope (observed maximum0.925m), before measured trials'
    result['obstacles'] += additional_features(family, variant)
    result.update(physics_revision=4, geometry_revision=GEOMETRY_REVISION,
                  physical_additions='Rounded low debris and partial overhead/body-height intrusions; exact positions and dimensions hidden',
                  public_prior_contract='Same family-level coarse prior for every variant; no realized rib positions or passable-side hints',
                  motor_feasibility_required=True)
    return result


def build_low_tree(family, variant):
    tree = previous_tree(family, variant)
    world = tree.find('worldbody')
    if family == 'C02':
        clearance = .94+.009*(variant-1)
        for geom in world.findall('geom'):
            name = geom.get('name', '')
            if name.endswith('__overhead_duct'):
                pos = list(map(float, geom.get('pos').split()))
                size = list(map(float, geom.get('size').split()))
                pos[2] = clearance+size[2]
                geom.set('pos', ' '.join(map(str, pos)))
            elif name.endswith(('__duct_left_support', '__duct_right_support')):
                pos = list(map(float, geom.get('pos').split()))
                size = list(map(float, geom.get('size').split()))
                pos[2] = size[2] = clearance/2
                geom.set('pos', ' '.join(map(str, pos)))
                geom.set('size', ' '.join(map(str, size)))
    for feature in additional_features(family, variant):
        props = {'name': 'scene__obstacle__'+feature['name'], 'type': feature['kind'],
                 'pos': ' '.join(map(str, feature['pos'])),
                 'size': ' '.join(map(str, feature['size'])),
                 'rgba': ' '.join(map(str, feature['rgba'])),
                 'contype': '8', 'conaffinity': '5', 'friction': '.6 .005 .0001'}
        if 'quat' in feature:
            props['quat'] = ' '.join(map(str, feature['quat']))
        ET.SubElement(world, 'geom', **props)
    tree.set('model', f'whole_body_{family}_V{variant:02d}')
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
                 obstacle_geom_ids=[model.geom(f"scene__{item['role']}__{item['name']}").id for item in truth['obstacles']])
    return model, data, truth
