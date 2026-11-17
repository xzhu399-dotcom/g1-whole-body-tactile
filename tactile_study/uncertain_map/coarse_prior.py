"""Public information budget, independent of hidden scene variant and seed.

Feature ranges describe uncertainty, not collision-free routes. Local geometry
and pose are separate estimates; a touch on an unknown object is not assumed to
be a localization error against the nearest coarse-map wall.
"""
from copy import deepcopy
import hashlib
import json


FAMILIES = ('W01', 'W02', 'W03', 'W04', 'C01', 'C02', 'C03')


def _anchor(name, pos, size):
    return {'name': name, 'kind': 'box', 'pos': pos, 'size': size,
            'quat': [1., 0., 0., 0.], 'map_role': 'uncertain_localization_anchor'}


def public_prior(family):
    if family not in FAMILIES:
        raise ValueError('Unknown scene family')
    value = {
        'schema': 'g1_shared_coarse_prior_v1', 'map_id': family+'-SHARED-COARSE',
        'family_id': family, 'prior_start_pose_xy_yaw': [0., 0., 0.],
        'initial_pose_std': [.10, .10, .10], 'ground_height_m': 0.,
        'map_xy_resolution_m': .5, 'map_position_std_m': .25,
        'surfaces': [], 'topology': [],
        'goal_region': {'center_xy': [4., 0.], 'radius_m': 1.0},
        'information_contract': {
            'shared_across_variants': True, 'hidden_variant_id': True,
            'metric_route_waypoints': False, 'exact_portal_position': False,
            'exact_obstacle_dimensions': False, 'live_vision': False,
            'runtime_world_pose': False,
            'surface_semantics': 'Broad anchors for conservative localization; never a complete occupancy map',
            'goal_semantics': 'Task destination region/direction, not an encoded collision-free route',
        },
    }
    if family == 'W01':
        value.update(topology=['initial left wall', 'one unknown bend', 'far end of second wall'],
                     wall_uncertainty={'initial_wall_y_range_m': [.25, .75],
                         'corner_x_range_m': [1.1, 2.3], 'bend_direction_values': ['left', 'right'],
                         'second_segment_length_range_m': [1.1, 1.9]},
                     goal_region={'center_xy': [2., 0.], 'radius_m': 2., 'semantic': 'Follow the wall around its bend to the far end'})
        # Only a short initial segment is an anchor; the corner is not exposed.
        value['surfaces'] = [_anchor('initial_wall_anchor', [.1, .5, .8], [.65, .05, .8])]
    elif family in ('W02', 'W04'):
        length = 3.75 if family == 'W02' else 4.25
        value['room_bounds_ranges_m'] = {'rear_x': [-.85, -.55], 'far_x': [length-.3, length+.3],
                                        'negative_y': [-1.9, -1.4], 'positive_y': [1.4, 1.9]}
        value['surfaces'] = [_anchor('rear_wall_anchor', [-.75, 0., 1.], [.05, 1.75, 1.])]
        value['surfaces'] += [_anchor('side_wall_anchor_'+str(side), [(length-.7)/2, side*1.75, 1.],
                                     [(length+.7)/2, .05, 1.]) for side in (-1, 1)]
        value['surfaces'].append(_anchor('far_wall_anchor', [length, 0., 1.], [.05, 1.75, 1.]))
        if family == 'W02':
            value.update(topology=['room interior', 'opening somewhere in far wall', 'outside'],
                         opening_uncertainty={'wall': 'positive_x', 'center_y_range_m': [-1., 1.],
                                              'width_range_m': [.75, 1.1]},
                         goal_region={'center_xy': [4.5, 0.], 'radius_m': 1.3, 'semantic': 'Exit through the far-wall opening'})
        else:
            value.update(topology=['room start', 'uncertain furniture zone', 'destination'],
                         obstacle_zones=[{'x_range_m': [.75, 3.6], 'y_range_m': [-1.25, 1.25],
                                          'types': ['cabinet', 'post', 'shelf'], 'positions_and_passable_side': 'unknown'}],
                         goal_region={'center_xy': [3.8, 0.], 'radius_m': .35, 'semantic': 'Known destination coordinate; furniture geometry unknown'})
    elif family == 'W03':
        value.update(topology=['flat approach', 'ascending staircase', 'upper landing'],
                     goal_region={'center_xy': [2.8, 0.], 'radius_m': 1., 'semantic': 'Reach the upper landing'},
                     staircase_uncertainty={'first_riser_x_range_m': [.65, 1.20],
                         'rise_range_m': [.08, .18], 'tread_range_m': [.24, .38],
                         'step_count_values': [3, 4, 5], 'corridor_center_y_range_m': [-.15, .15],
                         'width_range_m': [1.0, 1.3]})
    else:
        value.update(topology=['approach', 'uncertain confined passage', 'far side'],
                     corridor={'axis_heading_rad': 0., 'half_width_range_m': [.55, 1.0]},
                     feature_intervals={'first_feature_x_range_m': [.7, 1.7],
                                        'last_feature_x_range_m': [1.8, 4.6],
                                        'lateral_layout': 'unknown; contact must resolve obstruction side'})
        value['goal_region'] = {'center_xy': [5.0 if family == 'C01' else 3.1 if family == 'C02' else 4.6, 0.],
                                'radius_m': .7, 'semantic': 'Pass the confined region toward the far side'}
        value['clearance_range_m'] = {'C01': [.45, .70], 'C02': [.85, 1.15], 'C03': [.50, 1.10]}[family]
        # Low-task fields can be extended without importing any scene realization.
        try:
            from .low_prior import additional_prior_fields
        except ImportError:
            additional_prior_fields = None
        if additional_prior_fields is not None:
            value.update(additional_prior_fields(family))
    return deepcopy(value)


def prior_sha256(prior):
    return hashlib.sha256(json.dumps(prior, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
