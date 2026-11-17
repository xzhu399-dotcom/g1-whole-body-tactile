"""Reproduce low-task decisions exclusively from saved permitted sensor packets.

This audit does not open trajectories, native world contacts, evaluator logs or
truth layouts. The compiled model supplies robot FK/Jacobians only. It verifies
recorded odometry and body extents rather than trusting those derived fields.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from .low_tasks import CoarseOdometryBelief, WholeBodyLowNavigator
from .low_run import source_hashes
from .common import support_skin, filter_skin, anatomical_region, NavigationUncertainty, DISTAL_PARTS, ODOMETRY_SUPPORT_PARTS
from tactile_study.restart.sensors import RobotLocalSensors, StanceOdometry
from tactile_study.restart.controllers.c02_waist_tasks import robot_projection_bounds
from tactile_study.restart.run import save_json


def compare(actual, expected, path='value', tolerance=1e-9):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise AssertionError(f'{path}: keys differ')
        for key in expected:
            compare(actual[key], expected[key], path + '.' + key, tolerance)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AssertionError(f'{path}: lengths differ')
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f'{path}[{index}]', tolerance)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not np.isclose(actual, expected, rtol=0., atol=tolerance):
            raise AssertionError(f'{path}: {actual!r} != {expected!r}')
    elif actual != expected:
        raise AssertionError(f'{path}: {actual!r} != {expected!r}')


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        yield from (json.loads(row) for row in stream)


def audit(directory):
    directory = Path(directory)
    metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
    if metrics['protocol_source_hashes'] != source_hashes():
        raise ValueError('Replay code differs from executed snapshot; replay that revision separately')
    prior = json.loads((directory / 'prior_map.json').read_text(encoding='utf-8'))
    family, strategy = metrics['family_id'], metrics['strategy']
    model = mujoco.MjModel.from_binary_path(str(directory / 'model.mjb'))
    sensors = RobotLocalSensors(model, seed=1000 + metrics['seed'],
                                navigation_axis='body_x' if family == 'C02' else 'body_z')
    odometry = StanceOdometry(sensors, initial_ground_height=0., flat_support_height_constraint=False)
    belief = CoarseOdometryBelief(prior)
    navigator = WholeBodyLowNavigator(prior, family, strategy=strategy)
    uncertainty = NavigationUncertainty(seed=metrics['seed']+4000, profile=metrics['uncertainty_profile'])
    count = 0
    for packet, recorded in itertools.zip_longest(records(directory / 'permitted_inputs.jsonl.gz'),
                                                  records(directory / 'navigation.jsonl.gz')):
        if packet is None or recorded is None:
            raise AssertionError('Permitted input and navigation log lengths differ')
        if packet['uncertainty_profile'] != metrics['uncertainty_profile']:
            raise AssertionError('Uncertainty profile differs')
        supports = packet['support_odometry_skin_only']
        if any(h['body_part'] not in ODOMETRY_SUPPORT_PARTS or not h['is_support'] or h['normal_base'][2] < .7 for h in supports):
            raise AssertionError('Broad-body task skin entered common odometry')
        if strategy == 'distal_only' and any(h['body_part'] not in DISTAL_PARTS for h in packet['local_skin']):
            raise AssertionError('Proximal body skin reached distal-only navigator')
        increment = uncertainty.apply_increment(packet['time_s'], odometry.update(packet['time_s'], packet['proprioception'], supports))
        for h in packet['local_skin']:
            bid = sensors.model.body(h['robot_link_name']).id
            normal_link = (sensors.shadow.xmat[bid].reshape(3,3).T @ np.asarray(h['normal_base'])).tolist()
            compare(normal_link, h['normal_link'], 'anatomical_normal_from_robot_FK')
            compare(anatomical_region(h['body_part'], h['side'], h['point_link_m'], normal_link), h['anatomical_region'], 'body_anatomical_region')
        compare(increment, packet['derived_odometry'], 'rederived_odometry')
        if increment['dt_s'] > 0:
            belief.predict(increment)
        estimate = belief.estimate()
        compare(estimate, recorded['belief'], 'belief')
        angle = estimate['mean_xy_yaw'][2]
        rear, _ = robot_projection_bounds(model, sensors.shadow, np.array([np.cos(angle), -np.sin(angle), 0.]))
        lateral = robot_projection_bounds(model, sensors.shadow, np.array([np.sin(angle), np.cos(angle), 0.]))
        compare(rear, packet['derived_body_rear_offset_x_m'], 'robot_only_FK_rear')
        compare(list(lateral), packet['derived_body_lateral_bounds_m'], 'robot_only_FK_lateral')
        action = navigator.update(packet['time_s'], estimate, packet['local_skin'],
                                  body_rear_offset_x_m=rear, body_lateral_bounds_m=lateral)
        compare(action, recorded['action'], 'navigation_action')
        count += 1
    compare(navigator.events, json.loads((directory / 'navigation_events.json').read_text(encoding='utf-8')), 'decisions')
    compare(navigator.sketch.snapshot(), json.loads((directory / 'observed_local_map.json').read_text(encoding='utf-8')), 'local_map')
    evidence = {'status': 'passed', 'run_id': metrics['run_id'], 'samples_replayed': count,
                'uncertainty_profile': metrics['uncertainty_profile'],
                'permitted_inputs_sha256': hashlib.sha256((directory/'permitted_inputs.jsonl.gz').read_bytes()).hexdigest(),
                'navigation_log_sha256': hashlib.sha256((directory/'navigation.jsonl.gz').read_bytes()).hexdigest(),
                'odometry_recomputed_from_encoders_imu_and_common_support_skin': True,
                'body_bounds_recomputed_from_robot_only_FK': True,
                'all_navigation_actions_and_discrete_decisions_reproduced': True,
                'all_touch_sketch_updates_reproduced': True,
                'trajectory_native_world_contacts_evaluator_and_truth_layout_opened': False,
                'model_use': 'Robot relative kinematics and Jacobians only; no environment query',
                'source_hashes_verified': True,
                'replay_auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(directory / 'permitted_input_replay_audit.json', evidence)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    args = parser.parse_args()
    for directory in args.directories:
        print(json.dumps(audit(directory)), flush=True)
