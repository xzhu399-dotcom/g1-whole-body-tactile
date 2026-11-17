"""Replay coarse walking decisions from permitted sensor packets, without truth."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import mujoco

from .walking_prior import public_prior, prior_sha256
from .walking import WalkingNavigator
from ..uncertain_map.walking_belief import WalkingBelief
from .common import STRATEGIES, DISTAL_PARTS, STANCE_PARTS, NavigationUncertainty
from ..uncertain_map.information_audit import PROPRIO_KEYS, SKIN_KEYS
from .information_audit import validate_packet as validate_shared_packet
from ..restart.sensors import RobotLocalSensors, SensorConfig, StanceOdometry
from ..restart.stairs_replay import discrepancy
from ..restart.run import save_json


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()



PACKET_KEYS = {'time_s','step','proprioception','local_skin','derived_odometry','environment_skin_available',
    'skin_strategy','uncertainty_profile','navigation_uncertainty_profile','support_odometry_skin_only',
    'support_odometry_shared_between_conditions'}
LOCAL_KEYS = SKIN_KEYS | {'normal_link','anatomical_region'}
ODOMETRY_KEYS = {'delta_body_xy_m','delta_yaw_rad','delta_height_m','translation_frame',
    'base_height_estimate_m','dt_s','status','height_source','stance_sides','support_links',
    'stance_disagreement_m','translation_std_m','yaw_std_rad','yaw_coordinate_valid','height_std_m',
    'estimated_travel_m','navigation_uncertainty'}

def validate_packet(packet,strategy,profile):
    validate_shared_packet(packet,strategy,profile)
    if set(packet) != PACKET_KEYS:
        raise ValueError('Walking packet fields differ: '+str(set(packet)^PACKET_KEYS))
    if set(packet['proprioception'])-PROPRIO_KEYS:
        raise ValueError('Undeclared proprioception fields')
    if set(packet['derived_odometry'])-ODOMETRY_KEYS:
        raise ValueError('Undeclared derived navigation fields')
    if packet['skin_strategy']!=strategy or packet['uncertainty_profile']!=profile or packet['navigation_uncertainty_profile']!=profile:
        raise ValueError('Mask/profile does not match saved packet')
    if packet['environment_skin_available'] is not True or packet['support_odometry_shared_between_conditions'] is not True:
        raise ValueError('Distal-only retains environmental distal skin and common support channel')
    for key in ('local_skin','support_odometry_skin_only'):
        for c in packet[key]:
            if set(c)-LOCAL_KEYS:
                raise ValueError('Nonlocal metadata in tactile packet')
            if key=='support_odometry_skin_only' and (not c['is_support'] or c['body_part'] not in STANCE_PARTS or c['normal_base'][2]<.7):
                raise ValueError('Ineligible common stance contact')
            if key=='local_skin' and strategy=='distal_only' and c['body_part'] not in DISTAL_PARTS:
                raise ValueError('Broader body skin reached distal-only navigation')
    forbidden={'qpos','qvel','root_position','world_position','true_pose','actual_pose','actual_pose_xy_yaw',
        'point_world_m','counterpart_geom_name','evaluator_truth','clean_increment','heading_bias','scale_bias'}
    def visit(value):
        if isinstance(value,dict):
            if set(value)&forbidden:raise ValueError('Forbidden exact state or realized disturbance in packet')
            for v in value.values():visit(v)
        elif isinstance(value,list):
            for v in value:visit(v)
    visit(packet)


def replay(run, *, seed, strategy, uncertainty_profile='nominal', output=None):
    run = Path(run)
    source_root = Path(__file__).resolve().parents[1]
    read = lambda name: json.loads((run/name).read_text(encoding='utf-8'))
    hashes = read('protocol_source_hashes.json')
    for name, expected in hashes.items():
        if name == 'policy':
            continue
        if digest(source_root/name) != expected or digest(run/'source_snapshot'/name) != expected:
            raise ValueError(f'Executed/current source differs: {name}')
    if strategy not in STRATEGIES:
        raise ValueError('Unrecognized strategy')
    prior, contract = read('prior_map.json'), read('sensor_contract.json')
    family = prior['family_id']
    if family not in ('W01', 'W02', 'W04') or prior != public_prior(family):
        raise ValueError('Not a shared coarse walking-family prior')
    model = mujoco.MjModel.from_binary_path(str(run/'model.mjb'))
    sensors = RobotLocalSensors(model, seed=seed+1000, config=SensorConfig(**contract['sensor']))
    odometry = StanceOdometry(sensors, initial_ground_height=prior['ground_height_m'])
    estimator = WalkingBelief(prior, seed=seed+2000)
    if asdict(estimator.filter.config) != contract['pose_filter']:
        raise ValueError('Pose filter contract differs')
    uncertainty = NavigationUncertainty(seed+3000, profile=uncertainty_profile)
    if contract['navigation_uncertainty'] != uncertainty.contract() or contract['skin_strategy'] != strategy:
        raise ValueError('Saved uncertainty or mask contract differs')
    navigator = WalkingNavigator(prior, family)
    maxima = dict.fromkeys(('odometry', 'pose_belief', 'navigation_action', 'accepted_contact_count',
                            'final_pose_snapshot', 'contact_boundary_memory', 'navigation_events'), 0.)
    count, environmental_records, support_records = 0, 0, 0
    with gzip.open(run/'permitted_inputs.jsonl.gz', 'rt', encoding='utf-8') as inputs, gzip.open(run/'navigation.jsonl.gz', 'rt', encoding='utf-8') as expected_stream:
        for raw, expected_raw in zip(inputs, expected_stream, strict=True):
            packet, expected = json.loads(raw), json.loads(expected_raw)
            validate_packet(packet, strategy, uncertainty_profile)
            local, t = packet['local_skin'], packet['time_s']
            environmental_records += sum(not c['is_support'] for c in local)
            support_records += len(packet['support_odometry_skin_only'])
            increment = odometry.update(t, packet['proprioception'], packet['support_odometry_skin_only'])
            increment = uncertainty.apply_increment(t, increment)
            maxima['odometry'] = max(maxima['odometry'], discrepancy(increment, packet['derived_odometry']))
            if increment['dt_s'] > 0:
                estimator.predict(increment['delta_body_xy_m'], increment['delta_yaw_rad'], increment['dt_s'],
                                  translation_std_m=increment['translation_std_m'], yaw_std_rad=increment['yaw_std_rad'])
            estimator.update_contacts(t, sensors.public_contacts(local),
                                      base_height_m=increment['base_height_estimate_m'], height_std_m=increment['height_std_m'])
            belief = estimator.estimate()
            action = navigator.update(t, belief, local, fused_contact_count=estimator.used_contacts)
            maxima['pose_belief'] = max(maxima['pose_belief'], discrepancy(belief, expected['belief']))
            maxima['navigation_action'] = max(maxima['navigation_action'], discrepancy(action, expected['action']))
            maxima['accepted_contact_count'] = max(maxima['accepted_contact_count'], discrepancy(estimator.used_contacts, expected['independent_contacts_fused']))
            count += 1
    maxima['final_pose_snapshot'] = discrepancy(estimator.snapshot(), read('final_belief.json'))
    maxima['contact_boundary_memory'] = discrepancy(navigator.map.snapshot(), read('learned_local_geometry.json'))
    maxima['navigation_events'] = discrepancy(navigator.events, read('navigation_events.json'))
    result = {'status': 'passed' if max(maxima.values()) <= 1e-12 else 'failed',
              'run': run.name, 'family_id': family, 'seed': seed, 'strategy': strategy, 'uncertainty_profile':uncertainty_profile,
              'sampled_frames_replayed': count, 'maximum_absolute_numeric_error': maxima,
              'environmental_skin_records': environmental_records, 'support_skin_records': support_records,
              'geometry_cells_reconstructed': len(navigator.map.cells),
              'tactile_decisions_replayed': sum(bool(e.get('tactile_triggered')) for e in navigator.events),
              'public_prior_sha256': prior_sha256(prior), 'source_snapshot_matches_current_implementation': True,
              'forbidden_artifacts_not_loaded': ['metrics.json', 'trajectory.npz', 'evaluator_truth.json',
                    'evaluator.jsonl.gz', 'native_contacts.jsonl.gz', 'sensor_surface_contacts.jsonl.gz'],
              'allowed_artifacts': ['prior_map.json', 'sensor_contract.json', 'protocol_source_hashes.json',
                    'source_snapshot', 'model.mjb for robot FK only', 'permitted_inputs.jsonl.gz',
                    'navigation.jsonl.gz and final estimator/navigation output only as comparison targets'],
              'support_odometry_exception': 'Both modes recompute the identical eligible stance channel; distal-only navigation receives hand/wrist/foot/ankle skin. Drift is regenerated once from its seed, not trusted from saved increments',
              'permitted_inputs_sha256': digest(run/'permitted_inputs.jsonl.gz'),
              'replay_source_sha256': digest(__file__),
              'scope': 'Exact estimator/local-memory/high-level-action replay; does not establish hardware sensor realism or calibrated pose covariance'}
    save_json(Path(output) if output else run/'permitted_input_replay_audit.json', result)
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'passed':
        raise AssertionError('Permitted-input walking replay diverged')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--strategy', choices=list(STRATEGIES), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--uncertainty-profile', choices=['nominal','drift'], default='nominal')
    args = parser.parse_args()
    replay(args.run, seed=args.seed, strategy=args.strategy, uncertainty_profile=args.uncertainty_profile, output=args.output)
