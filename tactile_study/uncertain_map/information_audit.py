"""Independent saved-input audit; this is not a proof of arbitrary program isolation."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .coarse_prior import prior_sha256

ROOT = Path(__file__).resolve().parents[2]
PACKET_KEYS = {'time_s', 'step', 'proprioception', 'local_skin', 'derived_odometry',
               'environment_skin_available', 'support_odometry_shared_between_conditions',
               'navigation_skin_enabled', 'support_odometry_skin_only',
               'common_support_odometry_exception', 'environmental_skin_available',
               'derived_body_rear_offset_x_m', 'derived_body_lateral_bounds_m'}
SKIN_KEYS = {'body_part', 'side', 'point_base_m', 'normal_base', 'force_n', 'is_support',
             'taxel_id', 'robot_link_name', 'point_link_m'}
PROPRIO_KEYS = {'joint_positions_rad', 'joint_velocities_rad_s', 'imu_gravity_body',
                'imu_angular_velocity_body_rad_s', 'imu_roll_pitch_rad',
                'navigation_axis', 'heading_axis_valid'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_packet(packet, mode):
    """Reject raw world-coordinate/identity additions, and enforce the control mask."""
    unknown = set(packet)-PACKET_KEYS
    if unknown:
        raise ValueError('Undeclared navigation input fields: '+str(sorted(unknown)))
    unknown = set(packet['proprioception'])-PROPRIO_KEYS
    if unknown:
        raise ValueError('Undeclared proprioceptive fields: '+str(sorted(unknown)))
    for key in ('local_skin', 'support_odometry_skin_only'):
        for contact in packet.get(key, []):
            unknown = set(contact)-SKIN_KEYS
            if unknown:
                raise ValueError('Nonlocal skin metadata: '+str(sorted(unknown)))
            if key == 'support_odometry_skin_only' and not contact['is_support']:
                raise ValueError('Environmental contact in support-only odometry exception')
            if mode == 'navigation_skin_off' and not contact['is_support']:
                raise ValueError('Environmental skin reached the masked navigation condition')
    if mode == 'navigation_skin_off':
        if packet.get('environment_skin_available') or packet.get('environmental_skin_available') or packet.get('navigation_skin_enabled'):
            raise ValueError('Masked condition declares environmental skin enabled')
    # This is a declared derived kinematic estimate. It must never contain a raw root state.
    forbidden = {'qpos', 'qvel', 'root_position', 'world_position', 'true_pose', 'actual_pose',
                 'actual_pose_xy_yaw', 'point_world_m', 'counterpart_geom_name', 'evaluator_truth'}
    def recursive(value):
        if isinstance(value, dict):
            bad = forbidden.intersection(value)
            if bad: raise ValueError('Forbidden raw state in input packet: '+str(sorted(bad)))
            for child in value.values(): recursive(child)
        elif isinstance(value, list):
            for child in value: recursive(child)
    recursive(packet)


def verify_snapshots(run, source_hashes):
    if not source_hashes:
        raise ValueError('No source snapshot hashes')
    checked = {}
    snapshot = (Path(run)/'source_snapshot').resolve()
    for name, expected in source_hashes.items():
        if name == 'policy': continue
        path = (snapshot/name).resolve()
        if snapshot not in path.parents:
            raise ValueError('Source snapshot path escapes snapshot directory')
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Executed source snapshot missing or changed: '+name)
        checked[name] = expected
    return checked


def validate_run(root, run):
    root, run = Path(root), Path(run)
    metrics = read(run/'metrics.json')
    checked = verify_snapshots(run, metrics.get('protocol_source_hashes', {}))
    prior = read(run/'prior_map.json')
    if prior_sha256(prior) != metrics.get('public_prior_sha256'):
        raise ValueError('Declared public prior hash differs from saved prior')
    if 'topology_hint' in prior:
        raise ValueError('Exact metric route hints are not part of the coarse-prior contract')
    files = ('permitted_inputs.jsonl.gz', 'trajectory.npz', 'metrics.json', 'prior_map.json', 'controller.json', 'sensor_contract.json')
    hashes = {name: digest(run/name) for name in files}
    cache = root/'analysis_cache'
    cache.mkdir(parents=True, exist_ok=True)
    cachefile = cache/(hashlib.sha256((str(run.resolve())+digest(__file__)).encode()).hexdigest()[:24]+'.inputs.json')
    if cachefile.is_file():
        saved = read(cachefile)
        if saved.get('source_sha256') == hashes:
            return saved['audit']
    with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
        steps, times = trace['physics_step'][:-1].copy(), trace['time_s'][:-1].copy()
    observed_steps = []; observed_times = []; total_skin = 0; support_retained = 0
    with gzip.open(run/'permitted_inputs.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            packet = json.loads(line)
            validate_packet(packet, metrics['strategy'])
            observed_steps.append(packet['step']); observed_times.append(packet['time_s'])
            total_skin += len(packet['local_skin'])
            support_retained += len(packet.get('support_odometry_skin_only', []))
    if not np.array_equal(steps, observed_steps) or not np.allclose(times, observed_times, rtol=0., atol=1e-9):
        raise ValueError('Permitted-input packets do not align with every preterminal trajectory sample')
    controller = read(run/'controller.json')
    for key in ('world_pose_to_controller', 'vision_to_controller', 'global_translation_to_controller',
                'global_pose_input', 'vision_input', 'runtime_qpos_assignment'):
        if controller.get(key) is True:
            raise ValueError('Disallowed controller input/state assignment: '+key)
    if metrics.get('protocol_source_hashes', {}).get('policy') not in (None, controller.get('policy_sha256')):
        raise ValueError('Controller policy hash disagrees with protocol')
    audit = {'passed': True, 'input_packets_checked': len(observed_steps), 'local_skin_records': total_skin,
             'separate_support_odometry_records': support_retained, 'snapshot_files_checked': len(checked),
             'public_prior_sha256': prior_sha256(prior), 'strategy': metrics['strategy'],
             'scope': 'Saved packet whitelist, mask and sample alignment plus immutable executed snapshots; source review is still required to establish actual information flow',
             'control_scope': 'Environmental navigation skin disabled; common support/stance kinematics remain'}
    cachefile.write_text(json.dumps({'source_sha256': hashes, 'audit': audit}, indent=2), encoding='utf-8')
    return audit
