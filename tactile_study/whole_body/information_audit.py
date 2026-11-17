"""Saved-input contract for the whole-body versus distal-only experiment."""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from ..uncertain_map.information_audit import PACKET_KEYS as BASE_PACKET_KEYS, PROPRIO_KEYS, verify_snapshots
from ..uncertain_map.reporting import write, sha
from .analysis import DISTAL_PARTS, STANCE_PARTS, MODES, profile

SKIN_KEYS = {'body_part', 'side', 'point_base_m', 'normal_base', 'force_n', 'is_support',
             'taxel_id', 'robot_link_name', 'point_link_m', 'anatomical_region', 'normal_link'}
PACKET_KEYS = BASE_PACKET_KEYS | {'uncertainty_profile', 'skin_strategy', 'navigation_uncertainty_profile','navigation_uncertainty','tactile_coverage'}
_AUDIT_SOURCE_SHA256=sha(__file__)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_packet(packet, mode, expected_profile='nominal'):
    if mode not in MODES: raise ValueError('Unknown whole-body sensor condition')
    if set(packet)-PACKET_KEYS: raise ValueError('Undeclared packet fields: '+str(set(packet)-PACKET_KEYS))
    required={'proprioception','local_skin','support_odometry_skin_only','derived_odometry','uncertainty_profile',
              'support_odometry_shared_between_conditions','environment_skin_available'}
    if required-set(packet):raise ValueError('Required navigation channels missing: '+str(required-set(packet)))
    if packet['support_odometry_shared_between_conditions'] is not True or packet['environment_skin_available'] is not True:
        raise ValueError('Both modes must retain declared distal environment skin and shared stance odometry')
    if packet.get('uncertainty_profile') != expected_profile:
        raise ValueError('Missing or mismatched canonical packet uncertainty_profile')
    if packet.get('navigation_uncertainty_profile',expected_profile) != expected_profile:
        raise ValueError('Conflicting uncertainty_profile alias')
    if packet.get('navigation_uncertainty',expected_profile) != expected_profile:
        raise ValueError('Conflicting low-task uncertainty_profile alias')
    if packet.get('skin_strategy',mode) != mode:
        raise ValueError('Packet skin strategy differs from experiment mode')
    if packet.get('tactile_coverage',mode) != mode:
        raise ValueError('Packet tactile coverage differs from experiment mode')
    if set(packet['proprioception'])-PROPRIO_KEYS: raise ValueError('Undeclared proprioception fields')
    for key in ('local_skin', 'support_odometry_skin_only'):
        for c in packet.get(key, []):
            if set(c)-SKIN_KEYS: raise ValueError('Undeclared or non-local tactile field')
            if c['is_support'] and c['body_part'] not in STANCE_PARTS:
                raise ValueError('Broad-body task cue mislabeled as common stance')
            if 'normal_base' in c and c['is_support'] != (c['body_part'] in STANCE_PARTS and c['normal_base'][2]>=.7):
                raise ValueError('Runtime stance classification disagrees with measured gravity-frame normal')
            if key == 'support_odometry_skin_only':
                if not c['is_support'] or c['body_part'] not in STANCE_PARTS:
                    raise ValueError('Non-stance cue exposed through common odometry channel')
            elif mode == 'distal_only' and c['body_part'] not in DISTAL_PARTS:
                raise ValueError('Broad-body skin reached distal-only navigation')
            for vector in ('point_base_m', 'normal_base', 'point_link_m', 'normal_link'):
                if vector in c and (np.shape(c[vector]) != (3,) or not np.isfinite(c[vector]).all()):
                    raise ValueError('Invalid local tactile vector')
    uncertainty = packet.get('derived_odometry', {}).get('navigation_uncertainty', {})
    actual_profile = uncertainty.get('profile', 'nominal')
    if actual_profile != expected_profile:
        raise ValueError('Saved navigation profile differs from trial profile')
    if uncertainty and uncertainty.get('low_level_imu_unchanged') is not True:
        raise ValueError('Navigation stress must not corrupt low-level balance IMU')
    forbidden = {'qpos', 'qvel', 'root_position', 'world_position', 'true_pose', 'actual_pose',
                 'actual_pose_xy_yaw', 'point_world_m', 'counterpart_geom_name', 'evaluator_truth',
                 'clean_increment', 'true_gyro_bias', 'sampled_gyro_bias'}
    def visit(value):
        if isinstance(value, dict):
            if forbidden.intersection(value): raise ValueError('Oracle state in navigation packet')
            for child in value.values(): visit(child)
        elif isinstance(value, list):
            for child in value: visit(child)
    visit(packet)


def validate_run(root, run):
    root, run = Path(root), Path(run)
    metrics = read(run/'metrics.json')
    source = verify_snapshots(run, metrics.get('protocol_source_hashes', {}))
    prior = read(run/'prior_map.json')
    digest = hashlib.sha256(json.dumps(prior, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != metrics.get('public_prior_sha256'): raise ValueError('Public prior hash changed')
    if 'topology_hint' in prior: raise ValueError('Exact metric route hints in public prior')
    hashes = {n: sha(run/n) for n in ('metrics.json', 'permitted_inputs.jsonl.gz', 'trajectory.npz',
                                    'controller.json', 'prior_map.json', 'sensor_contract.json')}
    replay_path=run/'permitted_input_replay_audit.json'
    replay=read(replay_path) if replay_path.exists() else None
    hashes['permitted_input_replay_audit.json']=sha(replay_path) if replay else None
    if replay and (replay.get('status')!='passed' or replay.get('permitted_inputs_sha256') not in (None,hashes['permitted_inputs.jsonl.gz'])):
        raise ValueError('Replay failed or no longer matches permitted inputs')
    hashes['audit_source'] = _AUDIT_SOURCE_SHA256
    cache = root/'analysis_cache'; cache.mkdir(parents=True, exist_ok=True)
    target = cache/(hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:24]+'.whole_inputs.json')
    if target.exists():
        saved = read(target)
        if saved.get('sources') == hashes: return saved['audit']
    with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
        expected_steps, expected_times = trace['physics_step'][:-1].copy(), trace['time_s'][:-1].copy()
    steps, times = [], []; local, common = 0, 0
    with gzip.open(run/'permitted_inputs.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            packet = json.loads(line)
            validate_packet(packet, metrics['strategy'], profile(metrics))
            steps.append(packet['step']); times.append(packet['time_s'])
            local += len(packet['local_skin']); common += len(packet.get('support_odometry_skin_only', []))
    if not np.array_equal(expected_steps, steps) or not np.allclose(expected_times, times, atol=1e-9, rtol=0):
        raise ValueError('Input packets do not cover every preterminal state sample')
    controller = read(run/'controller.json')
    if metrics.get('protocol_source_hashes', {}).get('policy') not in (None, controller.get('policy_sha256')):
        raise ValueError('Controller policy hash disagrees with protocol')
    for key in ('world_pose_to_controller', 'vision_to_controller', 'global_translation_to_controller',
                'global_pose_input', 'vision_input', 'runtime_qpos_assignment'):
        if controller.get(key) is True: raise ValueError('Disallowed controller input or state assignment')
    audit = {'passed': True, 'input_packets_checked': len(steps), 'local_skin_records': local,
             'shared_stance_records': common, 'snapshot_files_checked': len(source),
             'public_prior_sha256': digest, 'strategy': metrics['strategy'], 'uncertainty_profile': profile(metrics),
             'saved_replay_status':replay.get('status') if replay else 'not_yet_available',
             'replay_input_digest_verified':bool(replay and replay.get('permitted_inputs_sha256')==hashes['permitted_inputs.jsonl.gz']),
             'scope': 'Saved packet allowlist, sensor-mask semantics, sample alignment and frozen source hashes. Source review and replay are also required; this is not a proof of arbitrary code isolation.',
             'control_scope': 'Distal-only masks non-distal navigation skin; common eligible support odometry, encoders and the learned balance-controller IMU remain.'}
    write(target, {'sources': hashes, 'audit': audit})
    return audit
