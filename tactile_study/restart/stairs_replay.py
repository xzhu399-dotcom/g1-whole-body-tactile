"""Replay W03 belief/actions exclusively from recorded permitted inputs.

Deliberately does not load trajectory.npz, evaluator logs, metrics or native
contact rows. The binary model supplies robot FK only; native data is never
created. The prior, sensor packets and seed reconstruct every estimator update.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .localization import TactilePoseFilter
from .sensors import RobotLocalSensors, StanceOdometry
from .stair_height import TactilePriorHeight
from .stair_touch_recovery import RiserPoseProposals
from .stairs_run import StairTouchSupervisor


def discrepancy(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b): raise AssertionError('Replay dictionary keys differ')
        return max((discrepancy(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): raise AssertionError('Replay array lengths differ')
        return max((discrepancy(x, y) for x, y in zip(a, b)), default=0.)
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return abs(float(a)-float(b))
    if a != b: raise AssertionError(f'Replay nonnumeric value differs: {a!r} versus {b!r}')
    return 0.


def replay(directory, *, seed, output):
    directory, output = Path(directory), Path(output)
    project = Path(__file__).resolve().parents[2]
    source_hashes = json.loads((directory/'source_hashes.json').read_text())
    mismatch = [name for name, expected in source_hashes.items()
                if hashlib.sha256((project/name).read_bytes()).hexdigest() != expected]
    if mismatch: raise ValueError('Source differs from saved run: '+str(mismatch))
    prior = json.loads((directory/'prior_map.json').read_text())
    protocol = json.loads((directory/'protocol.json').read_text())
    if protocol['controller_kind'] != 'rough_prior': raise ValueError('This replay targets the rough-prior W03 protocol')
    model = mujoco.MjModel.from_binary_path(str(directory/'model.mjb'))
    sensors = RobotLocalSensors(model, seed=seed+1000)
    odometry = StanceOdometry(sensors, initial_ground_height=prior['ground_height_m'])
    particle_filter = TactilePoseFilter(prior, prior['prior_start_pose_xy_yaw'], prior['initial_pose_std'], seed=seed+2000)
    vertical = TactilePriorHeight(prior)
    proposals = RiserPoseProposals(prior, seed=seed+3000)
    navigator = StairTouchSupervisor(prior, speed=protocol['speed_command_m_s'], allow_reverse=False, start_delay_s=0.)
    maxima = {'odometry': 0., 'vertical_pose': 0., 'pose_proposal': 0., 'belief': 0., 'navigation_action': 0.}
    exact = dict.fromkeys(maxima, True)
    count = 0
    with gzip.open(directory/'permitted_inputs.jsonl.gz', 'rt', encoding='utf-8') as inputs, gzip.open(directory/'navigation.jsonl.gz', 'rt', encoding='utf-8') as nav:
        for text, nav_text in zip(inputs, nav, strict=True):
            packet, expected = json.loads(text), json.loads(nav_text)
            t, local, proprio = packet['time_s'], packet['local_skin'], packet['proprioception']
            raw = odometry.update(t, proprio, local)
            maxima['odometry'] = max(maxima['odometry'], discrepancy(raw, packet['derived_odometry']))
            exact['odometry'] &= raw == packet['derived_odometry']
            if raw['dt_s'] > 0:
                particle_filter.predict(raw['delta_body_xy_m'], raw['delta_yaw_rad'], raw['dt_s'],
                                        translation_std_m=raw['translation_std_m'], yaw_std_rad=raw['yaw_std_rad'])
            corrected, event = vertical.update(t, raw, local, particle_filter.particles, particle_filter.weights)
            maxima['vertical_pose'] = max(maxima['vertical_pose'], discrepancy(event, packet['map_tactile_height']))
            exact['vertical_pose'] &= event == packet['map_tactile_height']
            proposal = proposals.update(t, particle_filter, local, corrected['base_height_estimate_m'], corrected['height_std_m'])
            maxima['pose_proposal'] = max(maxima['pose_proposal'], discrepancy(proposal, packet['tactile_pose_proposal']))
            exact['pose_proposal'] &= proposal == packet['tactile_pose_proposal']
            particle_filter.update_contacts(t, sensors.public_contacts(local), base_height_m=corrected['base_height_estimate_m'],
                                            height_std_m=corrected['height_std_m'])
            belief = particle_filter.estimate()
            action = navigator.update(t, belief, local, corrected)
            maxima['belief'] = max(maxima['belief'], discrepancy(belief, expected['belief']))
            maxima['navigation_action'] = max(maxima['navigation_action'], discrepancy(action, expected['action']))
            exact['belief'] &= belief == expected['belief']; exact['navigation_action'] &= action == expected['action']
            count += 1
    result = {'status': 'passed' if max(maxima.values()) <= 1e-12 else 'failed',
              'run': directory.name, 'seed': seed, 'frames_replayed': count,
              'maximum_absolute_numeric_error': maxima, 'exact_json_value_match': exact,
              'riser_pose_proposals_replayed': len(proposals.events), 'contact_recoveries_replayed': navigator.riser_events,
              'forbidden_artifacts_not_loaded': ['trajectory.npz', 'evaluator.jsonl.gz', 'evaluator_truth.json', 'metrics.json',
                                                 'native_contacts.jsonl.gz', 'sensor_surface_contacts.jsonl.gz'],
              'allowed_artifacts': ['prior_map.json', 'protocol.json', 'source_hashes.json',
                                    'model.mjb used only for robot FK shadow', 'permitted_inputs.jsonl.gz', 'navigation.jsonl.gz'],
              'source_snapshot_matches_current_implementation': True,
              'replay_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'permitted_inputs_sha256': hashlib.sha256((directory/'permitted_inputs.jsonl.gz').read_bytes()).hexdigest(),
              'limitation': 'Replays pose/vertical/proposal/navigation state, not a hardware experiment or a new physics rollout.'}
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'passed': raise AssertionError('Permitted-input replay diverged')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); replay(args.run, seed=args.seed, output=args.output)
