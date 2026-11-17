"""Walking matrix/source/pair audit; native bijections are audited by reporting."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .walking_prior import public_prior, prior_sha256
from .walking_replay import digest
from ..restart.controllers.duet import POLICY, CONTRACT
from ..restart.run import save_json


def audit(campaign):
    campaign = Path(campaign).resolve()
    read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
    protocol = read(campaign/'campaign_protocol.json')
    expected = {(f, v, s, mode) for f in protocol['families'] for v in protocol['variants']
                for s in protocol['seeds'] for mode in protocol['strategies']}
    records, problems, model_hashes, frozen_sources = {}, [], {}, {}
    policy_hash, contract_hash = digest(POLICY), digest(CONTRACT)
    source_root = Path(__file__).resolve().parents[1]
    for name, expected_hash in protocol['source_hashes'].items():
        frozen_sources[name] = digest(source_root/name)
        if frozen_sources[name] != expected_hash:
            problems.append('Current frozen source differs: '+name)
    snapshots_checked = 0
    for path in sorted(campaign.glob('*/metrics.json')):
        run, metrics = path.parent, read(path)
        key = (metrics['family_id'], metrics['variant'], metrics['seed'], metrics['strategy'])
        if key in records:
            problems.append('Duplicate key: '+str(key))
        if read(run/'audit.json')['status'] != 'passed':
            problems.append('Original coordinate audit did not pass: '+run.name)
        sources = read(run/'protocol_source_hashes.json')
        if {k: v for k, v in sources.items() if k != 'policy'} != protocol['source_hashes']:
            problems.append('Executed source protocol differs: '+run.name)
        if sources != metrics['protocol_source_hashes']:
            problems.append('Metrics source manifest differs: '+run.name)
        expected_protocol_id = hashlib.sha256(json.dumps({'sources':sources,'uncertainty_profile':protocol['uncertainty_profile']}, sort_keys=True).encode()).hexdigest()
        if metrics['pairing_protocol_id'] != expected_protocol_id or metrics['protocol_sha256'] != expected_protocol_id:
            problems.append('Protocol identifier does not match frozen sources: '+run.name)
        for name, expected_hash in sources.items():
            if name == 'policy':
                continue
            if digest(run/'source_snapshot'/name) != expected_hash:
                problems.append(f'Executed source snapshot differs: {run.name}:{name}')
            snapshots_checked += 1
        if metrics['uncertainty_profile'] != protocol['uncertainty_profile'] or metrics['navigation_uncertainty_profile'] != metrics['uncertainty_profile']:
            problems.append('Uncertainty profile differs: '+run.name)
        controller = read(run/'controller.json')
        if sources.get('policy') != policy_hash or controller['policy_sha256'] != policy_hash or controller['contract_sha256'] != contract_hash:
            problems.append('Pinned policy/contract changed: '+run.name)
        prior = read(run/'prior_map.json')
        if prior != public_prior(metrics['family_id']) or prior_sha256(prior) != metrics['public_prior_sha256']:
            problems.append('Shared public prior differs: '+run.name)
        if metrics['duration_budget_s'] != protocol['duration_s']:
            problems.append('Duration budget differs: '+run.name)
        evaluator_truth_hash = digest(run/'evaluator_truth.json')
        model_hash = metrics['model_sha256']
        model_path = run/'model.mjb'
        stat = model_path.stat()
        # Reuse only physically identical hardlinks, never a declared digest alone.
        model_identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if model_identity not in model_hashes:
            model_hashes[model_identity] = digest(model_path)
        if model_hashes[model_identity] != model_hash:
            problems.append('Saved binary model differs: '+run.name)
        with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
            initial = trace['qpos'][0].copy()
            initial_velocity = trace['qvel'][0].copy()
            if len(trace['time_s']) != metrics['sampled_frames']+1:
                problems.append('Sample/terminal count differs: '+run.name)
        events = read(run/'navigation_events.json')
        geometry = read(run/'learned_local_geometry.json')
        records[key] = {'run_id': run.name, 'family_id': metrics['family_id'], 'variant': metrics['variant'],
            'seed': metrics['seed'], 'strategy': metrics['strategy'], 'success': metrics['success'],
            'termination_reason': metrics['termination_reason'], 'model_sha256': model_hash,
            'evaluator_truth_sha256': evaluator_truth_hash,
            'public_prior_sha256': metrics['public_prior_sha256'], 'pairing_protocol_id': metrics['pairing_protocol_id'],
            'duration_budget_s': metrics['duration_budget_s'], 'uncertainty_profile':metrics['uncertainty_profile'],
            'controller_sha256':digest(run/'controller.json'), 'initial_qpos': initial.tolist(),
            'initial_qvel': initial_velocity.tolist(),
            'xy_pose_rmse_m': metrics['xy_pose_rmse_m'], 'duration_s': metrics['duration_s'],
            'non_support_contact_observed': metrics['non_support_contact_observed'],
            'tactile_triggered_decisions': metrics['tactile_triggered_decisions'],
            'learned_boundary_cells': metrics['learned_boundary_cells']}
    if set(records) != expected:
        problems.append({'missing': sorted(expected-set(records)), 'unexpected': sorted(set(records)-expected)})
    pairs = []
    for family in protocol['families']:
        for variant in protocol['variants']:
            for seed in protocol['seeds']:
                a, b = records.get((family, variant, seed, 'whole_body')), records.get((family, variant, seed, 'distal_only'))
                if a is None or b is None:
                    continue
                for name in ('initial_qpos', 'initial_qvel', 'model_sha256', 'evaluator_truth_sha256', 'public_prior_sha256', 'pairing_protocol_id', 'duration_budget_s', 'controller_sha256', 'uncertainty_profile'):
                    if a[name] != b[name]:
                        problems.append(f'Pair differs: {family} V{variant} S{seed} {name}')
                pairs.append({'family_id': family, 'variant': variant, 'seed': seed,
                              'whole_body_success': a['success'], 'distal_only_success': b['success']})
    for row in records.values():
        row.pop('initial_qpos')
        row.pop('initial_qvel')
    summaries = {}
    for family in protocol['families']:
        summaries[family] = {}
        for strategy in protocol['strategies']:
            group = [r for r in records.values() if r['family_id'] == family and r['strategy'] == strategy]
            summaries[family][strategy] = {'attempts': len(group), 'successes': sum(r['success'] for r in group),
                'contact_free_attempts_retained': sum(not r['non_support_contact_observed'] for r in group),
                'mean_trial_xy_rmse_m': float(np.mean([r['xy_pose_rmse_m'] for r in group])) if group else None,
                'tactile_triggered_decisions': sum(r['tactile_triggered_decisions'] for r in group)}
    result = {'schema': 'whole_body_walking_scientific_audit_v1', 'status': 'passed' if not problems else 'failed',
              'campaign': campaign.name, 'uncertainty_profile':protocol['uncertainty_profile'], 'expected_attempts': len(expected), 'observed_attempts': len(records),
              'matched_pairs': len(pairs), 'problems': problems, 'family_summaries': summaries,
              'current_source_freeze_verified': frozen_sources == protocol['source_hashes'],
              'source_snapshots_checked': snapshots_checked, 'unique_saved_model_file_identities_hashed': len(model_hashes),
              'model_hash_cache_key': 'filesystem device, inode, size and modification time; declared digests never used as cache identity',
              'pinned_policy_and_contract_verified': True, 'all_failure_and_zero_contact_attempts_retained': True,
              'mask_scope': 'Distal-only retains hand/wrist/foot/ankle navigation skin; other body parts masked before pose/map/route/reflex. Identical fixed eligible stance odometry remains in both.',
              'native_contact_checks': 'Existing per-run coordinate audits required. Independent native-to-surface bijections and input-packet whitelist/mask checks are performed by the reporting warm-cache adapter, not duplicated here.',
              'permitted_input_replay_files': [str(p.relative_to(campaign)) for p in campaign.glob('*/permitted_input_replay_audit.json')],
              'pairs': pairs, 'trials': list(records.values()), 'audit_source_sha256': digest(__file__)}
    save_json(campaign/'scientific_audit.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'observed_attempts', 'matched_pairs', 'problems', 'family_summaries')}, indent=2), flush=True)
    if problems:
        raise ValueError('Walking paired source/matrix audit failed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=Path('study/tactile_navigation_whole_body/runs/walking_whole_body_nominal_v01'))
    audit(parser.parse_args().campaign)
