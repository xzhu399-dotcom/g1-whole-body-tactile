"""Frozen paired matrices; measured campaigns refresh reports and videos by default."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import hashlib
from pathlib import Path
import time

from .low_run import execute, source_hashes, DEFAULT_STUDY
from tactile_study.restart.run import save_json


def existing_record(directory, expected, hashes, protocol_sha256):
    """Resume only an intact, identity-matched completed trial."""
    directory = Path(directory)
    row = json.loads((directory/'metrics.json').read_text(encoding='utf-8'))
    audit = json.loads((directory/'audit.json').read_text(encoding='utf-8'))
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f'Preserved trial identity mismatch: {directory.name} {key}')
    if audit.get('status') != 'passed' or row.get('protocol_source_hashes') != hashes:
        raise ValueError(f'Preserved trial audit/source mismatch: {directory.name}')
    if row['cohort'] != 'development' and row.get('protocol_sha256') != protocol_sha256:
        raise ValueError(f'Preserved trial protocol mismatch: {directory.name}')
    for name, digest in hashes.items():
        snapshot = directory/'source_snapshot'/name
        if not snapshot.is_file() or hashlib.sha256(snapshot.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Preserved snapshot mismatch: {directory.name} {name}')
    return {key: row[key] for key in ('run_id', 'family_id', 'variant', 'seed', 'strategy', 'success', 'termination_reason', 'duration_s', 'non_support_contact_frames', 'tactile_triggered_decisions', 'xy_pose_rmse_m')}


def worker(task):
    output, kwargs = task
    try:
        result = execute(output, **kwargs)
        return {key: result[key] for key in ('run_id', 'family_id', 'variant', 'seed', 'strategy', 'success', 'termination_reason', 'duration_s', 'non_support_contact_frames', 'tactile_triggered_decisions', 'xy_pose_rmse_m')}
    except Exception as error:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        save_json(directory / 'execution_error.json', {'type': type(error).__name__, 'error': repr(error), 'kwargs': kwargs})
        return {'run_id': directory.name, 'execution_error': repr(error)}


def run(root, *, revision, families, variants, seeds, duration=45., workers=2, development=False, navigation_uncertainty="nominal",
        refresh_outputs=True, qualification_gate=None):
    root = Path(root).resolve()
    campaign = root / ('development' if development else 'runs') / revision
    campaign.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    protocol = {'schema': 'whole_body_low_paired_protocol_v1', 'families': families, 'variants': variants, 'seeds': seeds,
                'strategies': ['whole_body', 'distal_only'], 'duration_budget_s': duration, 'navigation_uncertainty': navigation_uncertainty,
                'uncertainty_profile': navigation_uncertainty,
                'source_hashes': hashes, 'zero_contact_and_failed_trials_retained': True,
                'same_initial_pose_and_public_prior_for_both_modes': True,
                'control': 'Distal-only retains hands/wrists/feet/ankles for navigation; whole-body includes proximal limbs/head/torso. Common stance-limb odometry and low-level proprioception unchanged',
                'success': 'Independent physical passage, never a touch-count quota',
                'common_exploration': 'Both coverage conditions use the same bounded local body arcs and torso-pitch scan until available touch changes behavior',
                'motor_limitations': 'Crawl starts and ends prone. Bounded waist residual changes back envelope, not guaranteed vertical clearance; negative forward commands are gait modulation, not demonstrated backward locomotion or guaranteed physical stopping. C02 uses compact-guard crouch and may succeed without body contact.',
                'localization_limitations': 'Low tasks use uncertain support/IMU odometry and a touch-derived local obstacle sketch; this is not calibrated global tactile SLAM.',
                'physics_revision': 4}
    protocol_file = campaign / 'campaign_protocol.json'
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Frozen protocol differs; use a fresh revision')
    else:
        save_json(protocol_file, protocol)
    protocol_digest = hashlib.sha256(protocol_file.read_bytes()).hexdigest()
    tasks, existing = [], []
    for family in families:
        for variant in variants:
            for seed in seeds:
                for strategy in protocol['strategies']:
                    directory = campaign / f'{family}-V{variant:02d}-S{seed:02d}-{strategy}'
                    cohort = 'development' if development else 'measured' if strategy == 'whole_body' else 'control'
                    if (directory / 'metrics.json').exists() and (directory / 'audit.json').exists():
                        existing.append(existing_record(directory, {'family_id':family, 'variant':variant, 'seed':seed,
                            'run_id':directory.name, 'strategy':strategy, 'cohort':cohort,
                            'uncertainty_profile':navigation_uncertainty, 'navigation_uncertainty':navigation_uncertainty,
                            'duration_budget_s':duration}, hashes, protocol_digest))
                        continue
                    if directory.exists():
                        raise ValueError(f'Partial trial preserved: {directory}')
                    tasks.append((str(directory), {'family': family, 'variant': variant, 'seed': seed,
                        'duration': duration, 'strategy': strategy, 'navigation_uncertainty': navigation_uncertainty, 'cohort': cohort,
                        'protocol': str(protocol_file), 'study_root': str(root)}))
    rows = []
    started = time.perf_counter()
    state = {'execution_errors': []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(worker, task) for task in tasks]):
            rows.append(future.result())
            state = {'completed_new': len(rows), 'completed_existing': len(existing),
                     'planned': len(tasks) + len(existing), 'wallclock_s': time.perf_counter() - started,
                     'execution_errors': [row for row in rows if 'execution_error' in row],
                     'successes': {family: {strategy: sum(row.get('success', False) and row.get('family_id') == family and row.get('strategy') == strategy for row in rows+existing)
                                   for strategy in protocol['strategies']} for family in families}}
            save_json(campaign / 'progress.json', state)
            print(json.dumps({'progress': state, 'latest': rows[-1]}, separators=(',', ':')), flush=True)
    if not tasks:
        state = {'completed_new':0, 'completed_existing':len(existing), 'planned':len(existing),
                 'wallclock_s':time.perf_counter()-started, 'execution_errors':[],
                 'successes':{family:{strategy:sum(row.get('success',False) and row['family_id']==family and row['strategy']==strategy for row in existing)
                                     for strategy in protocol['strategies']} for family in families}}
        save_json(campaign/'progress.json',state)
    integrity = {'status': 'passed' if hashes == source_hashes() and not state['execution_errors'] else 'failed',
                 'source_hashes_before': hashes, 'source_hashes_after': source_hashes(),
                 'planned': len(tasks) + len(existing), 'completed': len(rows) + len(existing)}
    save_json(campaign / 'campaign_integrity.json', integrity)
    if integrity['status'] != 'passed':
        raise RuntimeError('Campaign source or execution integrity failed; evidence preserved')
    if refresh_outputs and not development:
        # The launcher is outside the frozen physics hash. Refresh creates a new
        # immutable report revision; it never changes completed trial evidence.
        state_file = campaign / 'post_run_refresh.json'
        save_json(state_file, {'status': 'running', 'videos': True, 'study_root': str(root)})
        try:
            from .low_validate_campaign import validate
            from .low_register import register
            from .finalize import finalize
            validate(campaign)
            register(root,campaign,qualification_gate or root/'qualification/low_frozen_gate_v05.json')
            report = finalize(root, fps=20)
            if report.get('status') != 'complete':
                raise RuntimeError('Publication finalization is not complete')
            save_json(state_file, {'status': 'complete', 'videos': True,
                                  'report_revision': report['revision'], 'study_root': str(root),
                                  'finalization_state': str(root/'finalization_state.json')})
        except Exception as error:
            saved = json.loads(state_file.read_text(encoding='utf-8'))
            if saved['status'] == 'running':
                save_json(state_file, {'status': 'failed', 'videos': True, 'error': repr(error),
                                      'study_root': str(root), 'trial_evidence_preserved': True})
            raise
    return rows+existing


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--families', nargs='+', default=['C01', 'C02', 'C03'])
    parser.add_argument('--variants', nargs='+', type=int, default=list(range(1, 11)))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(101, 111)))
    parser.add_argument('--navigation-uncertainty', choices=['nominal', 'drift'], default='nominal')
    parser.add_argument('--duration', type=float, default=45.)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--qualification-gate', type=Path,
                        help='Passed physical gate for this exact source closure; changed source needs a fresh qualification')
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--no-refresh', action='store_true',
                        help='Defer report/images/video refresh for coordinated multi-family batches')
    args = parser.parse_args()
    run(args.root, revision=args.revision, families=args.families, variants=args.variants, seeds=args.seeds,
        duration=args.duration, workers=args.workers, development=args.development, navigation_uncertainty=args.navigation_uncertainty,
        refresh_outputs=not args.no_refresh, qualification_gate=args.qualification_gate)
