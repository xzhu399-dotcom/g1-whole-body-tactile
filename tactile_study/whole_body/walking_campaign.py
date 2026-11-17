"""Frozen paired walking experiments: whole-body versus distal environmental skin."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import time

from .walking_run import execute, DEFAULT_STUDY, SOURCE_FILES
from .common import STRATEGIES





def source_hashes():
    source_root = Path(__file__).parents[1]
    return {name: hashlib.sha256((source_root/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def save(path, value):
    temporary = path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    # Windows readers can briefly deny replacement of a file they have open.
    # Preserve the old complete document and retry the metadata operation only.
    for attempt in range(40):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.05)


def existing_record(folder, expected, *, family, variant, seed, strategy, duration, uncertainty_profile, cohort):
    metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    audit = json.loads((folder/'audit.json').read_text(encoding='utf-8'))
    identity = (metrics['family_id'], metrics['variant'], metrics['seed'], metrics['strategy'], metrics['duration_budget_s'],metrics['navigation_uncertainty_profile'],metrics['cohort'])
    if identity != (family, variant, seed, strategy, duration,uncertainty_profile,cohort) or audit.get('status') != 'passed':
        raise ValueError(f'Existing trial identity/audit differs: {folder}')
    hashes = metrics['protocol_source_hashes']
    if {k: v for k, v in hashes.items() if k != 'policy'} != expected:
        raise ValueError(f'Existing trial source protocol differs: {folder}')
    from ..uncertain_map.information_audit import verify_snapshots
    verify_snapshots(folder, hashes)
    return {'run': str(folder), 'ok': True, 'family_id': family, 'variant': variant,
            'seed': seed, 'strategy': strategy, 'success': metrics['success'],
            'termination_reason': metrics['termination_reason'], 'reused_completed_evidence': True}


def worker(task):
    output, kwargs, expected = task
    if source_hashes() != expected:
        raise ValueError('Source changed during frozen paired campaign')
    try:
        result = execute(output, **kwargs)
        return {'run': str(output), 'ok': True, 'family_id': result['family_id'],
                'variant': result['variant'], 'seed': result['seed'], 'strategy': result['strategy'],
                'success': result['success'], 'termination_reason': result['termination_reason']}
    except Exception as error:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        record = {'run': str(output), 'ok': False, 'error': repr(error), 'kwargs': kwargs}
        save(folder/'execution_error.json', record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--revision', default='walking_whole_body_nominal_v01')
    parser.add_argument('--families', nargs='+', default=['W01', 'W02', 'W04'])
    parser.add_argument('--variants', type=int, nargs='+', default=list(range(1, 11)))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(101, 111)))
    parser.add_argument('--duration', type=float, default=110.)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no-refresh', action='store_true')
    parser.add_argument('--cohort',choices=['development','measured'],default='measured')
    parser.add_argument('--uncertainty-profile',choices=['nominal','drift'],default='nominal')
    arguments = parser.parse_args()
    campaign = arguments.root/'runs'/arguments.revision
    campaign.mkdir(parents=True, exist_ok=True)
    frozen = source_hashes()
    protocol = {'schema':'whole_body_walking_paired_matrix_v1','cohort':arguments.cohort,'uncertainty_profile':arguments.uncertainty_profile,'navigation_uncertainty_profile':arguments.uncertainty_profile, 'source_hashes': frozen,
                'families': arguments.families, 'variants': arguments.variants, 'seeds': arguments.seeds,
                'strategies': list(STRATEGIES), 'duration_s': arguments.duration,
                'initial_pose_std': [.10, .10, .10],
                'map_information': 'Same family-level coarse prior for every hidden variant',
                'control': 'Whole body versus distal-only environmental skin before pose/map/navigation/reflex; common eligible stance odometry and gait/probe logic retained',
                'completion': 'Physical task predicate identical for both strategies; no required contact count',
                'failed_and_zero_contact_trials_retained': True}
    protocol_path = campaign/'campaign_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Existing revision differs; choose a fresh directory')
    save(protocol_path, protocol)
    pending, existing = [], []
    for family in arguments.families:
        for variant in arguments.variants:
            for seed in arguments.seeds:
                for strategy in protocol['strategies']:
                    folder = campaign/f'{family}-V{variant:02d}-S{seed:02d}-{strategy}'
                    if (folder/'metrics.json').exists() and (folder/'audit.json').exists():
                        existing.append(existing_record(folder, frozen, family=family, variant=variant,
                            seed=seed, strategy=strategy, duration=arguments.duration,uncertainty_profile=arguments.uncertainty_profile,cohort=('development' if arguments.cohort=='development' else 'measured' if strategy=='whole_body' else 'control')))
                        continue
                    if folder.exists():
                        raise ValueError(f'Partial attempt preserved: {folder}')
                    pending.append((str(folder), {'family': family, 'variant': variant, 'seed': seed,
                        'duration': arguments.duration, 'strategy': strategy, 'study_root': str(arguments.root),
                        'uncertainty_profile':arguments.uncertainty_profile, 'cohort': 'development' if arguments.cohort=='development' else 'measured' if strategy == 'whole_body' else 'control'}, frozen))
    started = time.perf_counter()
    results = []
    if existing and (campaign/'progress.json').exists() and not (campaign/'progress_before_resume.json').exists():
        save(campaign/'progress_before_resume.json', json.loads((campaign/'progress.json').read_text(encoding='utf-8')))
    def progress_record():
        all_results = existing+results
        return {'completed_new': len(results), 'completed_existing': len(existing),
                'planned': len(pending)+len(existing), 'execution_errors': [r for r in all_results if not r['ok']],
                'wallclock_s': time.perf_counter()-started,
                'successes_by_family_strategy': {f'{family}/{strategy}': sum(r.get('success', False)
                    and r.get('family_id') == family and r.get('strategy') == strategy for r in all_results)
                    for family in arguments.families for strategy in protocol['strategies']}}
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        for future in as_completed([pool.submit(worker, task) for task in pending]):
            results.append(future.result())
            progress = progress_record()
            save(campaign/'progress.json', progress)
            print(json.dumps(progress), flush=True)
    save(campaign/'progress.json', progress_record())
    intact = source_hashes() == frozen
    save(campaign/'campaign_integrity.json', {'status': 'passed' if intact and all(r['ok'] for r in results) else 'failed',
         'source_hashes_before': frozen, 'source_hashes_after': source_hashes(),
         'all_requested_attempts_finalized': len(results)+len(existing) == len(pending)+len(existing)})
    if not intact or any(not r['ok'] for r in results):
        raise RuntimeError('Campaign failed; inspect retained evidence')
    if not arguments.no_refresh and arguments.cohort=='measured':
        from .walking_register import register
        from .finalize import finalize
        register(arguments.root,campaign,ensure_replays=True)
        finalize(arguments.root)


if __name__ == '__main__':
    main()
