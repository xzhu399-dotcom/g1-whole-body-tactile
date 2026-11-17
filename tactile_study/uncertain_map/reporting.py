"""Audited reporting for the shared-coarse-map experiment and matched controls.

The detailed-map study is historical. This module reuses its native-contact
parser and coordinate renderer, never its map catalog or cohort selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import textwrap
import time
import uuid

import numpy as np

from ..restart import reporting as shared
from ..restart import media
from .coarse_prior import FAMILIES, prior_sha256
from .information_audit import validate_run
from .cache_lock import run_cache_lock
from .campaign_status import load_status, qualification_record, withhold_unqualified

INPUT_AUDIT_SOURCE = Path(validate_run.__code__.co_filename).resolve()

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'study/tactile_navigation_uncertain'
MODES = ('active_touch', 'navigation_skin_off')
LABELS = {'active_touch': 'Active environmental touch',
          'navigation_skin_off': 'Environmental skin disabled; support sensing retained'}
NAMES = {row['id']: row['name'] for row in shared.FAMILIES}
NAMES['W03'] = 'Open-riser stair ascent with contact feedback'
STYLE = 'body{max-width:1640px;margin:30px auto;padding:0 24px;font:18px/1.5 system-ui;color:#203b4d;background:#edf3f6}section{padding:22px;background:white;margin:24px 0}img,video{max-width:100%;width:100%}td,th{padding:7px 14px;text-align:left}details{padding:12px;background:#f0f4f7}.warning{color:#963d2e}code{overflow-wrap:anywhere}'


def read(path):
    return shared.read_json(path)


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    # Keep same-directory atomic replacement without extending a long artifact
    # basename beyond the Windows path limit.
    temporary = path.with_name('.j'+uuid.uuid4().hex[:16]+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except OSError as error:
            if getattr(error, 'winerror', None) not in (32, 33) or attempt == 19: raise
            time.sleep(.03)


def sha(path):
    return media.sha(path)


def csv_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def _copy_alias(source, destination, *, hardlink=False):
    import os
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+'.pending')
    if temporary.exists(): temporary.unlink()
    if hardlink:
        try: os.link(source, temporary)
        except OSError: shutil.copy2(source, temporary)
    else: shutil.copy2(source, temporary)
    temporary.replace(destination)


def contact_intervals(times, durations, totals, *, release_gap_s=.060001):
    """Group touching samples by <=60ms timestamp gap; solver points count once.

    This sampled grouping is not a claim of independent events or an exactly
    observed physical release duration between 50Hz observations.
    """
    times = np.asarray(times, dtype=float)
    durations = np.asarray(durations, dtype=float)
    totals = np.asarray(totals, dtype=float)
    if not (times.shape == durations.shape == totals.shape):
        raise ValueError('Contact-time vectors do not align')
    if np.any(durations <= 0) or np.any(totals < 0):
        raise ValueError('Invalid sampled contact durations/loads')
    touching = totals > 0
    last = None; episodes = 0
    for t in times[touching]:
        if last is None or t-last > release_gap_s: episodes += 1
        last = t
    return {'environment_contact_observed': bool(np.any(touching)),
            'environment_contact_episodes': episodes,
            'environment_contact_duration_s': float(durations[touching].sum()),
            'first_environment_contact_time_s': float(times[touching][0]) if np.any(touching) else None,
            'peak_summed_environment_load_n': float(totals.max()) if len(totals) else 0.,
            'p95_summed_environment_load_while_touching_n': float(np.percentile(totals[touching], 95)) if np.any(touching) else None,
            'sampled_environment_force_time_integral_ns': float(totals@durations)}


def task_contact_definition(family):
    return ('Any >=1N non-flat-ground contact in the stair scene, including elevated treads/landing, front faces, rails and walls'
            if family == 'W03' else 'Non-support contact; includes obstacle touches and failed-trial impacts')


def extra_metrics(root, run):
    """Supplement native occupancy with contact burden and explicit decisions."""
    root, run = Path(root), Path(run)
    metrics = read(run/'metrics.json')
    filenames = ['metrics.json', 'trajectory.npz', 'sensor_surface_contacts.jsonl.gz', 'prior_map.json', 'controller.json']
    filenames += [name for name in ('navigation_events.json', 'sensor_contract.json') if (run/name).is_file()]
    hashes = {name: sha(run/name) for name in filenames}
    cache = root/'analysis_cache'
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((str(run.resolve())+'contact_burden_v5').encode()).hexdigest()[:24]
    cached = cache/(key+'.extra.json')
    if cached.exists():
        record = read(cached)
        if record['source_sha256'] == hashes:
            # Clarify the existing denominator without changing cached numbers.
            return dict(record['metrics'], task_contact_definition=task_contact_definition(metrics['family_id']))
    with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
        times, steps = trace['time_s'].copy(), trace['physics_step'].copy()
        first_qpos = trace['qpos'][0].tolist()
        first_qvel = trace['qvel'][0].tolist()
    index = {int(step): i for i, step in enumerate(steps[:-1])}
    totals = np.zeros(len(index)); parts = set()
    task_totals = np.zeros(len(index)); task_steps_by_part = defaultdict(set)
    body_steps = defaultdict(set)
    with gzip.open(run/'sensor_surface_contacts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['normal_force_n'] >= shared.FORCE_THRESHOLD:
                body_steps[(row['body_part'], 'support' if row['is_support'] else 'environment')].add(index[int(row['step'])])
            if not row['is_support'] and row['normal_force_n'] >= shared.FORCE_THRESHOLD:
                totals[index[int(row['step'])]] += row['normal_force_n']
                parts.add(row['body_part'])
            task_contact = row.get('counterpart_role') in ('support', 'obstacle') if metrics['family_id'] == 'W03' else not row['is_support']
            if task_contact and row['normal_force_n'] >= shared.FORCE_THRESHOLD:
                i = index[int(row['step'])]
                task_totals[i] += row['normal_force_n']
                task_steps_by_part[row['body_part']].add(i)
    result = contact_intervals(times[:-1], np.diff(times), totals)
    task = contact_intervals(times[:-1], np.diff(times), task_totals)
    result.update(task_contact_observed=task['environment_contact_observed'],
                  robot_step_count=len(index),
                  body_contact_step_counts={role: {part: len(body_steps[(part, role)]) for part in shared.PARTS} for role in ('environment', 'support')},
                  task_contact_episodes=task['environment_contact_episodes'],
                  task_contact_duration_s=task['environment_contact_duration_s'],
                  task_contact_definition=task_contact_definition(metrics['family_id']),
                  task_contact_part_time_percent={part: 100*sum(np.diff(times)[list(task_steps_by_part[part])])/(times[-1]-times[0]) for part in shared.PARTS},
                  accepted_geometry_observations=metrics.get('independent_contacts_fused', 0) if metrics['family_id'] == 'W03' else None,
                  accepted_stair_support_geometry_observations=metrics.get('support_geometry_contacts_fused') if metrics['family_id'] == 'W03' else None,
                  accepted_riser_geometry_observations=metrics.get('riser_geometry_contacts_fused') if metrics['family_id'] == 'W03' else None)
    events = read(run/'navigation_events.json') if (run/'navigation_events.json').is_file() else []
    if isinstance(events, dict): events = events.get('events', [])
    explicit = [event for event in events if event.get('tactile_triggered') is True]
    result.update(distinct_environment_contact_parts=sorted(parts),
                  explicitly_tactile_triggered_decisions=len(explicit),
                  tactile_decision_kinds=sorted({event.get('decision_type', event.get('kind', 'unspecified')) for event in explicit}),
                  event_count_definition='Explicit tactile_triggered=true entries only; not every held contact frame or generic probe initiation',
                  prior_sha256=prior_sha256(read(run/'prior_map.json')),
                  initial_qpos=first_qpos,
                  initial_qvel=first_qvel,
                  controller_sha256=hashes['controller.json'],
                  navigation_event_count=len(events),
                  strategy=metrics['strategy'])
    path = metrics.get('path_length_m')
    result['environment_contact_episodes_per_m'] = result['environment_contact_episodes']/path if path is not None and path > 1e-6 else None
    if metrics['strategy'] == 'navigation_skin_off' and explicit:
        raise ValueError('Skin-disabled controller recorded a tactile-triggered decision')
    write(cached, {'source_sha256': hashes, 'metrics': result})
    return result


def quarantine_malformed_cache(root, error):
    """Recover only our derived hashed caches; never reinterpret bad raw JSON."""
    cache = (Path(root).resolve()/'analysis_cache').resolve()
    traceback = error.__traceback__
    origin = None
    while traceback is not None:
        frame = traceback.tb_frame
        filename = Path(frame.f_code.co_filename).resolve()
        if (frame.f_code.co_name in ('read', 'read_json') and 'path' in frame.f_locals
                and filename in (Path(__file__).resolve(), Path(shared.__file__).resolve(),
                                 INPUT_AUDIT_SOURCE)):
            origin = Path(frame.f_locals['path']).absolute()
        traceback = traceback.tb_next
    if origin is None or origin.parent != cache or origin.resolve().parent != cache:
        raise error
    if not re.fullmatch(r'[0-9a-f]{24}(?:\.(?:extra|inputs))?\.json', origin.name):
        raise error
    quarantine = cache/'quarantine'; quarantine.mkdir(exist_ok=True)
    target = quarantine/(origin.name+'__'+uuid.uuid4().hex+'.bad')
    # Both locations are checked within the intended derived-cache directory.
    if cache not in target.resolve().parents: raise ValueError('Invalid cache quarantine target')
    record = {'original_cache': str(origin), 'quarantined_cache': str(target), 'reason': str(error),
              'sha256': sha(origin), 'quarantined_utc': datetime.now(timezone.utc).isoformat(),
              'raw_source_artifacts_modified': False}
    origin.replace(target)
    write(target.with_suffix('.reason.json'), record)
    return record


def audit_summary(root, run):
    # A preparer and a warm-cache worker may discover the same finished trial.
    # Lock the complete read/rebuild sequence, including the legacy JSON writer.
    with run_cache_lock(root, run):
        recoveries = []
        for attempt in range(8):
            try:
                row = shared.summarize_cached(root, run)
                row['information_audit'] = validate_run(root, run)
                row['extra'] = extra_metrics(root, run)
                row['cache_recoveries'] = recoveries
                return row
            except json.JSONDecodeError as error:
                recoveries.append(quarantine_malformed_cache(root, error))
        raise ValueError('Too many malformed derived caches; preserved quarantine records for inspection')


def collect(root):
    cohorts = defaultdict(list); rejected = []; incomplete = []
    for path in sorted((Path(root)/'runs').rglob('metrics.json')):
        if 'source_snapshot' in path.parts: continue
        run = path.parent
        if not (run/'audit.json').is_file(): incomplete.append(str(run)); continue
        try:
            row = audit_summary(root, run)
            metrics = row['metrics']
            if metrics['strategy'] not in MODES: raise ValueError('Unrecognized uncertainty-study control mode')
            if not metrics.get('protocol_sha256'): raise ValueError('Missing declared experiment/source protocol')
            row['protocol'] = shared.protocol_identity(run)
            row['completed_mtime_ns'] = path.stat().st_mtime_ns
            experiment = run.relative_to(Path(root)/'runs').parts[0]
            key = '__'.join((experiment, metrics['cohort'], metrics['strategy'], row['protocol']['sha256'][:12]))
            cohorts[key].append(row)
        except Exception as error:
            failure = {'run': str(run), 'reason': str(error), 'completed_mtime_ns': path.stat().st_mtime_ns}
            try:
                metadata = read(path)
                failure.update({key: metadata.get(key) for key in ('family_id', 'cohort', 'strategy', 'protocol_sha256')})
                failure['campaign'] = run.relative_to(Path(root)/'runs').parts[0]
            except Exception: pass
            rejected.append(failure)
    return dict(cohorts), rejected, incomplete


def _warm_one(arguments):
    root, run = map(Path, arguments)
    try:
        row = audit_summary(root, run)
        return {'run': str(run), 'passed': True, 'cache_recoveries': row['cache_recoveries']}
    except Exception as error:
        return {'run': str(run), 'passed': False, 'reason': str(error)}


def warm_caches(root=DEFAULT_ROOT, *, workers=2):
    """Validate immutable executions without publishing or regenerating figures."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    root = Path(root).resolve()
    runs = sorted(p.parent for p in (root/'runs').rglob('metrics.json')
                  if 'source_snapshot' not in p.parts and (p.parent/'audit.json').is_file())
    results = []; started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_warm_one, (str(root), str(run))) for run in runs]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 25 == 0 or len(results) == len(runs):
                progress = {'audited': len(results), 'planned': len(runs), 'workers': workers,
                            'failures': sum(not result['passed'] for result in results),
                            'elapsed_s': round(time.perf_counter()-started, 1)}
                write(root/'analysis_cache/warm_progress.json', progress)
                print(json.dumps(progress), flush=True)
    audit = {'completed_runs_checked': len(results), 'failed': [r for r in results if not r['passed']],
             'recovered_cache_files': [record for result in results for record in result.get('cache_recoveries', [])],
             'checked_utc': datetime.now(timezone.utc).isoformat(), 'publishes_results': False}
    write(root/'analysis_cache/input_and_native_warm_audit.json', audit)
    print(json.dumps(audit), flush=True)
    return audit


def benchmark_audits(root, names):
    """Time selected first-pass records; callers must select uncached examples."""
    root = Path(root).resolve(); results = []
    for name in names:
        run = root/'runs'/name
        started = time.perf_counter(); summary = shared.summarize_cached(root, run); native = time.perf_counter()
        validate_run(root, run); inputs = time.perf_counter()
        extra_metrics(root, run); finished = time.perf_counter()
        result = {'run': name, 'simulated_s': summary['duration_s'], 'native_summary_s': native-started,
                  'input_audit_s': inputs-native, 'extra_metrics_s': finished-inputs, 'total_wallclock_s': finished-started}
        results.append(result); print(json.dumps(result), flush=True)
    write(root/'analysis_cache/audit_timing_sample.json', {'samples': results,
        'note': 'Elapsed wall clock under current machine contention; not an isolated CPU benchmark. Chosen records were not previously analyzed by this reporter.'})
    return results


def select_current(cohorts, mode):
    """Select protocol by completion time, never by success or contact density."""
    selected = {}
    for family in FAMILIES:
        candidates = []
        for key, runs in cohorts.items():
            subset = [r for r in runs if r['metrics']['family_id'] == family and r['metrics']['strategy'] == mode]
            if not subset: continue
            measured = subset[0]['metrics']['cohort'] in ('measured', 'control')
            candidates.append(((int(measured), max(r['completed_mtime_ns'] for r in subset), key), key))
        selected[family] = max(candidates)[1] if candidates else None
    return selected


def selected_rows(cohorts, selection, family):
    key = selection[family]
    return [r for r in cohorts[key] if r['metrics']['family_id'] == family] if key else []


def enforce_shared_priors(selected, selections):
    """Fail closed before any aggregation when variants reveal different priors."""
    proof, rejected, withheld = {}, [], []
    for family in FAMILIES:
        rows = selected['active_touch'][family]+selected['navigation_skin_off'][family]
        hashes = sorted({r['extra']['prior_sha256'] for r in rows})
        proof[family] = {'canonical_prior_hashes': hashes, 'shared_across_selected_runs': len(hashes) == 1 if rows else None,
                         'attempts_checked': len(rows), 'by_mode': {}}
        for mode in MODES:
            mode_hashes = sorted({r['extra']['prior_sha256'] for r in selected[mode][family]})
            proof[family]['by_mode'][mode] = mode_hashes
            if len(mode_hashes) > 1:
                failure = {'family_id': family, 'strategy': mode,
                    'reason': 'Variants within one selected protocol received different public priors'}
                rejected.append(failure); withheld.append(failure)
                selections[mode][family] = None
                selected[mode][family] = []
    # A different prior between two otherwise-valid revisions is handled by
    # pair_compatible. Those revisions are never pooled into a matched pair.
    return proof, rejected, withheld


def withhold_invalid_current(cohorts, selections, rejected):
    """Never hide a broken new experiment by silently falling back to older results."""
    withheld = []
    for failure in rejected:
        mode, family = failure.get('strategy'), failure.get('family_id')
        if mode not in selections or family not in FAMILIES: continue
        key = selections[mode][family]
        rows = selected_rows(cohorts, selections[mode], family)
        current_rank = (int(rows[0]['metrics']['cohort'] in ('measured', 'control')),
                        max(r['completed_mtime_ns'] for r in rows)) if rows else (-1, -1)
        failed_rank = (int(failure.get('cohort') in ('measured', 'control')), failure['completed_mtime_ns'])
        failed_key = '__'.join((str(failure.get('campaign')), str(failure.get('cohort')), mode,
                               str(failure.get('protocol_sha256'))[:12]))
        if key == failed_key or failed_rank >= current_rank:
            selections[mode][family] = None
            withheld.append({'family_id': family, 'strategy': mode, 'invalid_run': failure['run'],
                             'reason': 'Current protocol is invalid or incomplete after audit; older results are not substituted'})
    return withheld


def aggregate_extra(rows):
    n = len(rows)
    if not n: return {'attempts': 0}
    durations = sum(row['duration_s'] for row in rows)
    distance = sum(row['metrics'].get('path_length_m', 0.) for row in rows)
    episodes = sum(row['extra']['environment_contact_episodes'] for row in rows)
    def mean(key):
        values = [row['extra'][key] for row in rows if row['extra'].get(key) is not None]
        return float(np.mean(values)) if values else None
    return {'attempts': n,
            'robot_steps': sum(row['extra']['robot_step_count'] for row in rows),
            'body_contact_robot_step_percent': {role: {part: 100*sum(row['extra']['body_contact_step_counts'][role][part] for row in rows)/sum(row['extra']['robot_step_count'] for row in rows) for part in shared.PARTS} for role in ('environment', 'support')},
            'successful_zero_environment_contact_trials': sum(row['metrics']['success'] and not row['extra']['environment_contact_observed'] for row in rows),
            'contact_trials': sum(row['extra']['environment_contact_observed'] for row in rows),
            'contact_trial_percent': 100*sum(row['extra']['environment_contact_observed'] for row in rows)/n,
            'task_contact_trials': sum(row['extra']['task_contact_observed'] for row in rows),
            'task_contact_trial_percent': 100*sum(row['extra']['task_contact_observed'] for row in rows)/n,
            'task_contact_episodes': sum(row['extra']['task_contact_episodes'] for row in rows),
            'task_contact_episodes_per_m': sum(row['extra']['task_contact_episodes'] for row in rows)/distance if distance > 1e-6 else None,
            'task_contact_part_time_percent': {part: sum(row['extra']['task_contact_part_time_percent'][part]*row['duration_s'] for row in rows)/durations for part in shared.PARTS},
            'accepted_stair_support_geometry_observations': sum(row['extra'].get('accepted_stair_support_geometry_observations') or 0 for row in rows),
            'accepted_riser_geometry_observations': sum(row['extra'].get('accepted_riser_geometry_observations') or 0 for row in rows),
            'environment_contact_episodes': episodes,
            'environment_contact_episodes_per_m': episodes/distance if distance > 1e-6 else None,
            'environment_contact_time_percent': 100*sum(row['extra']['environment_contact_duration_s'] for row in rows)/durations,
            'tactile_triggered_decisions': sum(row['extra']['explicitly_tactile_triggered_decisions'] for row in rows),
            'trials_with_tactile_triggered_decisions': sum(row['extra']['explicitly_tactile_triggered_decisions'] > 0 for row in rows),
            'mean_trial_peak_summed_environment_load_n': mean('peak_summed_environment_load_n'),
            'maximum_sampled_summed_environment_load_n': max(row['extra']['peak_summed_environment_load_n'] for row in rows),
            'mean_trial_p95_load_while_touching_n': mean('p95_summed_environment_load_while_touching_n'),
            'sampled_environment_force_time_integral_ns': sum(row['extra']['sampled_environment_force_time_integral_ns'] for row in rows)}


def stair_geometry_summary(rows):
    result = {'attempts': len(rows), 'interpretation': 'Approximate joint geometry/height/pose/reflex bundle; neither full reconstruction nor an isolated map/patch effect'}
    for parameter in ('first_riser', 'rise', 'tread', 'step_count'):
        values = [r['metrics'].get('geometry_estimation_evaluator_only', {}).get(parameter) for r in rows]
        values = [v for v in values if v]
        if values:
            result[parameter] = {'attempts': len(values),
                'mean_abs_prior_error': float(np.mean([abs(v['prior_mean']-v['truth_evaluator_only']) for v in values])),
                'mean_abs_posterior_error': float(np.mean([abs(v['posterior_error']) for v in values]))}
    # StairEvaluator records actual-minus-estimated pose, so relative range
    # error is geometry error plus that x error (not absolute map error alone).
    values = [r['metrics']['geometry_estimation_evaluator_only']['first_riser']['posterior_error']
              + r['metrics']['final_pose_error_xy_yaw'][0] for r in rows
              if r['metrics'].get('geometry_estimation_evaluator_only', {}).get('first_riser')
              and r['metrics'].get('final_pose_error_xy_yaw')]
    if values: result['mean_abs_final_relative_first_riser_error_m'] = float(np.mean(np.abs(values)))
    return result


def pair_compatible(active, control):
    """Check realized physics/start/public information before a paired comparison."""
    reasons = []
    for key in ('family_id', 'variant', 'seed', 'model_sha256'):
        if active['metrics'].get(key) != control['metrics'].get(key): reasons.append(key+' differs')
    if active['extra']['prior_sha256'] != control['extra']['prior_sha256']: reasons.append('public prior differs')
    a, b = np.asarray(active['extra']['initial_qpos']), np.asarray(control['extra']['initial_qpos'])
    if a.shape != b.shape or not np.allclose(a, b, atol=1e-10, rtol=0.): reasons.append('initial physical pose differs')
    a, b = np.asarray(active['extra'].get('initial_qvel', [])), np.asarray(control['extra'].get('initial_qvel', []))
    if a.shape != b.shape or not np.allclose(a, b, atol=1e-10, rtol=0.): reasons.append('initial physical velocity differs')
    if active['extra'].get('controller_sha256') != control['extra'].get('controller_sha256'):
        reasons.append('low-level controller or policy differs')
    for key in ('pairing_protocol_id', 'duration_budget_s', 'maximum_duration_s'):
        if active['metrics'].get(key) != control['metrics'].get(key): reasons.append(key+' differs')
    if not active['metrics'].get('pairing_protocol_id'):
        reasons.append('missing common pairing_protocol_id')
    if active['metrics'].get('duration_budget_s') is None:
        reasons.append('missing common duration_budget_s')
    return reasons


def paired_results(active, control):
    def keyed(rows):
        result = {}
        for row in rows:
            key = (row['metrics']['family_id'], row['metrics']['variant'], row['metrics']['seed'])
            if key in result: raise ValueError('Duplicate family/variant/seed in selected cohort')
            result[key] = row
        return result
    a, b = keyed(active), keyed(control)
    paired = []; withheld = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            withheld.append({'key': list(key), 'reasons': ['Missing paired arm']}); continue
        reasons = pair_compatible(a[key], b[key])
        if reasons:
            withheld.append({'key': list(key), 'reasons': reasons}); continue
        row = {'family_id': key[0], 'variant': key[1], 'seed': key[2],
               'active_run': a[key]['run'], 'control_run': b[key]['run']}
        for label, run in (('active', a[key]), ('control', b[key])):
            row[label+'_success'] = bool(run['metrics']['success'])
            row[label+'_duration_s'] = run['duration_s']
            row[label+'_xy_pose_rmse_m'] = run['metrics'].get('xy_pose_rmse_m')
            row[label+'_contact_episodes'] = run['extra']['environment_contact_episodes']
            row[label+'_peak_environment_load_n'] = run['extra']['peak_summed_environment_load_n']
        paired.append(row)
    summaries = {}
    for family in FAMILIES:
        subset = [row for row in paired if row['family_id'] == family]
        summaries[family] = {'paired_attempts': len(subset),
            'active_successes': sum(row['active_success'] for row in subset),
            'control_successes': sum(row['control_success'] for row in subset),
            'active_only_successes': sum(row['active_success'] and not row['control_success'] for row in subset),
            'control_only_successes': sum(row['control_success'] and not row['active_success'] for row in subset),
            'both_successes': sum(row['active_success'] and row['control_success'] for row in subset)}
    return {'pairs': paired, 'withheld_pairs': withheld, 'families': summaries,
            'interpretation': 'Paired whole-controller environmental-skin ablation; support sensing/proprioception remain. Differences are not isolated body-patch effects.'}


def rate_cohort_note(all_attempts=True):
    return ('Every failure and contact-free attempt is retained.' if all_attempts else
            'SUCCESS-ONLY SUBSET: failed trials are excluded here; this figure does not estimate task success.')


def rate_figure(groups, output, title, *, all_attempts=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(16.5, 10.8))
    for axis, role in zip(axes, ('environment', 'support')):
        values = np.full((len(FAMILIES), len(shared.PARTS)), np.nan)
        for i, family in enumerate(FAMILIES):
            group = groups[family]
            if group['attempts']:
                for j, part in enumerate(shared.PARTS):
                    values[i, j] = group['useful_touch']['body_contact_robot_step_percent'][role][part]
        palette = plt.colormaps['YlOrRd'].copy(); palette.set_bad('#e0e7ec')
        plot = axis.imshow(np.ma.masked_invalid(values), vmin=0, vmax=100, aspect='auto', cmap=palette)
        axis.set_xticks(range(len(shared.PARTS)), [p.replace('_', '\n') for p in shared.PARTS], fontsize=10)
        axis.set_yticks(range(len(FAMILIES)), [f+': '+goal_ratio(groups[f])+(' goals' if groups[f]['attempts'] else '') for f in FAMILIES])
        axis.set_title('Non-support contact: includes obstacle touches and fall impacts' if role == 'environment' else 'Support contact: retained separately', loc='left')
        for i in range(len(FAMILIES)):
            for j in range(len(shared.PARTS)):
                v = values[i, j]
                axis.text(j, i, 'N/A' if np.isnan(v) else f'{v:.1f}', ha='center', va='center', color='white' if v > 65 else '#203b4d', fontsize=10)
        fig.colorbar(plot, ax=axis, label='% of recorded 50 Hz robot-steps', fraction=.025)
    fig.suptitle(textwrap.fill(title, 105), fontsize=17)
    fig.text(.5, .02, 'Either-side union at >=1 N per 50 Hz sampled robot-step. Duration-weighted rates remain in the CSVs and surface maps.\n'
             +rate_cohort_note(all_attempts)+'\n'
             'Goal counts use each recorded physical task predicate; no contact quota. N/A means no eligible samples in this displayed cohort, not measured zero.\n'
             'Contact frequency is not demonstrated navigation benefit. Brief probes can be useful; high impact/dwell can be unhelpful.\n'
             'Crawling starts/ends prone unless the selected protocol explicitly demonstrates transitions; proxy surfaces are not mounting CAD.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(.01, .11, .99, .93)); fig.savefig(output, dpi=140); plt.close(fig)


def comparison_figure(groups_by_mode, paired, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(21, 10))
    descriptors = [('success', 'Task completion (%)'), ('task_contact_trial_percent', 'Trials with task contact (%)'),
                   ('task_contact_episodes', 'Task contact episodes (total)'),
                   ('task_contact_episodes_per_m', 'Task contact episodes / metre'),
                   ('xy', 'Mean trial XY pose RMSE (m)'),
                   ('mean_trial_p95_load_while_touching_n', 'Mean trial 95th-percentile non-support load (N)'),
                   ('tactile_triggered_decisions', 'Explicit tactile-triggered decisions (count)'),
                   ('successful_zero_environment_contact_trials', 'Successful trials with zero non-support touch')]
    x = np.arange(len(FAMILIES))
    for axis, (key, title) in zip(axes.flat, descriptors):
        for index, mode in enumerate(MODES):
            values = []
            for family in FAMILIES:
                group = groups_by_mode[mode][family]
                if not group['attempts']: value = None
                elif key == 'success': value = 100*group['successes']/group['attempts']
                elif key == 'xy': value = group['performance'].get('all_attempt_mean_xy_pose_rmse_m')
                else: value = group['useful_touch'].get(key)
                values.append(np.nan if value is None else value)
            axis.bar(x+(index-.5)*.36, values, width=.36, label='Active touch' if index == 0 else 'Navigation skin off', color=('#268c9a', '#c98b52')[index])
        for i, family in enumerate(FAMILIES):
            if not any(groups_by_mode[mode][family]['attempts'] for mode in MODES):
                axis.text(i, .02, 'N/A', ha='center', va='bottom', transform=axis.get_xaxis_transform(), color='#647580', fontsize=9)
        axis.set_xticks(x, FAMILIES); axis.set_title(title); axis.grid(axis='y', alpha=.18)
        if key == 'mean_trial_p95_load_while_touching_n':
            axis.set_yscale('symlog', linthresh=1., linscale=1., base=10)
            axis.set_ylim(bottom=0.)
            upper = axis.get_ylim()[1]
            ticks = [0., 1.]+[10.**power for power in range(1, 12) if 10.**power <= upper]
            axis.set_yticks(ticks, [f'{value:g}' for value in ticks])
            axis.set_title(title+'\nLinear 0-1 N; logarithmic above 1 N')
    axes[0, 0].legend(fontsize=10)
    n = len(paired['pairs'])
    fig.suptitle('Coarse-map navigation: useful touch, task outcome and contact burden', fontsize=18)
    fig.text(.5, .025, f'{n} validated matched pairs; per-family counts and withheld-pair reasons are in the report. Bars show selected cohorts, not only matched subsets.\n'
             'Skin-off retains support sensing and the same low-level controller. Early stops and unequal durations preclude time-matched safety claims.\n'
             'Task contact includes elevated tread/landing support in W03; elsewhere it is non-support touch. Touching samples >60 ms apart start separate episodes.\n'
             'W03 ablation changes geometry/height/pose/reflex together; this is not an isolated map or patch benefit.', ha='center', fontsize=10)
    fig.tight_layout(rect=(.01, .10, .99, .95)); fig.savefig(output, dpi=140); plt.close(fig)


def select_example(rows):
    if not rows: return None, 'No execution'
    successes = [r for r in rows if r['metrics']['success']]
    candidates = successes or rows
    touching = [r for r in candidates if r['extra']['environment_contact_observed']]
    if touching: candidates = touching
    responding = [r for r in candidates if r['extra']['explicitly_tactile_triggered_decisions']]
    if responding: candidates = responding
    median = np.median([r['duration_s'] for r in candidates])
    chosen = min(candidates, key=lambda r: abs(r['duration_s']-median))
    return chosen, ('Behavior-selected: prefer a completed task, then observed non-support contact and an explicitly tactile-triggered decision, '
                    'then nearest median duration within those candidates. This demonstrates behavior, not typicality; all trials remain in rates.')


def _page(title, body):
    return '<!doctype html><html lang="en"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style>'+body+'</html>'


def immutable_video_source(video):
    """Report pages always reference their immutable, verified browser delivery."""
    return (Path(video['folder'])/video['browser_delivery']['delivery']).as_posix()


def goal_ratio(group):
    if group.get('status') == 'withheld_qualification': return 'N/A (withheld)'
    if group.get('status') == 'no_successful_trials': return '0 successful trials'
    if not group['attempts']: return 'N/A'
    return f'{group.get("successes",0)}/{group["attempts"]}'


def failure_exposure_note(group):
    if group['attempts'] and group.get('successes') == 0:
        return ('No trial in this current cohort completed the task. The video and heatmaps show failed attempts and contact exposure; '
                'they do not demonstrate successful tactile navigation or an optimal sensor placement.')
    return ''


def enrich_video_pages(root, videos):
    """Keep interpretation visible when a user opens the standalone gallery."""
    import os
    root = Path(root)
    gallery_path = root/'example_videos/index.html'
    gallery = gallery_path.read_text(encoding='utf-8')
    for family, video in videos.items():
        def caption(page):
            target = Path(os.path.relpath(root/video['interpretation_path'], page.parent)).as_posix()
            note = '<p>'+html.escape(' '.join(video['interpretation']['notes']))
            note += f' <a href="{html.escape(target, quote=True)}">Command-versus-motion provenance</a>'
            if video.get('physical_behavior_review'):
                review = Path(os.path.relpath(root/video['physical_behavior_review'], page.parent)).as_posix()
                note += f' | <a href="{html.escape(review, quote=True)}">Independent actual-fold and upright-recovery review</a>'
            return note+'</p>'
        page = root/f'example_videos/{family}/index.html'
        page.write_text(page.read_text(encoding='utf-8').replace('</html>', caption(page)+'</html>'), encoding='utf-8')
        marker = f'src="{family}/latest_trial.mp4"></video>'
        if marker not in gallery: raise ValueError('Published gallery lacks expected family video: '+family)
        gallery = gallery.replace(marker, marker+caption(gallery_path), 1)
    gallery_path.write_text(gallery, encoding='utf-8')


def publish_qualification_pages(root, groups, withheld):
    """Make withholding reasons visible at standalone video/body entry points."""
    root = Path(root)
    reasons = {family: ' '.join(sorted({row['qualification']['reason'] for row in withheld if row['family_id'] == family}))
               for family in FAMILIES}
    for family, group in groups.items():
        reason = reasons[family]
        notice = ('<div style="padding:18px;background:#fff0cd;border:2px solid #9a5b00"><strong>'+family+
                  ' current evidence is withheld.</strong><p>'+html.escape(reason)+
                  '</p><p>N/A is excluded evidence, not a measured zero. Original trials remain archived.</p></div>') if reason else ''
        if not notice and failure_exposure_note(group):
            notice = '<p class="warning"><strong>'+html.escape(failure_exposure_note(group))+'</strong></p>'
        if family == 'W03':
            old_title = html.escape(next(row['name'] for row in shared.FAMILIES if row['id'] == family))
            for page in (root/f'example_videos/{family}/index.html', root/'example_videos/index.html'):
                if page.is_file():
                    page.write_text(page.read_text(encoding='utf-8').replace(old_title, html.escape(NAMES[family])), encoding='utf-8')
        body = f'<h1>{family}: current body-surface results</h1>'+notice
        body += f'<p>{group["attempts"]} qualified current attempts. <a href="../../campaign_status.json">Scientific qualification registry</a></p>'
        body += '<img src="latest_body_surface_heatmap.png"><p><a href="latest_specific_body_parts.png">Body-part close-ups</a> | <a href="candidate_surface_cells.csv">Observed cells</a></p>'
        (root/f'body_surface_heatmaps/{family}/index.html').write_text(_page(family+' body-surface results', body), encoding='utf-8')
        if not notice: continue
        page = root/f'example_videos/{family}/index.html'
        content = page.read_text(encoding='utf-8')
        content = content.replace('0 executed-scope goals / 0 attempts.', 'N/A: current evidence withheld.')
        page.write_text(content.replace('</style>', '</style>'+notice, 1), encoding='utf-8')
        for relative, marker in [('example_videos/index.html', f'<section><h2><a href="{family}/index.html">'),
                                 ('scene_overviews/index.html', f'<section><h2>{family}</h2>')]:
            page = root/relative; content = page.read_text(encoding='utf-8')
            content = content.replace(marker, '<section>'+notice+marker[len('<section>'):], 1)
            content = content.replace('0 executed-scope goals / 0 attempts.', 'N/A: no eligible current evidence.')
            page.write_text(content, encoding='utf-8')


def refresh(root=DEFAULT_ROOT, *, videos=True, fps=20, scene_images=True):
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    revision = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    folder = root/'reports'/revision; folder.mkdir(parents=True)
    shutil.copy2(__file__, folder/'reporting_source.py')
    cohorts, rejected, incomplete = collect(root)
    selections = {mode: select_current(cohorts, mode) for mode in MODES}
    withheld_current = withhold_invalid_current(cohorts, selections, rejected)
    selected = {mode: {family: selected_rows(cohorts, selections[mode], family) for family in FAMILIES} for mode in MODES}
    qualification = load_status(root)
    withheld_campaigns = withhold_unqualified(selected, selections, qualification)
    prior_proof, prior_rejections, prior_withheld = enforce_shared_priors(selected, selections)
    rejected.extend(prior_rejections); withheld_current.extend(prior_withheld)
    groups = {mode: {} for mode in MODES}
    for mode in MODES:
        for family in FAMILIES:
            rows = selected[mode][family]
            group = shared.aggregate(rows, family)
            qualification_rows = [row for row in withheld_campaigns if row['family_id'] == family and row['strategy'] == mode]
            if qualification_rows:
                group['status'] = 'withheld_qualification'
                group['scientific_qualification'] = qualification_rows
            group['source_cohort'] = selections[mode][family]
            group['useful_touch'] = aggregate_extra(rows)
            group['outcome_strata'] = {}
            total_duration = sum(r['duration_s'] for r in rows)
            for successful in (False, True):
                subset = [r for r in rows if bool(r['metrics']['success']) == successful]
                duration = sum(r['duration_s'] for r in subset)
                group['outcome_strata']['success' if successful else 'failure'] = {
                    **aggregate_extra(subset), 'total_duration_s': duration,
                    'mean_observed_duration_s': duration/len(subset) if subset else None,
                    'share_of_recorded_exposure_percent': 100*duration/total_duration if total_duration else None}
            groups[mode][family] = group
    active_rows = [r for family in FAMILIES for r in selected['active_touch'][family]]
    control_rows = [r for family in FAMILIES for r in selected['navigation_skin_off'][family]]
    paired = paired_results(active_rows, control_rows)
    figures = root/'contact_rate_images'; figures.mkdir(parents=True, exist_ok=True)
    active_figure = figures/(revision+'__active.png'); control_figure = figures/(revision+'__control.png')
    success_figure = figures/(revision+'__success_only.png'); comparison = figures/(revision+'__comparison.png')
    rate_figure(groups['active_touch'], active_figure, 'Shared coarse map | active environmental touch | all attempts')
    rate_figure(groups['navigation_skin_off'], control_figure, 'Shared coarse map | navigation skin disabled; support retained | all attempts')
    success_groups = {}
    for family in FAMILIES:
        successful = [r for r in selected['active_touch'][family] if r['metrics']['success']]
        success_groups[family] = shared.aggregate(successful, family)
        if groups['active_touch'][family]['status'] == 'withheld_qualification':
            success_groups[family]['status'] = 'withheld_qualification'
        elif groups['active_touch'][family]['attempts'] and not successful:
            success_groups[family]['status'] = 'no_successful_trials'
        success_groups[family]['useful_touch'] = aggregate_extra(successful)
    rate_figure(success_groups, success_figure, 'SUCCESS-ONLY SENSITIVITY | selected active trials; not overall task success', all_attempts=False)
    comparison_figure(groups, paired, comparison)
    matrix = figures/(revision+'__attempt_matrix.png'); shared.attempt_matrix(groups['active_touch'], matrix)
    control_matrix = figures/(revision+'__control_attempt_matrix.png'); shared.attempt_matrix(groups['navigation_skin_off'], control_matrix)
    trial_rows = []
    for row in active_rows+control_rows:
        m, e = row['metrics'], row['extra']
        trial_rows.append({'family_id': m['family_id'], 'variant': m['variant'], 'seed': m['seed'], 'strategy': m['strategy'],
                          'source_run': row['run'], 'success': m['success'], 'termination_reason': m['termination_reason'],
                          'duration_s': row['duration_s'], 'path_length_m': m.get('path_length_m'),
                          'xy_pose_rmse_m': m.get('xy_pose_rmse_m'),
                          **{key: value for key, value in e.items() if isinstance(value, (float, int, str, bool)) or value is None}})
    csv_rows(folder/'current_trial_metrics.csv', trial_rows)
    csv_rows(folder/'paired_trials.csv', paired['pairs'])
    for mode in MODES:
        csv_rows(folder/(mode+'_part_contact_rates.csv'), [{'family_id': family, **row} for family in FAMILIES for row in groups[mode][family]['rates']])
    csv_rows(folder/'robot_step_contact_rates.csv', [{'family_id': family, 'strategy': mode,
        'body_part': part, 'role': role, 'either_side_robot_step_percent': value}
        for mode in MODES for family in FAMILIES
        for role, parts in groups[mode][family]['useful_touch'].get('body_contact_robot_step_percent', {}).items()
        for part, value in parts.items()])
    csv_rows(folder/'success_failure_burden.csv', [{'family_id': family, 'strategy': mode, 'outcome': outcome,
        **{key: value for key, value in stratum.items() if not isinstance(value, (dict, list))}}
        for mode in MODES for family in FAMILIES for outcome, stratum in groups[mode][family]['outcome_strata'].items()])
    csv_rows(folder/'success_failure_contact_rates.csv', [{'family_id': family, 'successful': success, **row}
        for family in FAMILIES for success in (False, True)
        for row in shared.aggregate([r for r in selected['active_touch'][family] if bool(r['metrics']['success']) == success], family)['rates']])
    report = {'schema': 'shared_coarse_map_tactile_report_v1', 'revision': revision,
              'generated_utc': datetime.now(timezone.utc).isoformat(),
              'selected_cohorts': selections, 'groups_by_mode': groups, 'paired_comparison': paired,
              'campaign_qualification': qualification, 'withheld_campaigns': withheld_campaigns,
              'shared_prior_audit': prior_proof, 'current': {
                  'selected_cohort_by_family': selections['active_touch'], 'groups': groups['active_touch'],
                  'figure': active_figure.relative_to(root).as_posix(), 'attempt_matrix': matrix.relative_to(root).as_posix(),
                  'success_only_figure': success_figure.relative_to(root).as_posix(),
                  'trial_matrix_complete': all(g['status'] == 'complete_matrix' for g in groups['active_touch'].values()),
                  'requested_motion_scope_complete': all(g.get('requested_motion_scope_complete') is True for g in groups['active_touch'].values())},
              'control_matrix_complete': all(g['status'] == 'complete_matrix' for g in groups['navigation_skin_off'].values()),
              'videos': {}, 'cohorts': {}, 'rejected_runs': rejected, 'incomplete_runs': incomplete,
              'learned_information_examples': {},
              'withheld_current_groups': withheld_current,
              'comparison_figure': comparison.relative_to(root).as_posix(),
              'control_figure': control_figure.relative_to(root).as_posix(),
              'contact_definitions': {'threshold_n': 1., 'sample_hz': 50, 'episode_max_touching_sample_gap_s': .060001,
                  'episodes': 'Temporal grouping of positive samples, not statistically independent events or exact physical release timing',
                  'decisions': 'Explicit tactile_triggered=true events, not action-frame repetitions',
                  'loads': 'Sum simultaneous non-support normal-force magnitudes; 50Hz sampled force-time integral is not continuous impact impulse'},
              'detailed_map_baseline': '../tactile_navigation_restart/index.html',
              'baseline_comparison_limit': 'Historical detailed-map trials differ in geometry/information/controller; not a causal map-only comparison.'}
    report['input_audits'] = [{'run': row['run'], **row['information_audit']} for row in active_rows+control_rows]
    report['stair_geometry_evaluation'] = {mode: stair_geometry_summary(selected[mode]['W03']) for mode in MODES}
    for key, rows in cohorts.items():
        family_qualification = {family: qualification_record(qualification, key.split('__', 1)[0], family) or {'status': 'no_external_restriction'}
                                for family in sorted({row['metrics']['family_id'] for row in rows})}
        unique_qualification = {json.dumps(record, sort_keys=True) for record in family_qualification.values()}
        cohort_qualification = (next(iter(family_qualification.values())) if len(unique_qualification) == 1 else {'status': 'family_specific'})
        report['cohorts'][key] = {'attempts': len(rows), 'mode': rows[0]['metrics']['strategy'],
            'qualification': cohort_qualification, 'qualification_by_family': family_qualification,
            'cohort': rows[0]['metrics']['cohort'], 'source_runs': [r['run'] for r in rows],
            'families': {family: {'attempts': len([r for r in rows if r['metrics']['family_id'] == family]),
                                'successes': sum(bool(r['metrics']['success']) for r in rows if r['metrics']['family_id'] == family)} for family in FAMILIES}}
    for family in FAMILIES:
        group = groups['active_touch'][family]
        maps = root/'body_surface_heatmaps'/family/(revision+'__CURRENT')
        label = ('WITHHELD: scientific qualification pending' if group['status'] == 'withheld_qualification' else
                 'Observed exposure: all attempts | coarse map | active touch')
        if failure_exposure_note(group): label = 'FAILED ATTEMPTS ONLY | 0 completed tasks'
        shared.surface_figures(group, maps, label)
        shared.variant_figure(group, maps/'variant_contact_rates.png', label)
        write(maps/'task_contact_roles.json', group.get('counterpart_rates', []))
        group['surface_images'] = maps.relative_to(root).as_posix()
        chosen, selection = select_example(selected['active_touch'][family])
        if chosen:
            from .learning_visuals import render_learning
            source_run = Path(chosen['run'])
            learning_folder = root/'learned_information'/family/(source_run.name+'__'+chosen['metrics']['protocol_sha256'][:8]+'__learning_v2__'+sha(Path(render_learning.__code__.co_filename))[:8])
            record = render_learning(source_run, learning_folder)
            report['learned_information_examples'][family] = {'folder': learning_folder.relative_to(root).as_posix(),
                'source_run': str(source_run), 'selection': selection, 'audit': record}
        if chosen and videos:
            target = root/'example_videos'/family/(Path(chosen['run']).parent.name+'_'+chosen['metrics']['protocol_sha256'][:8])/(Path(chosen['run']).name+'__media_'+sha(Path(media.__file__))[:8])
            try:
                media.render(chosen['run'], target, fps=fps)
                from ..restart.browser_video import ensure_browser_video
                delivery = ensure_browser_video(target)
                from .example_interpretation import interpret_example
                interpretation = interpret_example(chosen['run'], family)
                interpretation_path = target/('example_interpretation__'+interpretation['analysis_source_sha256'][:12]+'.json')
                write(interpretation_path, interpretation)
                report['videos'][family] = {'source': chosen['run'], 'folder': target.relative_to(root).as_posix(),
                    'source_cohort': group['source_cohort'], 'selection': selection,
                    'outcome': chosen['metrics']['termination_reason'], 'browser_delivery': delivery,
                    'interpretation': interpretation,
                    'interpretation_path': interpretation_path.relative_to(root).as_posix()}
                physical_review = root/'research/C02_example_behavior_review_v02.json'
                if family == 'C02' and physical_review.is_file():
                    review = read(physical_review)
                    if (review['run_id'] == Path(chosen['run']).name and
                        review['sources']['trajectory.npz']['sha256'] == sha(Path(chosen['run'])/'trajectory.npz')):
                        report['videos'][family]['physical_behavior_review'] = physical_review.relative_to(root).as_posix()
            except Exception as error: report.setdefault('media_errors', []).append({'family': family, 'error': str(error)})
    from .scene_overviews import render_catalog
    report['scene_catalog'] = render_catalog(root, selected['active_touch'], revision, render_images=scene_images)
    if not rejected and not report.get('media_errors'):
        report['latest_aliases'] = shared.publish_latest(root, report)
        enrich_video_pages(root, report['videos'])
        publish_qualification_pages(root, groups['active_touch'], withheld_campaigns)
        _copy_alias(comparison, figures/'latest_tactile_comparison.png')
        _copy_alias(control_figure, figures/'latest_control_contact_rates.png')
        _copy_alias(control_matrix, figures/'latest_control_attempt_matrix.png')
    write(folder/'report.json', report)
    rows = []
    for family in FAMILIES:
        a, b = groups['active_touch'][family], groups['navigation_skin_off'][family]
        contact = a['useful_touch'].get('task_contact_trial_percent')
        contact_text = 'N/A' if contact is None else f'{contact:.1f}%'
        p = paired['families'][family]
        rows.append(f'<tr><td>{family}</td><td>{goal_ratio(a)}</td><td>{goal_ratio(b)}</td><td>{p["paired_attempts"]}</td><td>{contact_text}</td></tr>')
    cards = []
    scene_sheets = {entry['family_id']: entry.get('archived_variant_sheet')
                    for entry in report['scene_catalog']['families']}
    for family in FAMILIES:
        group = groups['active_touch'][family]; maps = group['surface_images']; burden = group['useful_touch']
        motion = '; '.join(group.get('executed_motion_descriptions', [])) or 'No qualified current motion evidence'
        scope = '; '.join(group.get('task_scopes', []))
        scene_link = f' | <a href="{scene_sheets[family]}">Actual scenes versus public prior</a>' if scene_sheets[family] else ''
        card = f'<section><h2>{family}: {html.escape(NAMES[family])}</h2><p><strong>Executed:</strong> {html.escape(motion)}</p><p><strong>Scope:</strong> {html.escape(scope)}</p><p>Current goals: {goal_ratio(group)}; failed and contact-free attempts remain included when qualified.</p><p>Non-support episodes: {burden.get("environment_contact_episodes","N/A")}; explicitly tactile-triggered decisions: {burden.get("tactile_triggered_decisions","N/A")}.</p><img src="{maps}/body_surface_contact_heatmap.png"><p><a href="{maps}/specific_body_parts_heatmap.png">Body-part close-ups</a> | <a href="{maps}/variant_contact_rates.png">Ten variants</a> | <a href="{maps}/candidate_surface_cells.csv">Observed local contact cells</a>{scene_link}</p>'
        if group.get('scientific_qualification'):
            card += '<p class="warning"><strong>Current evidence withheld:</strong> '+html.escape(' '.join(sorted({row['qualification']['reason'] for row in group['scientific_qualification']})))+'</p>'
        if failure_exposure_note(group):
            card += '<p class="warning"><strong>'+html.escape(failure_exposure_note(group))+'</strong></p>'
        if family in ('C01', 'C03'):
            card += '<p>Crawl hand/forearm/foot support is ordinary load-bearing evidence, shown separately from environmental navigation touch. Warm support regions do not establish obstacle-sensing benefit. Successful zero-environment-touch trials remain valid outcomes.</p>'
        if family == 'C02':
            card += '<p>The initial conservative crouch is scheduled in both conditions; touch can alter fold, direction, recovery commands or stopping. A requested withdrawal is not necessarily an observed retreat. Contact-triggered clearance stops remain failures and shorten exposure, so lower loads or episode totals are not time-matched safety evidence.</p>'
        card += '<p>These surface maps show observed contact exposure and candidate body areas. Long failed or stuck trials can dominate exposure; the map alone does not measure navigation value.</p><table><tr><th>Outcome</th><th>Trials</th><th>Total recorded seconds</th><th>Share of recorded time</th><th>Non-support episodes</th><th>Contact-driven decisions</th></tr>'
        for outcome, stratum in group['outcome_strata'].items():
            share = stratum['share_of_recorded_exposure_percent']
            share_text = 'N/A' if share is None else f'{share:.1f}%'
            card += f'<tr><td>{outcome}</td><td>{stratum["attempts"]}</td><td>{stratum["total_duration_s"]:.1f}</td><td>{share_text}</td><td>{stratum.get("environment_contact_episodes","N/A")}</td><td>{stratum.get("tactile_triggered_decisions","N/A")}</td></tr>'
        card += '</table>'
        if family in report['videos']:
            video = report['videos'][family]
            card += f'<p>{html.escape(video["selection"])} Outcome: {html.escape(video["outcome"])}.</p><video controls preload="metadata" src="{html.escape(immutable_video_source(video), quote=True)}"></video>'
            card += '<p>'+html.escape(' '.join(video['interpretation']['notes']))+f' <a href="{video["interpretation_path"]}">Command-versus-motion provenance</a></p>'
            if video.get('physical_behavior_review'):
                card += f'<p>Recorded joint-angle windows also show increased actual flexion, followed by upright recovery. <a href="{video["physical_behavior_review"]}">Independent physical-behavior review</a>. Its phase-sample endpoint is 9.34 s; the command-interval analysis above includes the final commanded step to 9.36 s.</p>'
        if family in report['learned_information_examples']:
            learning = report['learned_information_examples'][family]
            card += f'<details><summary>What touch actually taught the robot in this example</summary><p>Controller-side estimate only: no true scene or true trajectory is drawn. Unobserved space remains unknown.</p><img src="{learning["folder"]}/learned_information.png"><a href="{learning["folder"]}/learned_information.json">Inputs and interpretation</a></details>'
        if family == 'W03':
            geometry = report['stair_geometry_evaluation']['active_touch']
            error = geometry.get('mean_abs_final_relative_first_riser_error_m')
            if error is not None:
                card += f'<p>Mean absolute final first-stair-front distance error: {error:.3f} m. This remains an approximate geometry belief, not precise reconstruction. Task contact includes elevated support; accepted support-geometry observations: {burden.get("accepted_stair_support_geometry_observations",0)}, front-face geometry observations: {burden.get("accepted_riser_geometry_observations",0)}. These measurement updates are separate from discrete velocity/reflex decisions. Internal riser_* field names are retained in the raw logs.</p>'
            load = burden.get('mean_trial_p95_load_while_touching_n')
            if load is not None:
                load_strata = []
                for outcome, stratum in group['outcome_strata'].items():
                    value = stratum.get('mean_trial_p95_load_while_touching_n')
                    load_strata.append(outcome+': '+(f'{value:.0f} N' if value is not None else 'N/A'))
                card += f'<p>Simulated contact load: mean trial 95th-percentile summed non-support normal load is {load:.0f} N in the active condition ({"; ".join(load_strata)}). This is a sum of simultaneous native contact-force magnitudes, not one sensor reading. Failed/stuck exposure remains included. Geometry qualification and force interpretation are recorded in <a href="campaign_status.json">the campaign registry</a>; completion gains alone do not establish gentle contact or hardware readiness.</p>'
        cards.append(card+'</section>')
    n = len(active_rows); nc = len(control_rows)
    body = '<h1>Tactile navigation with a shared coarse map</h1><p>The robot knows general structure, not the realized obstacle layout. Runtime pose is estimated from permitted measurements. Touch updates local geometry and guides navigation; it is not a required score quota.</p>'
    body += '<p><a href="scene_overviews/index.html">Actual scenes and public prior</a> | <a href="example_videos/index.html">Actual video gallery</a> | <a href="research/index.html">Research and experiment design</a> | <a href="README.txt">Files and commands</a> | <a href="refresh_state.json">Refresh state</a></p>'
    body += f'<p><strong>{n} current active trials; {nc} current control trials.</strong> Target: 10 variants × 10 trials per family per arm. Shared support/stance sensing is retained; the exact masking contract is saved in every run.</p>'
    if rejected: body += '<p class="warning">Some runs failed validation and are withheld. Inspect refresh_state.json.</p>'
    if withheld_campaigns:
        reasons = sorted({row['qualification']['reason'] for row in withheld_campaigns})
        body += '<section class="warning"><h2>Scientific qualification pending: current evidence withheld</h2><p>'+html.escape(' '.join(reasons))+'</p><p>These experiments remain preserved as diagnostic cohorts and archived reports. They are excluded from current performance, contact and placement conclusions; N/A means withheld evidence, not measured zero. A newer unqualified campaign never triggers fallback to the older invalid one. <a href="campaign_status.json">Qualification and successor registry</a></p></section>'
    body += '<table><tr><th>Family</th><th>Active goals</th><th>Skin-off goals</th><th>Validated pairs</th><th>Active trials with task contact</th></tr>'+''.join(rows)+'</table>'
    body += '<p>W03 task contact means all non-flat-ground contact in the stair scene: elevated tread/landing support, front faces, rails and walls. It does not by itself establish that the robot reached a tread. Other task-contact rows use non-support touch. Generic support and non-support rates remain separate below. The W03 ablation bundles geometry learning, height/pose correction and velocity response; it does not isolate one map update or patch.</p>'
    body += f'<img src="{comparison.relative_to(root).as_posix()}"><p><a href="{(folder/"current_trial_metrics.csv").relative_to(root).as_posix()}">All current trial metrics</a> | <a href="{(folder/"paired_trials.csv").relative_to(root).as_posix()}">Validated paired trials</a> | <a href="{(folder/"report.json").relative_to(root).as_posix()}">Full audit and comparison data</a></p>'
    body += '<p>Low occupancy can reflect efficient brief probes. More contact is not automatically more information; maps and loads include failures. The matched ablation evaluates the whole controller, not an isolated sensor patch.</p>'
    body += '<p>Successful trials stop at externally evaluated physical completion. This demonstrates task motion, not that the controller independently recognized completion. Low-task normals suggest candidate directions; unknown space is never declared a proven free route.</p>'
    body += f'<img src="{active_figure.relative_to(root).as_posix()}"><details><summary>Control contact rates and success-only sensitivity</summary><img src="{control_figure.relative_to(root).as_posix()}"><img src="{success_figure.relative_to(root).as_posix()}"></details>'+''.join(cards)
    body += '<p><a href="../tactile_navigation_restart/index.html">Preserved detailed-map study</a>. It is a historical baseline with different protocols, not a randomized map-only comparison.</p>'
    page = _page('Coarse-map tactile navigation', body)
    (root/'index.html').write_text(page, encoding='utf-8')
    (folder/'index.html').write_text(page.replace('<meta charset="utf-8">', '<meta charset="utf-8"><base href="../../">', 1), encoding='utf-8')
    publication_status = ('completed_with_withheld_errors' if rejected or report.get('media_errors') else
                          'complete_with_withheld_campaigns' if withheld_campaigns else 'complete')
    state = {'revision': revision, 'status': publication_status,
             'report': (folder/'report.json').relative_to(root).as_posix(), 'report_sha256': sha(folder/'report.json'),
             'active_attempts': n, 'control_attempts': nc,
             'trial_matrix_complete': report['current']['trial_matrix_complete'], 'control_matrix_complete': report['control_matrix_complete'],
             'rejected_runs': rejected, 'in_progress_runs': incomplete, 'media_errors': report.get('media_errors', []),
             'withheld_campaigns': withheld_campaigns,
             'paired_attempts': len(paired['pairs']), 'withheld_pairs': paired['withheld_pairs'],
             'completed_refresh_does_not_imply_all_tasks_succeeded': True}
    write(root/'refresh_state.json', state)
    print(json.dumps({key: state[key] for key in ('revision', 'status', 'active_attempts', 'control_attempts', 'paired_attempts')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--videos', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fps', type=float, default=20)
    parser.add_argument('--scene-images', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--benchmark-runs', nargs='+')
    args = parser.parse_args()
    if args.benchmark_runs: benchmark_audits(args.root, args.benchmark_runs)
    elif args.audit_only: warm_caches(args.root, workers=args.workers)
    else: refresh(args.root, videos=args.videos, fps=args.fps, scene_images=args.scene_images)
