"""Observed whole-body contact exposure, separate from causal placement benefit.

The raw logger keeps its original support flag for the native audit. This
analysis explicitly projects it into common stance versus task/body contact.
World-coordinate coverage is evaluator-only and is never a navigation input.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..restart import reporting as native
from ..uncertain_map.reporting import contact_intervals, write, sha

FAMILIES = ('W01', 'W02', 'W04', 'C01', 'C02', 'C03')
ALL_FAMILIES = ('W01', 'W02', 'W03', 'W04', 'C01', 'C02', 'C03')
MODES = ('whole_body', 'distal_only')
DISTAL_PARTS = frozenset(('hand', 'wrist', 'ankle', 'foot'))
STANCE_PARTS = frozenset(('hand', 'wrist', 'forearm', 'ankle', 'foot'))
CELL_M = .01
WORLD_COVERAGE_CELL_M = .05
# Capture at module load so a background worker cannot tag old loaded code
# with the digest of a file edited while that worker was executing.
_ANALYSIS_SOURCE_SHA256 = sha(__file__)
PROJECTION_SCHEMA = 'whole_body_projection_v4_cell_union_and_peak'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def region(row):
    from .common import anatomical_region
    return anatomical_region(row['body_part'], row['side'],
                             row['point_body_local_m'], row.get('normal_body_local'))


def role(row):
    # Raised supports, rails and obstacle braces remain task information even
    # when their reaction happens to point upward. Only ordinary flat-floor
    # stance is removed from the task panel; the original support union is
    # reported separately as well.
    floor_stance = (row.get('counterpart_role') == 'flat_ground' and
                    float(row['reaction_normal_world'][2]) >= .7 and row['body_part'] in STANCE_PARTS)
    return 'support' if floor_stance else 'environment'


def profile(metrics):
    values = {}
    for key in ('uncertainty_profile', 'navigation_uncertainty_profile', 'navigation_uncertainty'):
        if key in metrics:
            value = metrics[key]
            if isinstance(value, dict): value = value.get('profile', value.get('name'))
            values[key] = value
    if 'uncertainty_profile' not in values:
        raise ValueError('Missing canonical uncertainty_profile; older development runs need an explicit excluded adapter')
    if values['uncertainty_profile'] not in ('nominal', 'drift') or len(set(values.values())) != 1:
        raise ValueError('Unknown or conflicting navigation uncertainty profiles')
    return values['uncertainty_profile']


def _event_sources(event):
    parts = event.get('source_parts', event.get('parts', []))
    if isinstance(parts, str): parts = [parts]
    parts = list(parts)
    for key in ('body_part', 'source_body_part'):
        if event.get(key): parts.append(event[key])
    regions = event.get('source_regions', [])
    if isinstance(regions, str): regions = [regions]
    regions = list(regions)
    for key in ('source_region', 'anatomical_region'):
        if event.get(key): regions.append(event[key])
    # A mixed-source event uses the label "multiple" in addition to the
    # explicit list. It is not a body part and must not turn distal-only
    # hand/foot events into apparent broad-body decisions.
    parts=[p for p in parts if p in native.PARTS]
    if any(r in ('chest','back') or r.startswith('torso_') for r in regions):parts.append('torso')
    parts.extend(r for r in regions if r in native.PARTS)
    return sorted(set(parts)), sorted(set(regions))


def project_run(root, run, base):
    """Recompute unions from samples; never add overlapping role occupancies."""
    root, run = Path(root), Path(run)
    filenames = ['metrics.json', 'trajectory.npz', 'sensor_surface_contacts.jsonl.gz',
                 'controller.json', 'prior_map.json']
    filenames += [p for p in ('navigation_events.json',) if (run/p).exists()]
    from . import common
    sources = {name: sha(run/name) for name in filenames}
    sources['analysis_source'] = _ANALYSIS_SOURCE_SHA256
    sources['projection_schema'] = PROJECTION_SCHEMA
    sources['common_source'] = sha(common.__file__)
    cache = root/'analysis_cache'; cache.mkdir(parents=True, exist_ok=True)
    cached = cache/(hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:24]+'.whole.json')
    if cached.exists():
        saved = read(cached)
        if saved.get('source_sha256') == sources:
            result = saved['projection']
            for key in ('occupancy', 'events', 'counterpart_occupancy'):
                result[key] = {tuple(k): v for k, v in result[key]}
            return dict(base, **result)
    with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
        times, steps = trace['time_s'].copy(), trace['physics_step'].copy()
        initial_qpos, initial_qvel = trace['qpos'][0].tolist(), trace['qvel'][0].tolist()
    weights = np.diff(times); index = {int(s): i for i, s in enumerate(steps[:-1])}
    by_step = defaultdict(list)
    with gzip.open(run/'sensor_surface_contacts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['normal_force_n'] >= native.FORCE_THRESHOLD:
                by_step[index[int(row['step'])]].append(row)
    occupancy, counterpart, events = defaultdict(float), defaultdict(float), defaultdict(int)
    last_touch, cells, region_cells = {}, {}, {}
    part_steps, region_steps, raw_support_steps = defaultdict(set), defaultdict(set), defaultdict(set)
    total = np.zeros(len(weights)); broad_total = total.copy(); distal_total = total.copy()
    surface_first, object_first = {}, {}
    for i, (t, dt) in enumerate(zip(times[:-1], weights)):
        present, objects, touched, touched_regions = set(), set(), {}, {}
        for row in by_step[i]:
            contact_role = role(row); anatomical = region(row)
            part, side = row['body_part'], row['side']
            if row['is_support']: raw_support_steps[part].add(i)
            counterpart_role = row.get('counterpart_role', 'unknown')
            part_steps[(part, contact_role)].add(i); region_steps[(anatomical, contact_role)].add(i)
            if anatomical.startswith('torso_'):
                region_steps[('torso_sides', contact_role)].add(i)
            for category in (contact_role, 'all'):
                for which_side in (side, 'either'):
                    present.add((part, which_side, category))
                    objects.add((part, which_side, category, counterpart_role))
            cell = tuple(math.floor(float(x)/CELL_M) for x in row['point_body_local_m'])
            # A skin location is occupied once even if it touches two objects
            # or changes counterpart class. Object-stratified rates live in
            # counterpart_occupancy; they must not split the primary heatmap.
            key = (row['body_name'], part, side, contact_role, 'all_counterparts_union', *cell)
            if key not in touched or row['normal_force_n']>touched[key]['normal_force_n']:touched[key] = row
            region_key=(anatomical,*key)
            if region_key not in touched_regions or row['normal_force_n']>touched_regions[region_key]['normal_force_n']:touched_regions[region_key] = row
            if contact_role == 'environment':
                total[i] += row['normal_force_n']
                broad = part not in DISTAL_PARTS
                (broad_total if broad else distal_total)[i] += row['normal_force_n']
                # Known flat-floor body loading is excluded from the local
                # obstacle observation proxy, but retained in body exposure.
                if counterpart_role != 'flat_ground':
                    world_cell = tuple(math.floor(float(x)/WORLD_COVERAGE_CELL_M) for x in row['point_world_m'])
                    source = 'broad_body' if broad else 'distal'
                    object_key = row.get('counterpart_geom_name', str(row.get('counterpart_geom_id', 'unknown')))
                    for key_, table in (((object_key, *world_cell), surface_first), (object_key, object_first)):
                        if key_ not in table: table[key_] = {'time_s': float(t), 'sources': set(), 'regions': set()}
                        first = table[key_]
                        if abs(first['time_s']-t) <= 1e-8:
                            first['sources'].add(source); first['regions'].add(anatomical)
        for key in present:
            occupancy[key] += float(dt)
            if key not in last_touch or t-last_touch[key] > .060001: events[key] += 1
            last_touch[key] = float(t)
        for key in objects: counterpart[key] += float(dt)
        for store, touched_map, is_region in ((cells, touched, False), (region_cells, touched_regions, True)):
            for key, row in touched_map.items():
                base_key = key[1:] if is_region else key
                if key not in store:
                    store[key] = {'body_name': row['body_name'], 'geom_name': row['geom_name'],
                        'body_part': row['body_part'], 'side': row['side'], 'role': base_key[3],
                        'counterpart_role': base_key[4], 'cell_index': list(base_key[5:]),
                        'point_body_local_m': row['point_body_local_m'], 'occupied_s': 0.,
                        'sampled_touch_events': 0, 'last_time': None, 'peak_normal_force_n': 0.}
                    if is_region: store[key]['anatomical_region'] = key[0]
                c = store[key]; c['occupied_s'] += float(dt)
                if c['last_time'] is None or t-c['last_time'] > .060001: c['sampled_touch_events'] += 1
                c['last_time'] = float(t)
                c['peak_normal_force_n'] = max(c['peak_normal_force_n'], row['normal_force_n'])
    for c in list(cells.values())+list(region_cells.values()): c.pop('last_time')
    decision_events = read(run/'navigation_events.json') if (run/'navigation_events.json').exists() else []
    if isinstance(decision_events, dict): decision_events = decision_events.get('events', [])
    decisions = [e for e in decision_events if e.get('tactile_triggered') is True]
    region_decisions, part_decisions = defaultdict(int), defaultdict(int)
    broad_decisions, attributed = 0, 0
    for event in decisions:
        parts, regions = _event_sources(event)
        for p in parts: part_decisions[p] += 1
        for r in regions: region_decisions[r] += 1
        broad_decisions += bool(set(parts)-DISTAL_PARTS)
        attributed += bool(parts or regions)
    extra = contact_intervals(times[:-1], weights, total)
    broad_stats = contact_intervals(times[:-1], weights, broad_total)
    distal_stats = contact_intervals(times[:-1], weights, distal_total)
    metrics = base['metrics']; distance = metrics.get('path_length_m', 0.)
    def first_counts(table):
        return {'total_observed': len(table), 'broad_body_first_only': sum(v['sources'] == {'broad_body'} for v in table.values()),
                'distal_first_only': sum(v['sources'] == {'distal'} for v in table.values()),
                'same_sample_both': sum(len(v['sources']) == 2 for v in table.values())}
    prior = read(run/'prior_map.json')
    prior_hash = hashlib.sha256(json.dumps(prior, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    extra.update(robot_step_count=len(weights), broad_body_contact_observed=broad_stats['environment_contact_observed'],
        broad_body_contact_duration_s=broad_stats['environment_contact_duration_s'],
        broad_body_contact_episodes=broad_stats['environment_contact_episodes'],
        first_broad_body_contact_time_s=broad_stats['first_environment_contact_time_s'],
        first_distal_contact_time_s=distal_stats['first_environment_contact_time_s'],
        broad_body_precedes_any_distal=bool(broad_stats['first_environment_contact_time_s'] is not None and
            (distal_stats['first_environment_contact_time_s'] is None or broad_stats['first_environment_contact_time_s'] < distal_stats['first_environment_contact_time_s']-.001)),
        body_contact_step_counts={r: {p: len(part_steps[p, r]) for p in native.PARTS} for r in ('environment', 'support')},
        raw_support_step_counts={p: len(raw_support_steps[p]) for p in native.PARTS},
        region_contact_step_counts={r: {p: len(v) for (p, rr), v in region_steps.items() if rr == r} for r in ('environment', 'support')},
        explicitly_tactile_triggered_decisions=len(decisions), explicitly_broad_body_triggered_decisions=int(broad_decisions),
        decisions_with_source_attribution=int(attributed), decisions_by_body_part=dict(part_decisions), decisions_by_region=dict(region_decisions),
        physical_obstacle_surface_coverage=first_counts(surface_first), physical_obstacle_object_coverage=first_counts(object_first),
        coverage_definition='Evaluator-only first recorded >=1N task contact in each named static geom / 50mm world-coordinate bin. Physical exposure, not calibrated information gain; flat ground excluded; no geometry delivered to navigation.',
        environment_contact_episodes_per_m=extra['environment_contact_episodes']/distance if distance > 1e-6 else None,
        prior_sha256=prior_hash, initial_qpos=initial_qpos, initial_qvel=initial_qvel,
        controller_sha256=sources['controller.json'], strategy=metrics['strategy'], navigation_uncertainty_profile=profile(metrics))
    result = {'occupancy': dict(occupancy), 'events': dict(events), 'counterpart_occupancy': dict(counterpart),
              'cells': list(cells.values()), 'region_cells': list(region_cells.values()), 'extra': extra,
              'support_classifier': 'Evaluator-only task includes non-flat-ground contact and broad-body floor loading; ordinary flat-floor stance uses hand/wrist/forearm/ankle/foot with gravity-aligned normal z>=0.7. Runtime uses its measured local frame. Raw support union is separately retained.'}
    serialized = dict(result)
    for key in ('occupancy', 'events', 'counterpart_occupancy'): serialized[key] = [[list(k), v] for k, v in result[key].items()]
    write(cached, {'source_sha256': sources, 'projection': serialized})
    return dict(base, **result)


def aggregate(rows, family):
    group = native.aggregate(rows, family)
    if not rows:
        group.update(region_cells=[], body_contact_robot_step_percent={}, region_contact_robot_step_percent={}, whole_body_information={})
        return group
    nsteps = sum(r['extra']['robot_step_count'] for r in rows)
    group['body_contact_robot_step_percent'] = {role_: {part: 100*sum(r['extra']['body_contact_step_counts'][role_][part] for r in rows)/nsteps for part in native.PARTS} for role_ in ('environment', 'support')}
    group['raw_support_robot_step_percent'] = {part: 100*sum(r['extra']['raw_support_step_counts'][part] for r in rows)/nsteps for part in native.PARTS}
    group['body_contact_trial_incidence'] = {role_: {part: sum(r['extra']['body_contact_step_counts'][role_][part]>0 for r in rows) for part in native.PARTS} for role_ in ('environment','support')}
    regions = sorted({p for r in rows for role_ in ('environment', 'support') for p in r['extra']['region_contact_step_counts'][role_]})
    group['region_contact_robot_step_percent'] = {role_: {part: 100*sum(r['extra']['region_contact_step_counts'][role_].get(part, 0) for r in rows)/nsteps for part in regions} for role_ in ('environment', 'support')}
    merged = {}
    for run in rows:
        for c in run['region_cells']:
            key = (c['anatomical_region'], c['body_name'], c['body_part'], c['side'], c['role'], c['counterpart_role'], *c['cell_index'])
            if key not in merged: merged[key] = dict(c, occupied_s=0., sampled_touch_events=0, touching_attempts=0, peak_normal_force_n=0.)
            row = merged[key]; row['occupied_s'] += c['occupied_s']; row['sampled_touch_events'] += c['sampled_touch_events']; row['touching_attempts'] += 1
            row['peak_normal_force_n'] = max(row['peak_normal_force_n'], c['peak_normal_force_n'])
    for c in merged.values(): c['sampled_time_percent'] = 100*c['occupied_s']/group['duration_s']
    group['region_cells'] = list(merged.values())
    def summed(key): return sum(r['extra'].get(key, 0) for r in rows)
    def mean(key):
        vals = [r['extra'][key] for r in rows if r['extra'].get(key) is not None]
        return float(np.mean(vals)) if vals else None
    group['whole_body_information'] = {
        'contact_trials': summed('environment_contact_observed'), 'broad_body_contact_trials': summed('broad_body_contact_observed'),
        'task_contact_time_percent': 100*summed('environment_contact_duration_s')/group['duration_s'],
        'broad_body_contact_time_percent': 100*summed('broad_body_contact_duration_s')/group['duration_s'],
        'task_contact_episodes': summed('environment_contact_episodes'), 'broad_body_contact_episodes': summed('broad_body_contact_episodes'),
        'tactile_decisions': summed('explicitly_tactile_triggered_decisions'), 'broad_body_attributed_decisions': summed('explicitly_broad_body_triggered_decisions'),
        'decisions_with_source_attribution': summed('decisions_with_source_attribution'),
        'broad_body_precedes_any_distal_trials': summed('broad_body_precedes_any_distal'),
        'physical_broad_first_surface_cells': sum(r['extra']['physical_obstacle_surface_coverage']['broad_body_first_only'] for r in rows),
        'physical_observed_surface_cells': sum(r['extra']['physical_obstacle_surface_coverage']['total_observed'] for r in rows),
        'mean_trial_p95_summed_task_load_n': mean('p95_summed_environment_load_while_touching_n'),
        'maximum_sampled_summed_task_load_n': max(r['extra']['peak_summed_environment_load_n'] for r in rows),
        'successful_zero_task_contact_trials': sum(bool(r['metrics']['success']) and not r['extra']['environment_contact_observed'] for r in rows),
        'coverage_scope': 'Sum of within-attempt coarse surface observations; never pool hidden scene coordinates across variants. Frequency/coverage are descriptive, not causal sensor-placement utility.'}
    # Failed attempts may accumulate much more contact while stuck. Expose
    # outcome strata instead of silently interpreting that load as useful skin.
    group['outcome_strata']={}
    for name,success in (('completed',True),('failed',False)):
        subset=[r for r in rows if bool(r['metrics']['success'])==success]
        seconds=sum(r['duration_s'] for r in subset)
        group['outcome_strata'][name]={'attempts':len(subset),'duration_s':seconds,
            'task_contact_duration_s':sum(r['extra']['environment_contact_duration_s'] for r in subset),
            'broad_body_contact_duration_s':sum(r['extra']['broad_body_contact_duration_s'] for r in subset),
            'broad_body_contact_trials':sum(r['extra']['broad_body_contact_observed'] for r in subset),
            'broad_body_attributed_decisions':sum(r['extra']['explicitly_broad_body_triggered_decisions'] for r in subset),
            'broad_body_contact_time_percent':100*sum(r['extra']['broad_body_contact_duration_s'] for r in subset)/seconds if seconds else None}
    return group
