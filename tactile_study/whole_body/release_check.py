"""Independent release checks for the prespecified whole-body experiment.

Reads published artifacts and raw trial evidence without importing aggregation
or controller implementations. The seed101 raw-contact check is stratified over
all variants, modes and profiles; the full matrix/paired starts are checked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


FAMILIES = ('W01', 'W02', 'W04', 'C01', 'C02', 'C03')
MODES = ('whole_body', 'distal_only')
STANCE = {'hand', 'wrist', 'forearm', 'ankle', 'foot'}
ROOT = Path(__file__).resolve().parents[2] / 'study/tactile_navigation_whole_body'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(root=ROOT):
    root = Path(root).resolve()
    state = read(root / 'refresh_state.json')
    report_path = root / state['report']
    report = read(report_path)
    plan = read(root / 'experimental_plan.json')
    errors = []

    def require(condition, reason):
        if not condition:
            errors.append(reason)

    require(state['status'] == 'complete', 'Publication state is not complete')
    require(sha(report_path) == state['report_sha256'], 'Report changed after publication')
    require(report['revision'] == state['revision'], 'Revision pointers disagree')
    require(plan['nominal_families'] == list(FAMILIES), 'Plan family set changed')
    require(plan['measured_seeds'] == list(range(101, 111)), 'Prespecified seeds changed')
    require(not report['rejected_runs'] and not report['media_errors'], 'Publication has rejected evidence or media')
    require(report['historical_stairs']['current_attempts'] == 0, 'Historical stairs entered new matrix')
    require(not state['in_progress_runs'], 'Measured runs remain incomplete')
    rows = {}
    priors = defaultdict(set)
    controllers = defaultdict(set)
    counts = {}
    source_checks = set()
    model_checks = set()
    input_audits = {str(Path(a['run']).resolve()): a for a in report['input_audits']}
    raw_checked = []
    campaigns = set()

    for profile, families, groups in (
        ('nominal', FAMILIES, report['groups_by_mode']),
        ('drift', ('W01',), report['drift_sensitivity']['groups_by_mode']),
    ):
        for mode in MODES:
            for family in families:
                group = groups[mode][family]
                identity = []
                successes = 0
                step_counts = Counter()
                total_steps = 0
                for location in group['source_runs']:
                    run = Path(location).resolve()
                    campaigns.add(run.parent)
                    m = read(run / 'metrics.json')
                    key = (profile, family, int(m['variant']), int(m['seed']), mode)
                    require(key not in rows, f'Duplicate trial {key}')
                    require(m['family_id'] == family and m['strategy'] == mode and m['uncertainty_profile'] == profile, f'Wrong trial identity {run}')
                    require(m['cohort'] == ('measured' if mode == 'whole_body' else 'control'), f'Development cohort published {run}')
                    require(read(run / 'audit.json').get('status') == 'passed', f'Native audit not passed {run}')
                    require(input_audits.get(str(run), {}).get('passed') is True, f'Input audit missing {run}')
                    require(not m.get('runtime_root_state_assignment', False), f'Runtime root assignment {run}')
                    require(not m.get('external_wrenches_applied', False), f'External force {run}')
                    require(not m.get('runtime_world_pose_to_navigation', False), f'World pose input {run}')
                    prior = read(run / 'prior_map.json')
                    prior_digest = hashlib.sha256(json.dumps(prior, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                    require(prior_digest == m['public_prior_sha256'], f'Prior hash mismatch {run}')
                    priors[family].add(prior_digest)
                    source = m['protocol_source_hashes']
                    require(source['whole_body/common.py'] == plan['source_common_sha256'], f'Common design changed {run}')
                    # Campaigns freeze all execution sources. Every snapshot was
                    # already audited; independently hash each distinct version.
                    for name, expected in source.items():
                        if name == 'policy' or (name, expected) in source_checks:
                            continue
                        require(sha(run / 'source_snapshot' / name) == expected, f'Source snapshot mismatch {run}/{name}')
                        source_checks.add((name, expected))
                    if m['model_sha256'] not in model_checks:
                        require(sha(run / 'model.mjb') == m['model_sha256'], f'Model hash mismatch {run}')
                        model_checks.add(m['model_sha256'])
                    with np.load(run / 'trajectory.npz', allow_pickle=False) as trace:
                        start = (trace['qpos'][0].copy(), trace['qvel'][0].copy())
                        steps = trace['physics_step'][:-1].copy()
                        times = trace['time_s'].copy()
                    require(np.all(np.diff(times) > 0), f'Non-increasing trajectory times {run}')
                    cache = root / 'analysis_cache' / (hashlib.sha256(str(run).encode()).hexdigest()[:24] + '.whole.json')
                    projected = read(cache)['projection']['extra']
                    require(projected['robot_step_count'] == len(steps), f'Wrong denominator {run}')
                    total_steps += len(steps)
                    for role, parts in projected['body_contact_step_counts'].items():
                        for part, n in parts.items():
                            require(0 <= n <= len(steps), f'Invalid contact count {run}/{role}/{part}')
                            step_counts[role, part] += n
                    if int(m['seed']) == 101:
                        seen = defaultdict(set)
                        allowed_steps = set(map(int, steps))
                        with gzip.open(run / 'sensor_surface_contacts.jsonl.gz', 'rt', encoding='utf-8') as stream:
                            for line in stream:
                                contact = json.loads(line)
                                if contact['normal_force_n'] < 1.:
                                    continue
                                require(int(contact['step']) in allowed_steps, f'Contact outside denominator {run}')
                                stance = contact['counterpart_role'] == 'flat_ground' and contact['body_part'] in STANCE and contact['reaction_normal_world'][2] >= .7
                                role = 'support' if stance else 'environment'
                                seen[role, contact['body_part']].add(int(contact['step']))
                        for role, parts in projected['body_contact_step_counts'].items():
                            for part, n in parts.items():
                                require(len(seen[role, part]) == n, f'Raw contact count mismatch {run}/{role}/{part}')
                        replay = read(run / 'permitted_input_replay_audit.json')
                        require(replay.get('status') == 'passed' or replay.get('passed') is True, f'Replay not passed {run}')
                        raw_checked.append(str(run))
                    identity.append((int(m['variant']), int(m['seed'])))
                    successes += bool(m['success'])
                    controller_digest = sha(run / 'controller.json')
                    controllers[family].add(controller_digest)
                    rows[key] = dict(metrics=m, start=start, run=run, controller=controller_digest)
                require(len(identity) == 100 and set(identity) == {(v, s) for v in range(1, 11) for s in range(101, 111)}, f'Incomplete matrix {profile}/{family}/{mode}')
                require(successes == group['successes'], f'Success total mismatch {profile}/{family}/{mode}')
                for role, parts in group['body_contact_robot_step_percent'].items():
                    for part, value in parts.items():
                        expected = 100 * step_counts[role, part] / total_steps
                        require(abs(expected - value) < 1e-10, f'Rate aggregation mismatch {profile}/{family}/{mode}/{role}/{part}')
                counts[f'{profile}/{family}/{mode}'] = dict(attempts=len(identity), successes=successes, robot_steps=total_steps)
    require(len(rows) == 1400, 'Expected 1400 selected new attempts')
    require(len(raw_checked) == 140, 'Expected 140 stratified raw contact and replay checks')
    for family, hashes in priors.items():
        require(len(hashes) == 1, f'Hidden layout enters public prior: {family}')
        require(len(controllers[family]) == 1, f'Controller/checkpoint differs within family: {family}')
    pair_count = 0
    for key, a in rows.items():
        profile, family, variant, seed, mode = key
        if mode != 'whole_body':
            continue
        other = (*key[:-1], 'distal_only')
        require(other in rows, f'Missing control {key}')
        if other not in rows:
            continue
        b = rows[other]
        for field in ('model_sha256', 'public_prior_sha256', 'protocol_sha256', 'pairing_protocol_id', 'duration_budget_s', 'protocol_source_hashes'):
            require(a['metrics'][field] == b['metrics'][field], f'Unmatched {field}: {key}')
        require(a['controller'] == b['controller'], f'Unmatched balance controller: {key}')
        require(all(np.array_equal(x, y) for x, y in zip(a['start'], b['start'])), f'Unmatched physical start: {key}')
        if profile == 'drift':
            nominal = rows.get(('nominal', family, variant, seed, mode))
            require(nominal is not None, f'No nominal stress reference: {key}')
            if nominal:
                for field in ('model_sha256', 'public_prior_sha256', 'duration_budget_s', 'protocol_source_hashes'):
                    require(a['metrics'][field] == nominal['metrics'][field], f'Drift changes more than navigation profile ({field}): {key}')
                require(all(np.array_equal(x, y) for x, y in zip(a['start'], nominal['start'])), f'Drift physical start differs: {key}')
        pair_count += 1
    for campaign in campaigns:
        integrity = read(campaign / 'campaign_integrity.json')
        require(integrity['status'] == 'passed', f'Campaign integrity failed {campaign}')
        require(integrity['source_hashes_before'] == integrity['source_hashes_after'], f'Frozen code changed {campaign}')
    output = dict(schema='whole_body_independent_release_check_v1', passed=not errors,
                  checked_utc=datetime.now(timezone.utc).isoformat(), revision=report['revision'],
                  selected_attempts=len(rows), matched_pairs=pair_count, matrix=counts,
                  independent_raw_seed101_contact_and_replay_checks=len(raw_checked),
                  source_versions_hashed=len(source_checks), compiled_models_hashed=len(model_checks),
                  common_public_prior_hashes={k: sorted(v) for k, v in priors.items()}, errors=errors,
                  controller_record_hashes={k: sorted(v) for k, v in controllers.items()},
                  scope='Independent raw metric/start matrix, rate denominator/aggregation and seed101 native-contact recount. Full native/mask audits and sensor-only replay are separate linked checks. No claim of hardware validity or optimal patches.')
    (root / 'independent_release_check.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    result = check(parser.parse_args().root)
    print(json.dumps(result, indent=2))
    if not result['passed']:
        raise SystemExit(1)
