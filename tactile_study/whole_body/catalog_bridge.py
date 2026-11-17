"""Link the qualified specialized study without mixing legacy room statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2] / 'study'
START = '<!-- specialized-whole-body-study:start -->'
END = '<!-- specialized-whole-body-study:end -->'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def attach(study_root=ROOT):
    study_root = Path(study_root).resolve()
    root = study_root / 'tactile_navigation_whole_body'
    if not (root / 'refresh_state.json').exists():
        return None
    state = read(root / 'refresh_state.json')
    if state.get('status') != 'complete':
        return None
    report_path = root / state['report']
    if hashlib.sha256(report_path.read_bytes()).hexdigest() != state['report_sha256']:
        raise ValueError('Whole-body report changed after qualification')
    release = read(root / 'independent_release_check.json')
    if not release.get('passed') or release['revision'] != state['revision']:
        raise ValueError('Whole-body release matrix has not passed its independent check')
    delivery = read(root / 'delivery_audit.json')
    if delivery.get('status') != 'passed' or delivery['revision'] != state['revision']:
        raise ValueError('Whole-body media delivery has not passed its independent check')
    report = read(report_path)
    record = dict(study_id='whole_body_navigation', revision=state['revision'],
                  task_adapter='tactile_study.whole_body.reporting',
                  dashboard='tactile_navigation_whole_body/index.html',
                  scene_registry='tactile_navigation_whole_body/current_scene_registry.json',
                  report='tactile_navigation_whole_body/' + state['report'],
                  report_sha256=state['report_sha256'],
                  nominal_attempts=state['nominal_attempts'], nominal_pairs=state['nominal_pairs'],
                  separate_drift_attempts=state['drift_attempts'],
                  current_families=state['current_families'], historical_only_families=['W03'],
                  motion_groups={
                      'walking': ['W01', 'W02', 'W04'],
                      'supported_crawling': ['C01', 'C03'],
                      'crouched_walking_and_upright_recovery': ['C02'],
                  },
                  executed_motion_by_family={f: report['groups_by_mode']['whole_body'][f].get('executed_motion_descriptions', []) for f in state['current_families']},
                  scope='Specialized native task adapter. Not pooled with legacy F-family room results or previous uncertain-map revision.')
    write(study_root / 'current_study.json', record)
    legacy = study_root / 'motion_catalog'
    for name in ('registry.json', 'refresh_state.json', 'motions.json'):
        path = legacy / name
        if path.exists():
            value = read(path)
            value['specialized_current_study'] = record
            write(path, value)
    path = legacy / 'index.html'
    if path.exists():
        text = path.read_text(encoding='utf-8')
        text = re.sub(re.escape(START) + '.*?' + re.escape(END), '', text, flags=re.S)
        banner = START + '<aside style="padding:22px;margin:20px;background:#dcebf0;border:2px solid #258d9b"><strong>Latest whole-body tactile experiment</strong><p><a href="../tactile_navigation_whole_body/index.html">Open the walking, crawling and crouching results, body-part heatmaps and recorded videos</a>. Six current task families, 1,200 paired nominal attempts and 200 separate navigation-drift attempts. W03 stairs remains historical failed evidence. The older F-family catalog below is retained separately.</p></aside>' + END
        text = text.replace('<main>', '<main>' + banner, 1)
        path.write_text(text, encoding='utf-8')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=ROOT)
    print(json.dumps(attach(parser.parse_args().study_root), indent=2))
