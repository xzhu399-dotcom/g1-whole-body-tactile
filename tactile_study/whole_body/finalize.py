"""Refresh measured plots/videos, independently check them and update entry points."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path

from .reporting import DEFAULT_ROOT, refresh, write


def finalize(root=DEFAULT_ROOT, *, fps=20, existing_report=False):
    root = Path(root).resolve()
    record = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat()}
    write(root / 'finalization_state.json', record)
    checking_published_revision = existing_report
    try:
        if not existing_report:
            refresh(root, videos=True, fps=fps, scene_images=True)
            checking_published_revision = True
        from .release_check import check
        release = check(root)
        if not release['passed']:
            raise ValueError('Independent release check failed; see independent_release_check.json')
        from .delivery_audit import audit
        delivery = audit(root)
        if delivery['status'] != 'passed':
            raise ValueError('Media/link delivery check failed; see delivery_audit.json')
        from .catalog_bridge import attach
        current = attach(root.parent)
        if not current or current['revision'] != release['revision']:
            raise ValueError('Current study catalog registration failed')
        record.update(status='complete', revision=release['revision'],
                      nominal_attempts=1200, separate_drift_attempts=200,
                      report_refresh='Existing qualified report rechecked' if existing_report else 'New report and all media refreshed',
                      independent_checks='independent_release_check.json', delivery='delivery_audit.json',
                      current_study_registry='../current_study.json',
                      completed_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        record.update(status='failed', error=repr(error), evidence_preserved=True)
        write(root / 'finalization_state.json', record)
        state_path = root / 'refresh_state.json'
        if checking_published_revision and state_path.exists():
            state = json.loads(state_path.read_text(encoding='utf-8'))
            state.update(status='withheld_final_checks', finalization_error=repr(error))
            write(state_path, state)
            # Immutable report/media revisions remain available for diagnosis;
            # the entry point must not describe a failed release as current.
            (root / 'index.html').write_text(
                '<!doctype html><html lang="en"><meta charset="utf-8"><title>Whole-body release withheld</title>'
                '<h1>Current measurements withheld pending release checks</h1><p>Raw trials and archived reports are preserved.</p><pre>'
                + html.escape(repr(error)) + '</pre><p>See finalization_state.json and the linked audit records. '
                'Resolve the recorded failure and rerun the finalizer.</p></html>', encoding='utf-8')
        raise
    write(root / 'finalization_state.json', record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--fps', type=float, default=20)
    parser.add_argument('--existing-report', action='store_true', help='Recheck an already refreshed report without generating a new report revision')
    args = parser.parse_args()
    print(json.dumps(finalize(args.root, fps=args.fps, existing_report=args.existing_report), indent=2))
