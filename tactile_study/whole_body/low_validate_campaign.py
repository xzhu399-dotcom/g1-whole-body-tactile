"""Replay a prespecified stratified sample while a low campaign completes."""
import argparse
import json
from pathlib import Path
import time

from .low_replay import audit
from tactile_study.restart.run import save_json


def validate(campaign):
    campaign = Path(campaign)
    protocol = json.loads((campaign / 'campaign_protocol.json').read_text(encoding='utf-8'))
    # Prespecified sample: seed 101, every physical variant, both conditions.
    names = [f'{family}-V{variant:02d}-S101-{strategy}'
             for family in protocol['families'] for variant in protocol['variants']
             for strategy in protocol['strategies']]
    pending = set(names)
    results, failures = [], []
    while pending:
        found = False
        for name in sorted(pending):
            directory = campaign / name
            if not (directory / 'audit.json').exists():
                continue
            found = True
            try:
                results.append(audit(directory))
                print(json.dumps(results[-1]), flush=True)
            except Exception as error:
                failures.append({'run_id': name, 'error': repr(error)})
                print(json.dumps(failures[-1]), flush=True)
            pending.remove(name)
            save_json(campaign / 'stratified_permitted_input_replay_audit.json', {
                'status': 'in_progress' if pending else 'failed' if failures else 'passed',
                'sampling_rule': 'Seed 101; every scene variant; both strategies; chosen before results',
                'planned': len(names), 'completed': len(results) + len(failures),
                'remaining': sorted(pending), 'results': results, 'failures': failures})
        if not found:
            if (campaign / 'campaign_integrity.json').exists():
                raise RuntimeError(f'Campaign finished but {len(pending)} required audited runs are missing')
            time.sleep(5.)
    if failures:
        raise RuntimeError('Permitted-input replay failed; details preserved')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    validate(parser.parse_args().campaign)
