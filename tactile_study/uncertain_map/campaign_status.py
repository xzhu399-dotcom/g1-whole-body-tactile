"""External scientific qualification without rewriting immutable trial records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


SCHEMA = 'uncertain_campaign_qualification_v1'
ALLOWED = {'validated', 'diagnostic_only', 'pending_validation'}


def load_status(root):
    path = Path(root)/'campaign_status.json'
    if not path.exists(): return {'schema': SCHEMA, 'campaigns': {}, 'source_sha256': None}
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != SCHEMA or not isinstance(data.get('campaigns'), dict):
        raise ValueError('Invalid external campaign qualification registry')
    required = data.get('requires_explicit_qualification', [])
    if not isinstance(required, list) or any(family not in {'W01', 'W02', 'W03', 'W04', 'C01', 'C02', 'C03'} for family in required):
        raise ValueError('Invalid family qualification requirement')
    for name, record in data['campaigns'].items():
        if record.get('status') not in ALLOWED:
            raise ValueError('Unknown campaign qualification: '+name)
        if record['status'] != 'validated' and not record.get('reason'):
            raise ValueError('Withheld campaign needs an explicit reason: '+name)
    return dict(data, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def qualification_record(qualification, campaign, family):
    record = qualification['campaigns'].get(campaign)
    if record is None and family in qualification.get('requires_explicit_qualification', []):
        return {'status': 'pending_validation',
                'reason': family+' requires explicit scientific qualification before current publication; this campaign has no approval record.'}
    return record


def withhold_unqualified(selected, selections, qualification):
    """Clear the newest selected protocol before aggregation, without fallback."""
    withheld = []
    for mode, families in selected.items():
        for family, rows in families.items():
            key = selections[mode][family]
            if not key: continue
            campaign = key.split('__', 1)[0]
            record = qualification_record(qualification, campaign, family)
            if record is None or record['status'] == 'validated': continue
            withheld.append({'family_id': family, 'strategy': mode, 'campaign': campaign,
                             'qualification': record, 'audited_attempts_withheld': len(rows),
                             'native_records_preserved': True, 'fallback_to_previous_campaign': False})
            selected[mode][family] = []
            selections[mode][family] = None
    return withheld
