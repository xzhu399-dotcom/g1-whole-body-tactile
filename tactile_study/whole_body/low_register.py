"""Register scientific qualification only after physical, native and replay checks.

This module does not alter trial evidence or infer qualification from a completed
launcher alone. A changed source closure needs a matching new physical gate.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from .low_campaign import existing_record
from tactile_study.uncertain_map.campaign_status import load_status
from tactile_study.uncertain_map.cache_lock import run_cache_lock
from tactile_study.restart.run import save_json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def register(root, campaign, qualification_gate):
    root, campaign, gate_path = map(lambda p:Path(p).resolve(), (root,campaign,qualification_gate))
    if campaign.parent != root/'runs':
        raise ValueError('Only a measured campaign directly under this study runs folder can be registered')
    protocol_path=campaign/'campaign_protocol.json'
    protocol=read(protocol_path);gate=read(gate_path)
    if gate.get('status')!='passed' or gate.get('source_hashes')!=protocol['source_hashes']:
        raise ValueError('A passed physical qualification gate matching the exact source closure is required')
    if set(protocol['variants'])!=set(range(1,11)) or set(protocol['seeds'])!=set(range(101,111)):
        raise ValueError('Current publication requires ten variants and held-out seeds101..110')
    if set(protocol['strategies'])!={'whole_body','distal_only'}:
        raise ValueError('Both tactile coverage modes are required')
    integrity=read(campaign/'campaign_integrity.json')
    if integrity['status']!='passed' or integrity['source_hashes_before']!=protocol['source_hashes'] or integrity['source_hashes_after']!=protocol['source_hashes']:
        raise ValueError('Campaign execution/source integrity failed')
    # Verify actual final-source development completions, not just a prose
    # status line. Failed development trajectories stay present and excluded.
    demonstrated=set()
    for folder in gate['final_source_development_cohorts']:
        for meta_path in (root/folder).glob('*/metrics.json'):
            m=read(meta_path)
            if (m.get('success') and m.get('strategy')=='whole_body'
                    and m.get('cohort')=='development' and m.get('protocol_source_hashes')==protocol['source_hashes']):
                demonstrated.add(m['family_id'])
    if not set(protocol['families']).issubset(demonstrated):
        raise ValueError('Gate lacks an actual final-source whole-body completion for each requested family')
    rows={};manifest=[]
    digest=sha(protocol_path)
    for family in protocol['families']:
        for variant in protocol['variants']:
            for seed in protocol['seeds']:
                for mode in protocol['strategies']:
                    name=f'{family}-V{variant:02d}-S{seed:02d}-{mode}';folder=campaign/name
                    cohort='measured' if mode=='whole_body' else 'control'
                    expected={'run_id':name,'family_id':family,'variant':variant,'seed':seed,'strategy':mode,
                              'cohort':cohort,'uncertainty_profile':protocol['uncertainty_profile'],
                              'navigation_uncertainty':protocol['uncertainty_profile'],
                              'duration_budget_s':protocol['duration_budget_s']}
                    existing_record(folder,expected,protocol['source_hashes'],digest)
                    for filename in ('native_contacts.jsonl.gz','sensor_surface_contacts.jsonl.gz','permitted_inputs.jsonl.gz','trajectory.npz'):
                        if not (folder/filename).is_file():
                            raise ValueError('Required native evidence missing: '+str(folder/filename))
                    rows[(family,variant,seed,mode)]=read(folder/'metrics.json')
                    manifest.append({'run_id':name,'metrics_sha256':sha(folder/'metrics.json'),'native_audit_sha256':sha(folder/'audit.json')})
                a=rows[(family,variant,seed,'whole_body')];b=rows[(family,variant,seed,'distal_only')]
                for key in ('model_sha256','public_prior_sha256','initial_actual_pose_evaluator_only','pairing_protocol_id','duration_budget_s'):
                    if a[key]!=b[key]:raise ValueError('Paired experiment mismatch: '+key)
                for filename in ('prior_map.json','controller.json'):
                    if sha(campaign/a['run_id']/filename)!=sha(campaign/b['run_id']/filename):
                        raise ValueError('Paired prior or motor contract differs')
    expected_count=len(protocol['families'])*200
    if len(rows)!=expected_count or integrity.get('completed')!=expected_count:
        raise ValueError('Incomplete matrix')
    replay_path=campaign/'stratified_permitted_input_replay_audit.json';replay=read(replay_path)
    expected_replays={m['run_id'] for m in rows.values() if m['seed']==101}
    if (replay.get('status')!='passed' or replay.get('failures') or replay.get('remaining')
            or {r['run_id'] for r in replay['results']}!=expected_replays):
        raise ValueError('Prespecified complete seed101 replay stratum has not passed')
    for name in sorted(expected_replays):
        folder=campaign/name;r=read(folder/'permitted_input_replay_audit.json')
        if (r.get('status')!='passed' or r.get('uncertainty_profile')!=protocol['uncertainty_profile']
                or r.get('permitted_inputs_sha256')!=sha(folder/'permitted_inputs.jsonl.gz')
                or r.get('navigation_log_sha256')!=sha(folder/'navigation.jsonl.gz')
                or r.get('trajectory_native_world_contacts_evaluator_and_truth_layout_opened') is not False):
            raise ValueError('Sensor-only replay digest/boundary mismatch: '+name)
    record={'status':'validated','qualified_at_utc':datetime.now(timezone.utc).isoformat(),
            'registration_source_sha256':sha(__file__),
            'families':protocol['families'],'uncertainty_profile':protocol['uncertainty_profile'],
            'physical_qualification_gate':str(gate_path.relative_to(root)),
            'physical_qualification_gate_sha256':sha(gate_path),'protocol_sha256':digest,
            'native_audits_passed':len(rows),'paired_attempts_verified':len(rows)//2,
            'native_metadata_audit_manifest_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
            'sensor_only_replays_passed':len(expected_replays),
            'replay_summary':str(replay_path.relative_to(root)),'replay_summary_sha256':sha(replay_path),
            'qualification_scope':'Physical motor/scene feasibility, exact matched source, all native audits and held-out sensor-only replay; no claim of optimal placement or calibrated global tactile SLAM',
            'failed_zero_contact_and_control_attempts_retained':True,
            'limitations':'Prone start/end for C01/C03; bounded waist residual is not a general height controller. Distal condition retains fixed common limb-support odometry. C02 can complete with hands-first or no body touch.'}
    save_json(campaign/'low_scientific_qualification.json',{'record':record,'audited_trial_manifest':manifest})
    registry=root/'campaign_status.json'
    with run_cache_lock(root,registry):
        status=load_status(root);status.pop('source_sha256',None)
        status['requires_explicit_qualification']=sorted(set(status.get('requires_explicit_qualification',[]))|set(protocol['families']))
        status['campaigns'][campaign.name]=record
        temporary=root/f'campaign_status.{os.getpid()}.tmp.json'
        save_json(temporary,status);os.replace(temporary,registry)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('--root',type=Path,default=Path('study/tactile_navigation_whole_body'))
    parser.add_argument('--qualification-gate',type=Path,default=Path('study/tactile_navigation_whole_body/qualification/low_frozen_gate_v05.json'))
    args=parser.parse_args();print(json.dumps(register(args.root,args.campaign,args.qualification_gate)),flush=True)
