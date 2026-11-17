"""Publish a walking campaign only after physical, paired, native and replay gates."""
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path
from ..uncertain_map.cache_lock import run_cache_lock
from ..uncertain_map.reporting import write
from ..uncertain_map.campaign_status import SCHEMA
from .walking_gate import physical_gate
from .walking_audit import audit as audit_matrix
from .walking_motion_audit import audit as audit_motion
from .walking_profile_audit import audit as audit_profile
from .walking_replay import replay,digest
from .reporting import audit_summary,pair_compatible


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def set_record(root,campaign,record):
    root=Path(root);target=root/'campaign_status.json'
    with run_cache_lock(root,target):
        registry=read(target) if target.exists() else {'schema':SCHEMA,'campaigns':{}}
        registry['requires_explicit_qualification']=['W01','W02','W04','C01','C02','C03']
        registry['campaigns'][campaign.name]=record
        write(target,registry)


def register(root,campaign,*,nominal_counterpart=None,ensure_replays=False):
    root,campaign=Path(root).resolve(),Path(campaign).resolve()
    try:
        gate=physical_gate(root);protocol=read(campaign/'campaign_protocol.json')
        if protocol['cohort']!='measured' or protocol['variants']!=list(range(1,11)) or protocol['seeds']!=list(range(101,111)):
            raise ValueError('Current publication requires the prespecified measured10x10 matrix')
        integrity=read(campaign/'campaign_integrity.json')
        if integrity['status']!='passed' or not integrity['all_requested_attempts_finalized']:raise ValueError('Campaign execution not intact/complete')
        matrix=audit_matrix(campaign)
        if protocol['source_hashes']!=gate['source_hashes']:raise ValueError('Physical gate source differs from measured campaign')
        selected={};replays=[];native_count=0;motion=[]
        for family in protocol['families']:
            for variant in protocol['variants']:
                for seed in protocol['seeds']:
                    for mode in protocol['strategies']:
                        run=campaign/f'{family}-V{variant:02d}-S{seed:02d}-{mode}'
                        if seed==101:
                            replay_path=run/'permitted_input_replay_audit.json'
                            if ensure_replays and not replay_path.exists():replay(run,seed=seed,strategy=mode,uncertainty_profile=protocol['uncertainty_profile'])
                            result=read(replay_path)
                            if result['status']!='passed' or result['permitted_inputs_sha256']!=digest(run/'permitted_inputs.jsonl.gz'):
                                raise ValueError('Representative replay missing/stale/failed: '+run.name)
                            replays.append({'run':run.name,'audit_sha256':digest(replay_path)})
                        row=audit_summary(root,run)
                        if seed==101 and (row['information_audit'].get('saved_replay_status')!='passed' or not row['information_audit'].get('replay_input_digest_verified')):
                            raise ValueError('Independent input audit could not verify replay: '+run.name)
                        native_count+=1;selected[(family,variant,seed,mode)]=row
                        motion.append(audit_motion(run))
        for family in protocol['families']:
            for variant in protocol['variants']:
                for seed in protocol['seeds']:
                    a=selected[(family,variant,seed,'whole_body')];b=selected[(family,variant,seed,'distal_only')]
                    problems=pair_compatible(a,b)
                    if problems:raise ValueError('Independent paired native audit failed: '+str(problems))
        write(campaign/'physical_probe_motion_audit.json',{'status':'completed','runs':motion})
        factor=None
        if protocol['uncertainty_profile']=='drift':
            if nominal_counterpart is None:
                options=[]
                for path in (root/'runs').glob('*/campaign_protocol.json'):
                    other=read(path)
                    if other.get('cohort')=='measured' and other.get('uncertainty_profile')=='nominal' and other.get('source_hashes')==protocol['source_hashes'] and 'W01' in other.get('families',[]):options.append(path.parent)
                if len(options)!=1:raise ValueError('Select exactly one matching frozen nominal campaign before registering drift')
                nominal_counterpart=options[0]
            factor=audit_profile(nominal_counterpart,campaign)
        stamp=datetime.now(timezone.utc).isoformat()
        evidence={'physical_qualification':root/'development/walking_physical_qualification.json',
            'scientific_matrix':campaign/'scientific_audit.json','execution_integrity':campaign/'campaign_integrity.json',
            'physical_probe_motion':campaign/'physical_probe_motion_audit.json'}
        if factor:evidence['uncertainty_factor']=campaign/'navigation_uncertainty_factor_audit.json'
        record={'status':'validated','qualified_utc':stamp,'scope':'Physical feasibility, all native/input audits, paired frozen matrix and prespecified exact sensor-only replays; no hardware optimal-placement claim',
            'uncertainty_profile':protocol['uncertainty_profile'],'families':protocol['families'],
            'audited_attempts':native_count,'paired_attempts':matrix['matched_pairs'],
            'prespecified_replays':len(replays),'replay_sampling':'seed101, all variants/families/modes',
            'replay_evidence':replays,'source_hashes':protocol['source_hashes'],
            'evidence':{name:{'path':str(path.relative_to(root)),'sha256':digest(path)} for name,path in evidence.items()},
            'failed_and_zero_contact_trials_retained':True,'common_stance_odometry_disclosed':True,
            'qualification_adapter_sha256':digest(__file__)}
        set_record(root,campaign,record)
        write(campaign/'publication_qualification.json',record)
        print(json.dumps({'campaign':campaign.name,'status':'validated','audited_attempts':native_count,'replays':len(replays)}),flush=True)
        return record
    except Exception as error:
        set_record(root,campaign,{'status':'pending_validation','reason':str(error),'qualification_adapter_sha256':digest(__file__)})
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--campaigns',nargs='+',type=Path,required=True)
    p.add_argument('--ensure-replays',action='store_true');a=p.parse_args()
    for campaign in a.campaigns:register(a.root,campaign,ensure_replays=a.ensure_replays)
