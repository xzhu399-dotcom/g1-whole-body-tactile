"""Audit the prespecified W01 navigation-only drift factor against nominal trials."""
import argparse
import json
from pathlib import Path
import numpy as np
from .walking_replay import digest
from ..restart.run import save_json


def audit(nominal,drift):
    nominal,drift=Path(nominal),Path(drift);read=lambda p:json.loads(p.read_text())
    p,q=read(nominal/'campaign_protocol.json'),read(drift/'campaign_protocol.json')
    problems=[];rows=[]
    if p['uncertainty_profile']!='nominal' or q['uncertainty_profile']!='drift':raise ValueError('Profile campaign roles do not match')
    for key in ['source_hashes','variants','seeds','strategies','duration_s']:
        if p[key]!=q[key]:problems.append('Factor protocol differs: '+key)
    if q['families']!=['W01'] or 'W01' not in p['families']:problems.append('Factor family scope differs')
    for variant in q['variants']:
        for seed in q['seeds']:
            for mode in q['strategies']:
                name=f'W01-V{variant:02d}-S{seed:02d}-{mode}'
                a,b=nominal/name,drift/name
                ma,mb=read(a/'metrics.json'),read(b/'metrics.json')
                for key in ['model_sha256','public_prior_sha256','duration_budget_s','protocol_source_hashes','strategy','seed','variant']:
                    if ma[key]!=mb[key]:problems.append(name+' differs: '+key)
                for filename in ['controller.json','evaluator_truth.json','prior_map.json']:
                    if digest(a/filename)!=digest(b/filename):problems.append(name+' differs: '+filename)
                with np.load(a/'trajectory.npz',allow_pickle=False) as ta,np.load(b/'trajectory.npz',allow_pickle=False) as tb:
                    # Both controllers settle for5s; noise may alter navigation
                    # belief, but no actuator command depends on it during this phase.
                    na=int(np.searchsorted(ta['time_s'],5.));nb=int(np.searchsorted(tb['time_s'],5.))
                    same=(na==nb and np.array_equal(ta['qpos'][:na],tb['qpos'][:nb]) and np.array_equal(ta['qvel'][:na],tb['qvel'][:nb]))
                    if not same:problems.append(name+' initial settle physics differs')
                ca,cb=read(a/'sensor_contract.json'),read(b/'sensor_contract.json')
                ua,ub=ca.pop('navigation_uncertainty'),cb.pop('navigation_uncertainty')
                if ca!=cb or ua['changes_low_level_imu'] or ub['changes_low_level_imu'] or ua['changes_physics'] or ub['changes_physics']:
                    problems.append(name+' sensor/physics factor contract differs')
                rows.append({'run':name,'initial_settle_physics_identical':same,'nominal_success':ma['success'],'drift_success':mb['success']})
    result={'status':'passed' if not problems else 'failed','scope':'Navigation-only synthetic drift; matched scene, seed, physical initial state, policy and all other declared sensor parameters','matched_profile_pairs':len(rows),'problems':problems,'pairs':rows,'audit_source_sha256':digest(__file__)}
    save_json(drift/'navigation_uncertainty_factor_audit.json',result)
    print(json.dumps({k:result[k] for k in ['status','matched_profile_pairs','problems']}))
    if problems:raise ValueError('Navigation uncertainty factor audit failed')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--nominal',required=True,type=Path);p.add_argument('--drift',required=True,type=Path);a=p.parse_args();audit(a.nominal,a.drift)
