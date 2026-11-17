"""Audited whole-body versus distal-only tactile placement study publication.

Nominal six-family experiments and the prespecified W01 drift sensitivity are
kept separate. Prior stair failures are historical context, never current rows.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
from ..restart import reporting as native
from ..restart.browser_video import ensure_browser_video
from ..uncertain_map.cache_lock import run_cache_lock
from ..uncertain_map.campaign_status import load_status, qualification_record
from ..uncertain_map.reporting import write, sha, csv_rows, pair_compatible, _copy_alias
from . import analysis, media
from .analysis import FAMILIES, ALL_FAMILIES, MODES, read, profile
from .information_audit import validate_run
from .visuals import surface_figures, PART_VIEWS, SUPPORT_VIEWS, TITLES

DEFAULT_ROOT=Path(__file__).resolve().parents[2]/'study/tactile_navigation_whole_body'
EXPECTED_SEEDS=tuple(range(101,111))
NAMES={f['id']:f['name'] for f in native.FAMILIES}
LABELS={'whole_body':'Whole-body navigation skin','distal_only':'Distal-only navigation skin'}
PART_COLUMNS=('head','chest','back','torso_sides','pelvis','shoulder','upper_arm','forearm','wrist','hand','hip','thigh','shin','ankle','foot')
STYLE='body{max-width:1640px;margin:28px auto;padding:0 24px;font:18px/1.5 system-ui;color:#203b4d;background:#edf3f6}section{background:white;padding:22px;margin:20px 0}img,video{max-width:100%;width:100%}td,th{padding:7px 12px;text-align:left;border-bottom:1px solid #d6e0e6}code{overflow-wrap:anywhere}.warning{background:#fff0d5;padding:15px;color:#783b23}.parts{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}'


def page(title, body):return '<!doctype html><html lang="en"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style>'+body+'</html>'


def audit_summary(root, run):
    with run_cache_lock(root,run):
        base=native.summarize_cached(root,run)
        information=validate_run(root,run)
        projected=analysis.project_run(root,run,base)
    return dict(projected,information_audit=information)


def _warm_one(args):
    root,run=map(Path,args)
    try:
        audit_summary(root,run)
        return {'run':str(run),'passed':True}
    except Exception as exc:return {'run':str(run),'passed':False,'error':str(exc)}


def warm_caches(root=DEFAULT_ROOT,workers=2):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    root=Path(root).resolve();runs=sorted(p.parent for p in (root/'runs').rglob('metrics.json') if 'source_snapshot' not in p.parts and (p.parent/'audit.json').exists() and read(p).get('cohort') in ('measured','control'))
    index_path=root/'analysis_cache/warm_completed_index.json'
    previous=read(index_path) if index_path.exists() else {}
    # UI/report text changes do not invalidate per-run audit projections.
    code={name:sha(Path(__file__).with_name(name)) for name in ('analysis.py','information_audit.py','common.py')}
    def signature(run):
        paths=[p for p in run.iterdir() if p.is_file()]+list((run/'source_snapshot').rglob('*'))
        return {'code':code,'files':{str(p.relative_to(run)):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths if p.is_file()}}
    signatures={str(run):signature(run) for run in runs}
    def unchanged(run):
        old=previous.get(str(run),{});new=signatures[str(run)]
        return old.get('files')==new['files'] and all(old.get('code',{}).get(k)==v for k,v in new['code'].items())
    pending=[run for run in runs if not unchanged(run)]
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(_warm_one,(str(root),str(run))) for run in pending]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results)%25==0 or len(results)==len(pending):print(json.dumps({'audited':len(results),'planned':len(pending),'unchanged_cached':len(runs)-len(pending),'failures':sum(not r['passed'] for r in results)}),flush=True)
    for result in results:
        if result['passed']:previous[result['run']]=signatures[result['run']]
    write(index_path,previous)
    result={'passed':all(r['passed'] for r in results),'completed_runs_checked':len(results),'unchanged_cached':len(runs)-len(pending),'results':results,'publishes_results':False,
        'cache_scope':'Metadata skip is only for opportunistic warming. Final publication rechecks native and input content digests.'}
    write(root/'analysis_cache/input_and_native_warm_audit.json',result)
    return result


def collect(root):
    root=Path(root);cohorts=defaultdict(list);rejected=[];incomplete=[];excluded=[]
    qualification=load_status(root)
    for p in sorted((root/'runs').rglob('metrics.json')):
        if 'source_snapshot' in p.parts:continue
        run=p.parent
        meta=read(p)
        campaign=run.relative_to(root/'runs').parts[0]
        if qualification['campaigns'].get(campaign,{}).get('status')=='diagnostic_only':
            excluded.append({'run':str(run),'cohort':meta.get('cohort'),'reason':'Explicitly retired diagnostic campaign','qualification':qualification['campaigns'][campaign]})
            continue
        if meta.get('cohort') not in ('measured','control'):
            excluded.append({'run':str(run),'cohort':meta.get('cohort'),'reason':'Development or diagnostic cohort; excluded from current measurements'})
            continue
        if not (run/'audit.json').exists():incomplete.append(str(run));continue
        try:
            row=audit_summary(root,run);m=row['metrics']
            if m['family_id'] not in FAMILIES or m['strategy'] not in MODES:raise ValueError('Unknown current family or strategy')
            if not m.get('protocol_sha256'):raise ValueError('Missing frozen experiment protocol')
            row['completed_mtime_ns']=p.stat().st_mtime_ns
            campaign=run.relative_to(root/'runs').parts[0]
            row['campaign']=campaign
            key='__'.join((campaign,profile(m),m['cohort'],m['strategy'],m['protocol_sha256'][:12]))
            cohorts[key].append(row)
        except Exception as exc:
            rejected.append({'run':str(run),'error':str(exc),'family_id':meta.get('family_id'),'strategy':meta.get('strategy'),
                'uncertainty_profile':meta.get('uncertainty_profile','invalid_or_missing'),'campaign':run.parent.name,'completed_mtime_ns':p.stat().st_mtime_ns,'cohort':meta.get('cohort')})
    return dict(cohorts),rejected,incomplete,excluded


def selected_cohorts(cohorts,qualification,rejected,uncertainty_profile='nominal',families=FAMILIES):
    selected={mode:{f:[] for f in families} for mode in MODES};selection={mode:{} for mode in MODES};withheld=[]
    for mode in MODES:
        for family in families:
            candidates=[]
            for key,rows in cohorts.items():
                subset=[r for r in rows if r['metrics']['family_id']==family and r['metrics']['strategy']==mode and profile(r['metrics'])==uncertainty_profile and r['metrics']['cohort'] in ('measured','control')]
                if subset:candidates.append((max(r['completed_mtime_ns'] for r in subset),key,subset))
            if not candidates:selection[mode][family]=None;continue
            stamp,key,rows=max(candidates,key=lambda item:item[:2]);record=qualification_record(qualification,rows[0]['campaign'],family)
            errors=[]
            if not record or record['status']!='validated':errors.append('Campaign requires explicit scientific qualification')
            if any(r.get('information_audit',{}).get('saved_replay_status')!='passed' or not r.get('information_audit',{}).get('replay_input_digest_verified') for r in rows if r['metrics']['seed']==101):
                errors.append('Prespecified seed101 stratum requires passed navigation replay with matching input digest')
            if any(r.get('family_id')==family and r.get('strategy')==mode and r['uncertainty_profile']==uncertainty_profile and r.get('cohort') in ('measured','control') and r['completed_mtime_ns']>=stamp for r in rejected):errors.append('Newest measured record failed its audit; no fallback')
            expected={(v,s) for v in range(1,11) for s in EXPECTED_SEEDS}
            observed=[(int(r['metrics']['variant']),int(r['metrics']['seed'])) for r in rows]
            if set(observed)!=expected or len(observed)!=len(expected):errors.append('Expected 10 variants x prespecified seeds101..110')
            if len({r['extra']['prior_sha256'] for r in rows})!=1:errors.append('Public prior differs across hidden variants')
            if len({r['extra']['controller_sha256'] for r in rows})!=1:errors.append('Controller/checkpoint contract differs within the selected family cohort')
            if errors:
                withheld.append({'family_id':family,'strategy':mode,'profile':uncertainty_profile,'cohort':key,'reasons':errors,'qualification':record})
                selection[mode][family]=None
            else:selected[mode][family]=rows;selection[mode][family]=key
    return selected,selection,withheld


def paired_results(selected,families=FAMILIES):
    pairs=[];errors=[]
    for family in families:
        a={(r['metrics']['variant'],r['metrics']['seed']):r for r in selected['whole_body'][family]}
        b={(r['metrics']['variant'],r['metrics']['seed']):r for r in selected['distal_only'][family]}
        for key in sorted(set(a)|set(b)):
            if key not in a or key not in b:errors.append({'family_id':family,'variant_seed':key,'reasons':['Missing paired mode']});continue
            reasons=pair_compatible(a[key],b[key])
            if profile(a[key]['metrics'])!=profile(b[key]['metrics']):reasons.append('Navigation uncertainty profile differs')
            if reasons:errors.append({'family_id':family,'variant_seed':key,'reasons':reasons});continue
            row={'family_id':family,'variant':key[0],'seed':key[1],'uncertainty_profile':profile(a[key]['metrics'])}
            for mode,item in (('whole_body',a[key]),('distal_only',b[key])):
                row[mode+'_run']=item['run'];row[mode+'_success']=bool(item['metrics']['success']);row[mode+'_duration_s']=item['duration_s']
                row[mode+'_broad_contact_episodes']=item['extra']['broad_body_contact_episodes']
                row[mode+'_xy_pose_rmse_m']=item['metrics'].get('xy_pose_rmse_m')
            pairs.append(row)
    outcomes={f:{'pairs':sum(p['family_id']==f for p in pairs),
        'both_completed':sum(p['family_id']==f and p['whole_body_success'] and p['distal_only_success'] for p in pairs),
        'whole_body_only_completed':sum(p['family_id']==f and p['whole_body_success'] and not p['distal_only_success'] for p in pairs),
        'distal_only_completed':sum(p['family_id']==f and not p['whole_body_success'] and p['distal_only_success'] for p in pairs),
        'neither_completed':sum(p['family_id']==f and not p['whole_body_success'] and not p['distal_only_success'] for p in pairs)} for f in families}
    return {'pairs':pairs,'outcome_pairs_by_family':outcomes,'withheld_pairs':errors,'interpretation':'Whole-body versus distal-only navigation/estimation/reflex bundle, with common stance odometry and unchanged low-level balance sensing. Not an isolated patch or IMU-only causal effect.'}


def ratio(group):return f"{group.get('successes',0)}/{group['attempts']}" if group['attempts'] else 'N/A'


def rate_figure(groups,path,title):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(17,10))
    for axis,role_,caption in zip(axes,('environment','support'),('Task/body contact (including raised support and body bracing)','Ordinary flat-floor stance')):
        values=np.full((len(FAMILIES),len(PART_COLUMNS)),np.nan)
        for i,family in enumerate(FAMILIES):
            g=groups[family]
            if g['attempts']:
                for j,p in enumerate(PART_COLUMNS):
                    source=g['region_contact_robot_step_percent'][role_] if p in ('chest','back','torso_sides') else g['body_contact_robot_step_percent'][role_]
                    values[i,j]=source.get(p,0.)
        palette=plt.colormaps['YlOrRd'].copy();palette.set_bad('#dfe7ec')
        im=axis.imshow(np.ma.masked_invalid(values),vmin=0,vmax=100,aspect='auto',cmap=palette)
        axis.set_xticks(range(len(PART_COLUMNS)),[p.replace('_','\n') for p in PART_COLUMNS]);axis.set_yticks(range(len(FAMILIES)),[f+': '+ratio(groups[f])+' goals' for f in FAMILIES]);axis.set_title(caption,loc='left')
        for i in range(len(FAMILIES)):
            for j in range(len(PART_COLUMNS)):
                v=values[i,j];text='N/A' if np.isnan(v) else ('<0.1' if 0<v<.05 else f'{v:.1f}')
                axis.text(j,i,text,ha='center',va='center',fontsize=9,color='white' if v>65 else '#203b4d')
        fig.colorbar(im,ax=axis,fraction=.025,label='% recorded 50Hz robot-steps')
    fig.suptitle(title,fontsize=18)
    fig.text(.5,.025,'Either-side union at >=1N; all failures and contact-free trials retained. Torso is split into chest/back/other surfaces.\nTask exposure is not information utility. Raw logger support unions and duration-weighted rates are separately exported.\nW03 is not executed in this revision; historical failed stair attempts are not pooled.',ha='center',fontsize=11)
    fig.tight_layout(rect=(.01,.10,.99,.94));fig.savefig(path,dpi=140);plt.close(fig)


def comparison_figure(groups,path):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(17,10));x=np.arange(len(FAMILIES))
    descriptors=(('success','Task completion (%)'),('broad_body_contact_trials','Trials with broad-body task contact'),('broad_body_precedes_any_distal_trials','Broad body before distal task/body contact\n(includes broad-body floor loading)'),('broad_body_attributed_decisions','Decisions explicitly attributed to broad-body cues'),('physical_broad_first_surface_cells','Coarse obstacle cells first touched by broad body'),('mean_trial_p95_summed_task_load_n','Mean trial 95th-percentile summed task load (N)'))
    for axis,(key,label) in zip(axes.flat,descriptors):
        for j,mode in enumerate(MODES):
            vals=[]
            for family in FAMILIES:
                g=groups[mode][family]
                value=100*g.get('successes',0)/g['attempts'] if key=='success' and g['attempts'] else g['whole_body_information'].get(key,np.nan)
                vals.append(np.nan if value is None else value)
            axis.bar(x+(j-.5)*.36,vals,.36,label=LABELS[mode],color=('#258d9b','#cb8b50')[j])
        axis.set_xticks(x,FAMILIES);axis.set_title(label);axis.grid(axis='y',alpha=.15)
        if 'load' in key:axis.set_yscale('symlog',linthresh=1);axis.set_ylabel('Linear 0-1 N, logarithmic above 1 N')
    axes.flat[0].legend(fontsize=10)
    fig.suptitle('Whole-body versus distal-only navigation | matched nominal trials',fontsize=18)
    fig.text(.5,.025,'Physical contact is recorded in both modes, including masked regions. Common stance odometry and balance IMU remain.\nFirst-contact timing includes broad-body floor loading; it is not obstacle-warning lead time.\nCoarse surface-cell coverage excludes flat ground and uses evaluator-only 50mm bins; it is an observation proxy, not information gain.\nControl decisions require explicit source attribution; unattributed events are retained separately. Loads include failed/stuck exposure.',ha='center',fontsize=11)
    fig.tight_layout(rect=(.01,.10,.99,.94));fig.savefig(path,dpi=140);plt.close(fig)


def select_example(rows):
    if not rows:return None,'No qualified current trial'
    successes=[r for r in rows if r['metrics']['success']]
    pool=successes or rows
    body=[r for r in pool if r['extra']['explicitly_broad_body_triggered_decisions']>0]
    pool=body or pool
    contacts=[r for r in pool if r['extra']['broad_body_contact_observed']]
    pool=contacts or pool
    median=float(np.median([r['duration_s'] for r in pool]))
    chosen=min(pool,key=lambda r:(abs(r['duration_s']-median),r['metrics']['variant'],r['metrics']['seed']))
    return chosen,'Behavior-selected example: prefer completed task, attributed broad-body decision, broad-body contact, then median duration. All failures and zero-touch attempts remain in rates; this clip is not a random typical trial.'


def refresh(root=DEFAULT_ROOT,*,videos=True,fps=20,scene_images=True):
    if not videos or not scene_images:
        raise ValueError('A current publication requires executed videos and scene images; use --audit-only for nonpublishing checks')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    revision=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    folder=root/'reports'/revision;folder.mkdir(parents=True)
    for name in ('reporting.py','analysis.py','information_audit.py','visuals.py','scene_overviews.py','media.py'):
        shutil.copy2(Path(__file__).with_name(name),folder/name)
    from ..uncertain_map import learning_visuals
    shutil.copy2(Path(learning_visuals.__file__),folder/'read_only_learning_visuals.py')
    cohorts,rejected,incomplete,excluded=collect(root);qualification=load_status(root)
    selected,selections,withheld=selected_cohorts(cohorts,qualification,rejected)
    groups={mode:{f:analysis.aggregate(selected[mode][f],f) for f in FAMILIES} for mode in MODES}
    paired=paired_results(selected)
    if paired['withheld_pairs']:raise ValueError('Current modes do not form valid pairs; no publication: '+str(paired['withheld_pairs'][:3]))
    for f in FAMILIES:
        priors={r['extra']['prior_sha256'] for mode in MODES for r in selected[mode][f]}
        if len(priors)>1:raise ValueError('Selected modes/variants do not share one public prior for '+f)
    stress,stress_selection,stress_withheld=selected_cohorts(cohorts,qualification,rejected,'drift',('W01',))
    stress_pairs=paired_results(stress,('W01',))
    stress_groups={mode:{'W01':analysis.aggregate(stress[mode]['W01'],'W01')} for mode in MODES}
    complete=all(groups[m][f]['attempts']==100 for m in MODES for f in FAMILIES) and len(paired['pairs'])==600
    stress_complete=all(stress_groups[m]['W01']['attempts']==100 for m in MODES) and len(stress_pairs['pairs'])==100
    if not complete or not stress_complete or rejected or withheld or stress_withheld or stress_pairs['withheld_pairs']:
        diagnostic={'revision':revision,'status':'withheld','matrix_complete':complete,'drift_matrix_complete':stress_complete,
            'withheld_campaigns':withheld+stress_withheld,'rejected_runs':rejected,'excluded_development_runs':excluded,
            'pair_errors':paired['withheld_pairs']+stress_pairs['withheld_pairs'],'current_aliases_changed':False}
        write(folder/'withheld.json',diagnostic);write(root/'last_refresh_attempt.json',diagnostic)
        raise ValueError('Full qualified paired matrix required before publication; see '+str(folder/'withheld.json'))
    figures=root/'contact_rate_images';figures.mkdir(parents=True,exist_ok=True)
    active=figures/(revision+'__whole_body.png');control=figures/(revision+'__distal_only.png');comparison=figures/(revision+'__comparison.png')
    rate_figure(groups['whole_body'],active,'Whole-body navigation skin | nominal | observed contact exposure')
    rate_figure(groups['distal_only'],control,'Distal-only navigation skin | nominal | all physical contact still recorded')
    comparison_figure(groups,comparison)
    current=[r for mode in MODES for f in FAMILIES for r in selected[mode][f]]
    stress_rows=[r for mode in MODES for r in stress[mode]['W01']]
    def trial_csv(rows):return [{'family_id':r['metrics']['family_id'],'variant':r['metrics']['variant'],'seed':r['metrics']['seed'],'strategy':r['metrics']['strategy'],
        'uncertainty_profile':profile(r['metrics']),'source_run':r['run'],'success':r['metrics']['success'],'termination_reason':r['metrics']['termination_reason'],
        'path_length_m':r['metrics'].get('path_length_m'),'xy_pose_rmse_m':r['metrics'].get('xy_pose_rmse_m'),'final_goal_distance_m':r['metrics'].get('final_goal_distance_m'),
        'duration_s':r['duration_s'],**{k:v for k,v in r['extra'].items() if isinstance(v,(str,int,float,bool)) or v is None}} for r in rows]
    csv_rows(folder/'current_trial_metrics.csv',trial_csv(current));csv_rows(folder/'paired_trials.csv',paired['pairs'])
    csv_rows(folder/'drift_trial_metrics.csv',trial_csv(stress_rows));csv_rows(folder/'drift_paired_trials.csv',stress_pairs['pairs'])
    csv_rows(folder/'part_contact_rates.csv',[{'family_id':f,'strategy':mode,**r} for mode in MODES for f in FAMILIES for r in groups[mode][f]['rates']])
    csv_rows(folder/'counterpart_exposure_rates.csv',[{'family_id':f,'strategy':mode,**r} for mode in MODES for f in FAMILIES for r in groups[mode][f]['counterpart_rates']])
    csv_rows(folder/'raw_support_rates.csv',[{'family_id':f,'strategy':mode,'body_part':part,'raw_support_robot_step_percent':v} for mode in MODES for f in FAMILIES for part,v in groups[mode][f].get('raw_support_robot_step_percent',{}).items()])
    csv_rows(folder/'region_contact_rates.csv',[{'family_id':f,'strategy':mode,'role':role_,'region':region,'robot_step_percent':v} for mode in MODES for f in FAMILIES for role_,values in groups[mode][f]['region_contact_robot_step_percent'].items() for region,v in values.items()])
    csv_rows(folder/'outcome_strata.csv',[{'family_id':f,'strategy':mode,'outcome':outcome,**values} for mode in MODES for f in FAMILIES for outcome,values in groups[mode][f]['outcome_strata'].items()])
    csv_rows(folder/'part_contact_trial_incidence.csv',[{'family_id':f,'strategy':mode,'role':role_,'body_part':part,'touching_trials':n,'attempts':groups[mode][f]['attempts']} for mode in MODES for f in FAMILIES for role_,values in groups[mode][f]['body_contact_trial_incidence'].items() for part,n in values.items()])
    csv_rows(folder/'candidate_surface_cells.csv',[{'family_id':f,'strategy':mode,**{k:v for k,v in cell.items() if not isinstance(v,(list,dict))},
        **dict(zip(('local_x_m','local_y_m','local_z_m'),cell['point_body_local_m'])),
        **dict(zip(('cell_x','cell_y','cell_z'),cell['cell_index']))} for mode in MODES for f in FAMILIES for cell in groups[mode][f]['region_cells']])
    csv_rows(folder/'decision_source_regions.csv',[{'family_id':r['metrics']['family_id'],'variant':r['metrics']['variant'],'seed':r['metrics']['seed'],
        'strategy':r['metrics']['strategy'],'source_scope':scope,'source_region_or_part':part,'attributed_decisions':n,
        'interpretation':'Explicit source attribution; one event may cite several parts/regions. Not isolated patch value.'}
        for r in current for scope,key in (('body_part','decisions_by_body_part'),('anatomical_region','decisions_by_region')) for part,n in r['extra'][key].items()])
    report={'schema':'whole_body_tactile_report_v1','revision':revision,'groups_by_mode':groups,'selected_cohorts':selections,'paired_comparison':paired,
        'campaign_qualification':qualification,'withheld_campaigns':withheld,'rejected_runs':rejected,'in_progress_runs':incomplete,'excluded_development_runs':excluded,
        'expected_seeds':list(EXPECTED_SEEDS),'expected_variants':list(range(1,11)),'current_families':list(FAMILIES),
        'input_audits':[{'run':r['run'],**r['information_audit']} for r in current+stress_rows],
        'drift_sensitivity':{'groups_by_mode':stress_groups,'paired_comparison':stress_pairs,'withheld':stress_withheld,'source_cohorts':stress_selection,
            'scope':'W01 only, prespecified synthetic navigation increment drift. Low-level IMU/physics are unchanged; not calibrated Unitree hardware noise. Kept separate from nominal heatmaps.'},
        'historical_stairs':{'current_attempts':0,'status':'not_executed_this_revision','source':'../tactile_navigation_uncertain/index.html','scope':'Previous open-sided stair study failed0/100 in both arms. No new stair controller or whole-body benefit is claimed.'},
        'videos':{},'learned_information_examples':{},'media_errors':[],'figures':{'whole_body':active.relative_to(root).as_posix(),'distal_only':control.relative_to(root).as_posix(),'comparison':comparison.relative_to(root).as_posix()},
        'definitions':{'task_contact':'Any non-flat-ground contact, or broad-body/non-stance floor contact. Ordinary flat-floor eligible upward stance is separate.',
            'region_classifier':'Link-local outward direction (negative reaction): torso +X chest, -X back; sides/upper/lower/edges retained. It remains anatomical when prone.',
            'cell_size_m':.01,'coverage_cell_size_m':.05,'contact_force_threshold_n':1.,'sample_hz':50,
            'caution':'Observed local 3D bins are not equal-area physical patches. Contacts occur on model collision geometry; overlaying them on a visual G1 mesh does not establish exact real shoulder-cap placement. Contact frequency, first-touch coverage and source-attributed actions do not establish causal value of an individual patch.'}}
    cards=[];video_cards=[];latest_families={};alias_jobs=[];page_jobs=[];json_jobs=[]
    for f in FAMILIES:
        group=groups['whole_body'][f];group['source_cohort']=selections['whole_body'][f]
        maps=surface_figures(group,root,'whole_body | nominal | all attempts');group['surface_images']=maps.relative_to(root).as_posix()
        destination=root/'body_surface_heatmaps'/f;aliases={}
        for name,alias in [('body_surface_contact_heatmap.png','latest_body_surface_heatmap.png'),('specific_body_parts_heatmap.png','latest_specific_body_parts.png')]+[(f'part_{p}.png',f'latest_part_{p}.png') for p in PART_VIEWS]+[(f'part_{p}_floor_stance.png',f'latest_part_{p}_floor_stance.png') for p in SUPPORT_VIEWS]:
            alias_jobs.append((maps/name,destination/alias,False));aliases[name]=(destination/alias).relative_to(root).as_posix()
        latest_families[f]={'immutable_surface_directory':maps.relative_to(root).as_posix(),'surface_aliases':aliases}
        links=''.join(f'<p><a href="latest_part_{p}.png">{html.escape(TITLES[p])}</a></p>' for p in PART_VIEWS)
        links+=''.join(f'<p><a href="latest_part_{p}_floor_stance.png">{html.escape(TITLES[p])}: ordinary floor stance</a></p>' for p in SUPPORT_VIEWS)
        page_jobs.append((destination/'index.html',page(f+' body-part heatmaps',f'<h1>{f}: measured task-contact surfaces</h1><p>{ratio(group)} completed tasks. Every attempt remains included.</p><img src="latest_body_surface_heatmap.png"><img src="latest_specific_body_parts.png"><div class="parts">'+links+'</div><p>Gray means no observed task contact when trials exist; no trials means unavailable evidence. Cell bins are not calibrated physical patch areas.</p>')))
        chosen,selection=select_example(selected['whole_body'][f]);video_html='<p>No qualified current example is available.</p>'
        learned_html=''
        if chosen:
            learned_folder=root/'learned_information'/f/(chosen['campaign']+'_'+Path(chosen['run']).name+'_'+sha(learning_visuals.__file__)[:8])
            learned=learning_visuals.render_learning(chosen['run'],learned_folder)
            report['learned_information_examples'][f]={'folder':learned_folder.relative_to(root).as_posix(),'source':chosen['run'],'selection':selection,
                'retained_contact_cells':learned.get('retained_contact_cells'),'true_pose_or_scene_geometry_loaded':False}
            learned_html=f'<h3>What navigation inferred from its permitted inputs</h3><img src="{(learned_folder/"learned_information.png").relative_to(root).as_posix()}"><p>Gray remains unknown; contact patches do not reconstruct a complete room. The plot loads no evaluator geometry or true trajectory.</p>'
        video_dir=root/'example_videos'/f;video_dir.mkdir(parents=True,exist_ok=True)
        if chosen and videos:
            target=video_dir/(chosen['campaign']+'_'+chosen['metrics']['protocol_sha256'][:8])/(Path(chosen['run']).name+'__media_'+sha(media.__file__)[:8])
            try:
                qa=media.render(chosen['run'],target,fps=fps);browser=ensure_browser_video(target)
                alias_jobs.append((target/browser['delivery'],video_dir/'latest_trial.mp4',True))
                data={'source':chosen['run'],'folder':target.relative_to(root).as_posix(),'selection':selection,'outcome':chosen['metrics']['termination_reason'],'browser_delivery':browser}
                camera=qa['head_camera_qa'];data['diagnostic_camera']=camera
                report['videos'][f]=data;json_jobs.append((video_dir/'latest.json',data))
                video_html=f'<p>{html.escape(selection)} Outcome: {html.escape(data["outcome"])}.</p><video controls preload="metadata" src="{(target/browser["delivery"]).relative_to(root).as_posix()}"></video>'
                video_html+=f'<p>Camera disabled to navigation. The inset preserves actual diagnostic RGB: {camera["samples_with_noncover_pixels"]}/{camera["rendered_samples"]} rendered diagnostic samples include pixels outside the cover geometry. Cover geometry can be intersected during collisions; these pixels are counted and shown.</p>'
            except Exception as exc:report['media_errors'].append({'family':f,'error':str(exc)})
        page_jobs.append((video_dir/'index.html',page(f+' executed example',f'<h1>{f}: recorded trial and synchronized yellow body contact</h1><p>{ratio(group)} completed tasks. Yellow shows all physical contacts >=1N, including areas hidden from the controller in distal-only controls.</p>'+video_html.replace('src="example_videos/','src="../../example_videos/'))))
        video_cards.append(f'<section><h2><a href="{f}/index.html">{f}: {html.escape(NAMES[f])}</a></h2>'+video_html.replace('src="example_videos/','src="')+'</section>')
        info=group['whole_body_information'];failure='<p class="warning">No task completed. These are failed-attempt contact maps, not demonstrated navigation or optimized placement.</p>' if group['attempts'] and group.get('successes')==0 else ''
        motion='; '.join(group.get('executed_motion_descriptions',[]))
        card=f'<section><h2>{f}: {html.escape(NAMES[f])}</h2><p><strong>Executed motion:</strong> {html.escape(motion or "No current qualified execution")}</p><p>Whole-body {ratio(group)} goals; distal-only {ratio(groups["distal_only"][f])}.</p>'+failure
        strata=group['outcome_strata'];s=strata['completed'];u=strata['failed']
        card+=f'<p>Broad-body task-contact trials: {info.get("broad_body_contact_trials","N/A")}; broad-body source-attributed decisions: {info.get("broad_body_attributed_decisions","N/A")}. Broad-body contact lasted {s["broad_body_contact_duration_s"]:.1f}s across {s["attempts"]} completed trials and {u["broad_body_contact_duration_s"]:.1f}s across {u["attempts"]} failed trials. A frequent contact is not automatically useful.</p><img src="{group["surface_images"]}/body_surface_contact_heatmap.png"><p><a href="body_surface_heatmaps/{f}/index.html">Every body-part image, including chest, back and sole views</a></p><img src="{group["surface_images"]}/specific_body_parts_heatmap.png">'+video_html+learned_html+'</section>'
        cards.append(card)
    # Current W03 links explicitly identify the prior failed experiment.
    if report['media_errors'] or len(report['videos']) != len(FAMILIES):
        write(folder/'report.json',report)
        write(root/'last_refresh_attempt.json',{'revision':revision,'status':'media_withheld','media_errors':report['media_errors'],'current_aliases_changed':False})
        raise ValueError('Actual example video verification failed; publication withheld')
    stairs=root/'example_videos/W03';stairs.mkdir(parents=True,exist_ok=True)
    page_jobs.append((stairs/'index.html',page('W03 historical context','<h1>W03: no new stair executions in this revision</h1><p>The previous open-sided stair controller completed 0/100 attempts in either condition. Its video is failed-ascent evidence and is not pooled here.</p><p><a href="../../../tactile_navigation_uncertain/example_videos/W03/index.html">Historical failed stair example</a></p>')))
    video_cards.append('<section><h2><a href="W03/index.html">W03: historical failed stair attempt</a></h2><p>No current whole-body stair result.</p></section>')
    page_jobs.append((root/'example_videos/index.html',page('Whole-body tactile videos','<h1>Executed examples and synchronized body contact</h1>'+''.join(video_cards))))
    from .scene_overviews import render_catalog
    report['scene_catalog']=render_catalog(root,selected['whole_body'],revision,render_images=scene_images,publish=False)
    report['cohorts']={key:{'attempts':len(rows),'profile':profile(rows[0]['metrics']),'mode':rows[0]['metrics']['strategy'],'cohort':rows[0]['metrics']['cohort'],'campaign':rows[0]['campaign']} for key,rows in cohorts.items()}
    complete=all(groups[m][f]['attempts']==100 for m in MODES for f in FAMILIES) and len(paired['pairs'])==600
    stress_complete=all(stress_groups[m]['W01']['attempts']==100 for m in MODES) and len(stress_pairs['pairs'])==100
    report['matrix_complete']=complete;report['drift_matrix_complete']=stress_complete
    regional_findings=None;findings_path=root/'qualification/low_body_contact_findings.json'
    if findings_path.exists():
        candidate=read(findings_path);campaign=(root/Path(candidate.get('campaign',''))).resolve()
        aligned=candidate.get('status')=='complete' and all(Path(r['run']).parent.resolve()==campaign for f in ('C01','C02','C03') for r in selected['whole_body'][f])
        if aligned:
            for f in ('C01','C02','C03'):
                values=candidate['families'][f];g=groups['whole_body'][f]
                aligned &= values['all']['attempts']==g['attempts'] and values['completed']['attempts']==g['successes']
                for region_name in ('chest','back'):
                    expected=g['region_contact_robot_step_percent']['environment'].get(region_name,0.)
                    aligned &= abs(values['all']['regions'][region_name]['pooled_robot_step_percent']-expected)<1e-10
        if aligned:
            regional_findings=candidate;shutil.copy2(findings_path,folder/'low_body_contact_findings.json')
            report['low_body_placement_interpretation']={'source':(folder/'low_body_contact_findings.json').relative_to(root).as_posix(),
                'sha256':sha(folder/'low_body_contact_findings.json'),'matches_current_campaign_counts_and_regional_rates':True}
        else:report['low_body_placement_interpretation']={'status':'previous_findings_not_current','scope':'Do not display findings from a different or unmatched campaign'}
    from .supplemental_examples import for_report as find_supplemental_examples
    report['supplemental_body_cue_examples']=find_supplemental_examples(root,selections)
    probe_summary=None;probe_source=root/'runs/walking_physical_probe_summary.json'
    if probe_source.exists():
        candidate=read(probe_source);walking_campaigns={r['campaign'] for f in ('W01','W02','W04') for r in selected['whole_body'][f]}
        if len(walking_campaigns)==1 and next(iter(walking_campaigns)) in candidate.get('campaigns',{}):
            probe_summary=candidate['campaigns'][next(iter(walking_campaigns))]['whole_body']
            shutil.copy2(probe_source,folder/'walking_physical_probe_summary.json')
            report['physical_probe_interpretation']={'source':(folder/'walking_physical_probe_summary.json').relative_to(root).as_posix(),
                'sha256':sha(folder/'walking_physical_probe_summary.json'),'matches_current_walking_campaign':True}
    write(folder/'report.json',report)
    rows=''.join(f'<tr><td>{f}: {html.escape(NAMES[f])}</td><td>{ratio(groups["whole_body"][f])}</td><td>{ratio(groups["distal_only"][f])}</td><td>{groups["whole_body"][f]["whole_body_information"].get("broad_body_contact_trials","N/A")}</td><td>{paired["outcome_pairs_by_family"][f]["whole_body_only_completed"]} / {paired["outcome_pairs_by_family"][f]["distal_only_completed"]}</td></tr>' for f in FAMILIES)
    body='<h1>Whole-body tactile navigation and candidate sensor surfaces</h1><p>The robot receives a shared coarse map and estimates its motion. Whole-body skin supplies torso, shoulder, upper-arm, thigh and other cues; the matched control permits only hand/wrist/ankle/foot navigation skin. Common stance odometry and balance sensing remain in both.</p><p><a href="scene_overviews/index.html">Actual scenes and shared prior</a> | <a href="example_videos/index.html">Executed videos</a> | <a href="research/index.html">Research and design</a> | <a href="README.txt">Files and rerun instructions</a></p>'
    body+=f'<p><strong>{len(current)} current nominal attempts; {len(paired["pairs"])} validated pairs.</strong> Six families x ten variants x ten prespecified seeds 101-110 x two modes. All failures and zero-contact trials are retained. W03 is historical only.</p><table><tr><th>Task</th><th>Whole-body goals</th><th>Distal-only goals</th><th>Broad-body contact trials</th><th>Pairs completed only by whole / only by distal</th></tr>'+rows+'</table>'
    if regional_findings:
        details=regional_findings['families'];chest1=details['C01']['all']['regions']['chest'];back3=details['C03']['all']['regions']['back'];chest3=details['C03']['completed']['regions']['chest']
        whole_goals=sum(groups['whole_body'][f]['successes'] for f in ('C01','C02','C03'));distal_goals=sum(groups['distal_only'][f]['successes'] for f in ('C01','C02','C03'))
        total=sum(groups['whole_body'][f]['attempts'] for f in ('C01','C02','C03'))
        gain=' There was no pooled completion gain.' if whole_goals<=distal_goals else ''
        body+=f'<section><h2>Which hotspots helped, and which reflected failed clearance?</h2><p>Crawling/crouching completed {whole_goals}/{total} trials with whole-body navigation skin and {distal_goals}/{total} with distal-only skin.{gain}</p><ul><li>C01 chest contact occurred in {chest1["contact_trials"]}/{details["C01"]["all"]["attempts"]} trials; {100*chest1["fraction_of_contact_steps_from_failed_trials"]:.1f}% of chest-contact steps came from failed trials.</li><li>C03 chest contact appeared in {chest3["contact_trials"]}/{details["C03"]["completed"]["attempts"]} completed trials; {chest3["route_or_posture_decision_trials"]} completed trials contained a chest-attributed route/posture decision.</li><li>C03 back contact occurred in {back3["contact_trials"]}/{details["C03"]["all"]["attempts"]} trials; {100*back3["fraction_of_contact_steps_from_failed_trials"]:.1f}% of back-contact steps came from failures.</li></ul><p>A hot region can indicate failed clearance. These observations support candidate regions for a later masking experiment; source attribution does not isolate one patch\'s causal value. <a href="{report["low_body_placement_interpretation"]["source"]}">Outcome-stratified regional analysis and recorded examples</a>.</p></section>'
        supplemental=report['supplemental_body_cue_examples']
        if supplemental and supplemental['status']=='current':
            body+=f'<p><a href="{supplemental["page"]}">Supplemental successful chest/back cue videos with jump-to-cue controls</a>. These deliberately selected successful cases illustrate recorded reactions; the main examples and all-trial totals are unchanged, and the clips do not prove typical benefit.</p>'
    if probe_summary:
        body+=f'<section><h2>Walking used broader-body contact</h2><p>Across the nominal whole-body walking trials, {probe_summary["contact_terminated"]} bounded probes ended on tactile contact; {probe_summary["contact_termination_regions"].get("shoulder",0)} were shoulder-cued. These are event counts, not trial counts. Offline recorded motion verified physical lateral probing. Results depend on the compact-arm controller and these scene fixtures. <a href="{report["physical_probe_interpretation"]["source"]}">Probe motion and source-region audit</a>.</p></section>'
    body+=f'<img src="{comparison.relative_to(root).as_posix()}"><img src="{active.relative_to(root).as_posix()}"><p><a href="{(folder/"current_trial_metrics.csv").relative_to(root).as_posix()}">Nominal trial CSV</a> | <a href="{(folder/"paired_trials.csv").relative_to(root).as_posix()}">Matched pairs</a> | <a href="{(folder/"raw_support_rates.csv").relative_to(root).as_posix()}">Original support classification</a></p>'
    body+='<section><h2>Navigation uncertainty sensitivity: W01 only</h2><p>Prespecified synthetic heading bias / random walk and odometry scale / lateral drift are applied only to navigation increments. The learned balance controller receives its original IMU. These are engineering sensitivity values, not calibrated G1 sensor errors. Results remain separate from nominal maps. More exposure alone does not establish better sensing.</p><table><tr><th>Condition</th><th>Profile</th><th>Completion</th><th>Broad-body contact trials</th><th>Broad-body contact time</th></tr>'
    for m in MODES:
        for name,g in (('Nominal',groups[m]['W01']),('Drift',stress_groups[m]['W01'])):
            info=g['whole_body_information']
            body+=f'<tr><td>{LABELS[m]}</td><td>{name}</td><td>{ratio(g)}</td><td>{info["broad_body_contact_trials"]}/{g["attempts"]}</td><td>{info["broad_body_contact_time_percent"]:.3f}% of recorded time</td></tr>'
    body+=f'</table><p><a href="{(folder/"drift_trial_metrics.csv").relative_to(root).as_posix()}">Drift trial CSV</a> | <a href="{(folder/"drift_paired_trials.csv").relative_to(root).as_posix()}">Drift matched pairs</a></p></section>'
    body+=''.join(cards)+'<section><h2>W03 stairs: historical failed attempts</h2><p>No new stair controller is qualified here. <a href="example_videos/W03/index.html">Previous failed-ascent video and scope</a>. Its rates are not mixed with current whole-body experiments.</p></section>'
    body+='<p>Maps show measured frequency and candidate surface regions. Broad-body floor loading, including head/chest contact during failed or low-posture motion, remains visible in the task/body exposure panel. It need not reveal an unknown obstacle; the coarse obstacle-observation metric excludes flat ground. Counterpart exposure and success/failure strata are exported separately.</p><p>Contacts occur on the model collision surfaces; displaying them over visual G1 meshes does not establish exact real shoulder-cap placement. The whole-body/distal comparison tests the complete sensing/controller bundle. It does not prove which individual sensor patch is optimal; that needs a later part/patch masking experiment, actual shell CAD, sensor area and physical mounting constraints. Body-cell bins are not equal-area skin patches. <a href="research/ANATOMICAL_FRAME_REVIEW.json">Anatomical frame verification</a>.</p>'
    page_jobs.append((root/'index.html',page('Whole-body tactile study',body)))
    (folder/'index.html').write_text(page('Whole-body tactile study',body).replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../../">',1),encoding='utf-8')
    if not rejected and not report['media_errors']:
        for source,name in ((active,'latest_contact_rates.png'),(control,'latest_distal_contact_rates.png'),(comparison,'latest_tactile_comparison.png')):alias_jobs.append((source,figures/name,False))
    # All immutable media and native evidence have passed before any current
    # alias is changed. The final refresh_state is the publication marker.
    from .scene_overviews import publish_catalog
    publish_catalog(root,revision)
    for source,destination,hardlink in alias_jobs:_copy_alias(source,destination,hardlink=hardlink)
    for destination,value in json_jobs:write(destination,value)
    for destination,value in page_jobs:destination.write_text(value,encoding='utf-8')
    write(root/'latest_results.json',{'revision':revision,'families':latest_families})
    state={'revision':revision,'status':'complete' if complete and stress_complete and not rejected and not report['media_errors'] and not withheld and not stress_withheld else 'preliminary_or_withheld',
        'report':(folder/'report.json').relative_to(root).as_posix(),'report_sha256':sha(folder/'report.json'),'nominal_attempts':len(current),'nominal_pairs':len(paired['pairs']),
        'drift_attempts':len(stress_rows),'drift_pairs':len(stress_pairs['pairs']),'matrix_complete':complete,'drift_matrix_complete':stress_complete,
        'current_families':list(FAMILIES),'historical_only_families':['W03'],'rejected_runs':rejected,'in_progress_runs':incomplete,'media_errors':report['media_errors'],'withheld_campaigns':withheld+stress_withheld}
    write(root/'refresh_state.json',state);print(json.dumps(state),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);parser.add_argument('--videos',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--fps',type=float,default=20);parser.add_argument('--scene-images',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--audit-only',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.audit_only:
        if not warm_caches(args.root,args.workers)['passed']:raise SystemExit(1)
    else:refresh(args.root,videos=args.videos,fps=args.fps,scene_images=args.scene_images)
