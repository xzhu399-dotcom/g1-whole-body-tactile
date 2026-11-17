"""Refresh the new study from audited native trials, never from scene previews.

Rates are sampled robot-time occupancy at >=1 N, with a 20 ms sampling limit.
Support, exploratory/environment contact and cohorts remain separate. A body
part means either side touching; side-specific rates are also exported.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import textwrap
import time
import uuid

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..realistic import _font
from ..sim import collision_inventory
from ..surface_plots import ATLAS_PARTS
from .scenes import FAMILIES, build_scene
from .media import sha, render

PARTS = tuple(p for p, _ in ATLAS_PARTS)
LABELS = dict(ATLAS_PARTS)
ROLES = ('environment', 'support', 'all')
FORCE_THRESHOLD = 1.
CELL_PITCH = .01
_MODEL_METADATA = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _metadata(run, digest):
    stat=(run/'model.mjb').stat()
    cache_key=(digest,stat.st_ino,stat.st_size,stat.st_mtime_ns)
    if cache_key not in _MODEL_METADATA:
        model = mujoco.MjModel.from_binary_path(str(run/'model.mjb'))
        _MODEL_METADATA[cache_key] = {
            'regions': {r['geom_id']: r for r in collision_inventory(model) if r['collision_enabled']},
            'nq': model.nq, 'nv': model.nv,
            'counterpart_roles': {i:('support' if model.geom(i).name.startswith('scene__support__') else
                'flat_ground' if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle') for i in range(model.ngeom)},
            'model_sha256_verified': sha(run/'model.mjb') == digest,
        }
    result = _MODEL_METADATA[cache_key]
    if not result['model_sha256_verified']:
        raise ValueError('Saved model digest differs from execution metadata')
    return result


def summarize_run(run):
    """Require a complete native-to-surface bijection, including empty frames."""
    run = Path(run)
    metrics = read_json(run/'metrics.json')
    audit = read_json(run/'audit.json')
    if audit.get('status') != 'passed':
        raise ValueError('Native coordinate audit did not pass')
    meta = _metadata(run, metrics['model_sha256'])
    regions = meta['regions']
    sensor_contract=read_json(run/'sensor_contract.json') if (run/'sensor_contract.json').is_file() else {}
    support_classifier=sensor_contract.get('support_classifier','feet_upward_reaction')
    with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
        ts, steps = trace['time_s'].copy(), trace['physics_step'].copy()
        if trace['qpos'].shape != (len(ts), meta['nq']) or trace['qvel'].shape != (len(ts), meta['nv']):
            raise ValueError('Saved state dimensions do not match model')
    if len(ts) < 2 or np.any(np.diff(ts) <= 0) or not np.isfinite(ts).all():
        raise ValueError('Sample/terminal times are not strictly increasing and finite')
    weights = np.diff(ts)
    if np.max(weights) > .020001:
        raise ValueError('Missing state samples: interval exceeds declared 50 Hz contact sampling')
    with gzip.open(run/'native_contacts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        frames = [json.loads(line) for line in stream if line.strip()]
    if len(frames) != len(ts)-1 or len(frames) != metrics['sampled_frames']:
        raise ValueError('Native empty/nonempty frames do not cover every state interval')
    expected = {}
    for i, frame in enumerate(frames):
        if int(frame['step']) != int(steps[i]) or abs(frame['time_s']-ts[i]) > 1e-8:
            raise ValueError('Native frame timestamp does not align to saved state')
        for contact in frame['contacts']:
            _, a, b, distance, _, point, _, force = contact
            if (a in regions) == (b in regions) or distance > 0 or force[0] <= 0:
                continue
            expected[(int(frame['step']), int(contact[0]))] = contact
    seen = set(); by_step = defaultdict(list);step_times={int(step):float(t) for step,t in zip(steps[:-1],ts[:-1])}
    with gzip.open(run/'sensor_surface_contacts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line); key = (int(row['step']), int(row['contact_index']))
            if key not in expected or key in seen:
                raise ValueError('Duplicate or unexpected robot/environment surface contact')
            seen.add(key); native = expected[key]; region = regions[row['geom_id']]
            if abs(float(row['time_s'])-step_times[key[0]])>1e-8:
                raise ValueError('Surface timestamp does not match the native sample')
            if row['geom_id'] not in native[1:3] or row['body_part'] != region['body_part'] or row['side'] != region['side']:
                raise ValueError('Surface row identity does not match native model classification')
            point=row['point_world_m']
            if abs(row['normal_force_n']-native[7][0]) > 1e-8 or len(point)!=3 or any(not math.isfinite(x) or abs(x-y)>1e-9 for x,y in zip(point,native[5])):
                raise ValueError('Surface force/point does not match native contact')
            other=native[2] if native[1]==row['geom_id'] else native[1]
            counterpart=meta['counterpart_roles'][other]
            if row.get('counterpart_role',counterpart)!=counterpart:
                raise ValueError('Counterpart role does not match recorded model geometry')
            row['counterpart_role']=counterpart
            if row['normal_force_n'] >= FORCE_THRESHOLD:
                by_step[key[0]].append(row)
    if seen != set(expected):
        raise ValueError('Some native robot/environment contacts have no surface record')
    occupancy = defaultdict(float); counterpart_occupancy=defaultdict(float);event_count = defaultdict(int); last_touch = {}
    cells = {}; contacts_while_touching = defaultdict(list)
    for i, frame in enumerate(frames):
        rows = by_step[int(frame['step'])]; dt = float(weights[i]); t = float(ts[i])
        present = set(); present_counterparts=set();touched_cells = {}
        for row in rows:
            role = 'support' if row['is_support'] else 'environment'
            for category in (role, 'all'):
                for side in (row['side'], 'either'):
                    present.add((row['body_part'], side, category))
                    present_counterparts.add((row['body_part'],side,category,row['counterpart_role']))
            cell = tuple(math.floor(float(x)/CELL_PITCH) for x in row['point_body_local_m'])
            key = (row['body_name'], row['body_part'], row['side'], role, row['counterpart_role'], *cell)
            touched_cells[key] = row
        for key in present:
            occupancy[key] += dt
            if key not in last_touch or t-last_touch[key] > .060001:
                event_count[key] += 1
            last_touch[key] = t
        for key in present_counterparts:counterpart_occupancy[key]+=dt
        for key, row in touched_cells.items():
            if key not in cells:
                cells[key] = {'body_name': row['body_name'], 'geom_name': row['geom_name'],
                    'body_part': row['body_part'], 'side': row['side'], 'role': key[3], 'counterpart_role':key[4],
                    'cell_index': [int(v) for v in key[5:]], 'point_body_local_m': row['point_body_local_m'],
                    'occupied_s': 0., 'sampled_touch_events': 0, 'last_time': None, 'peak_normal_force_n': 0.}
            c = cells[key]; c['occupied_s'] += dt
            if c['last_time'] is None or t-c['last_time'] > .060001:
                c['sampled_touch_events'] += 1
            c['last_time'] = t; c['peak_normal_force_n'] = max(c['peak_normal_force_n'], row['normal_force_n'])
    for cell in cells.values():
        cell.pop('last_time')
    duration = float(weights.sum())
    if abs(duration-metrics['simulated_duration_s']) > 1e-7:
        raise ValueError('Metrics duration differs from logged interval denominator')
    return {'run': str(run.resolve()), 'metrics': metrics, 'duration_s': duration,
        'sampled_frames': len(frames), 'occupancy': dict(occupancy), 'events': dict(event_count),
        'counterpart_occupancy':dict(counterpart_occupancy),'support_classifier':support_classifier,
        'executed_scope':read_json(run/'executed_scope.json') if (run/'executed_scope.json').is_file() else {},
        'task_evidence':read_json(run/'task_evidence.json') if (run/'task_evidence.json').is_file() else {},
        'cells': list(cells.values()), 'audit': {'native_surface_bijection': True, 'expected_surface_rows': len(expected),
            'empty_native_frames': sum(not f['contacts'] for f in frames), 'coordinate_audit': audit},
        'source_sha256': {p.name: sha(p) for p in (run/'metrics.json', run/'audit.json', run/'trajectory.npz',
            run/'native_contacts.jsonl.gz', run/'sensor_surface_contacts.jsonl.gz')},
    }


def summarize_cached(root, run):
    """Reuse immutable audited summaries only when every raw source hash matches."""
    run=Path(run);cache=Path(root)/'analysis_cache';cache.mkdir(parents=True,exist_ok=True)
    def normalized(value):
        if isinstance(value,type(summarize_run.__code__)):
            return {'code':value.co_code.hex(),'constants':[normalized(v) for v in value.co_consts],
                'names':value.co_names,'variables':value.co_varnames,'free':value.co_freevars,'cells':value.co_cellvars,
                'flags':value.co_flags,'arguments':[value.co_argcount,value.co_posonlyargcount,value.co_kwonlyargcount],
                'exceptions':value.co_exceptiontable.hex()}
        if isinstance(value,tuple):return ['tuple',[normalized(v) for v in value]]
        if isinstance(value,frozenset):return ['frozenset',sorted(normalized(v) for v in value)]
        if isinstance(value,bytes):return ['bytes',value.hex()]
        return value
    core_version=hashlib.sha256(json.dumps({'summary':normalized(summarize_run.__code__),'model':normalized(_metadata.__code__),
        'threshold':FORCE_THRESHOLD,'cell_pitch':CELL_PITCH},sort_keys=True).encode()).hexdigest()
    mapping_source=sha(Path(collision_inventory.__code__.co_filename))
    version=hashlib.sha256((core_version+mapping_source).encode()).hexdigest()
    files=[run/name for name in ('metrics.json','audit.json','trajectory.npz','native_contacts.jsonl.gz',
        'sensor_surface_contacts.jsonl.gz','sensor_contract.json','executed_scope.json','task_evidence.json') if (run/name).is_file()]
    hashes={p.name:sha(p) for p in files}
    identifier=hashlib.sha256((str(run.resolve())+version).encode()).hexdigest()[:24]
    path=cache/(identifier+'.json')
    # Migrate the one pre-fingerprint cache produced and audited in this study.
    # Its summary semantics are identical; marshal's interned-string/line metadata
    # made its code digest process-dependent. No unknown old version is accepted.
    compatible_versions=(version,)
    if (core_version=='c4b96c81ee8193efb7951b0f16fc91dfcd97762bb6b6c5ac49e10348093135ed' and
            mapping_source=='257ae7650ce4266049dda9751a00f494ec244af03c5debaccfd1d0d36a2f19d3'):
        compatible_versions+=(core_version,'096956546426f5c68e0bdce3dcefed3841f557e921950e66d0f7bd14be4beedf')
    for candidate_version in compatible_versions:
        candidate=cache/(hashlib.sha256((str(run.resolve())+candidate_version).encode()).hexdigest()[:24]+'.json')
        if not candidate.is_file():continue
        saved=read_json(candidate)
        if saved.get('source_sha256')==hashes and saved.get('summary_code_sha256')==candidate_version:
            if candidate_version!=version:
                saved['summary_code_sha256']=version;saved['migrated_from_summary_code_sha256']=candidate_version
                write_json(path,saved)
            result=saved['summary'];_metadata(run,result['metrics']['model_sha256'])
            result['source_sha256']=hashes
            for key in ('occupancy','events','counterpart_occupancy'):
                result[key]={tuple(k):v for k,v in result[key]}
            return result
    result=summarize_run(run)
    if hashes!={p.name:sha(p) for p in files}:raise ValueError('Source changed during analysis; retry after run finalization')
    result['source_sha256']=hashes
    encoded=dict(result)
    for key in ('occupancy','events','counterpart_occupancy'):encoded[key]=[[list(k),v] for k,v in result[key].items()]
    write_json(path,{'source_sha256':hashes,'summary_code_sha256':version,'summary':encoded})
    return result


def aggregate(runs, family):
    selected = [r for r in runs if r['metrics']['family_id'] == family]
    if not selected:
        return {'family_id': family, 'status': 'not_executed', 'attempts': 0, 'duration_s': None,
                'rates': [], 'cells': [], 'variant_attempts': {str(v): 0 for v in range(1, 11)}}
    duration = sum(r['duration_s'] for r in selected)
    variants = {str(v): sum(r['metrics']['variant'] == v for r in selected) for v in range(1, 11)}
    rates = []
    for part in PARTS:
        sides = ('none', 'either') if part in ('head', 'torso', 'pelvis') else ('left', 'right', 'either')
        for side in sides:
            for role in ROLES:
                key = (part, side, role)
                occupied = sum(r['occupancy'].get(key, 0.) for r in selected)
                rates.append({'body_part': part, 'side': side, 'role': role,
                    'occupied_s': occupied, 'sampled_time_percent': 100*occupied/duration,
                    'touch_events': sum(r['events'].get(key, 0) for r in selected),
                    'episode_mean_percent': float(np.mean([100*r['occupancy'].get(key, 0.)/r['duration_s'] for r in selected]))})
    combined = {}
    for run in selected:
        for cell in run['cells']:
            key = (cell['body_name'], cell['body_part'],cell['side'],cell['role'],cell.get('counterpart_role','unknown'),*cell['cell_index'])
            if key not in combined:
                combined[key] = dict(cell, occupied_s=0., sampled_touch_events=0, peak_normal_force_n=0., touching_attempts=0)
            c = combined[key]; c['occupied_s'] += cell['occupied_s']; c['sampled_touch_events'] += cell['sampled_touch_events']
            c['touching_attempts'] += 1; c['peak_normal_force_n'] = max(c['peak_normal_force_n'], cell['peak_normal_force_n'])
    for c in combined.values():
        c['sampled_time_percent'] = 100*c['occupied_s']/duration
    variant_rates=[]
    for v in range(1,11):
        subset=[r for r in selected if r['metrics']['variant']==v];total=sum(r['duration_s'] for r in subset)
        variant_rates.append({'variant':v,'attempts':len(subset),'successes':sum(r['metrics']['success'] for r in subset),
            'duration_s':total if subset else None,'rates':[
                {'body_part':part,'role':role,'sampled_time_percent':100*sum(r['occupancy'].get((part,'either',role),0.) for r in subset)/total if subset else None}
                for part in PARTS for role in ROLES]})
    counterpart_rates=[{'body_part':part,'role':role,'counterpart_role':counterpart,
        'sampled_time_percent':100*sum(r['counterpart_occupancy'].get((part,'either',role,counterpart),0.) for r in selected)/duration}
        for part in PARTS for role in ('environment','support') for counterpart in ('flat_ground','support','obstacle')]
    def mean_metric(name):
        values=[r['metrics'][name] for r in selected if r['metrics'].get(name) is not None]
        return float(np.mean(values)) if values else None
    successful=[r['duration_s'] for r in selected if r['metrics']['success']]
    return {'family_id': family, 'status': 'complete_matrix' if min(variants.values()) >= 10 else 'preliminary',
        'attempts': len(selected), 'successes': sum(bool(r['metrics']['success']) for r in selected),
        'duration_s': duration, 'sampled_frames': sum(r['sampled_frames'] for r in selected),
        'variant_attempts': variants, 'rates': rates, 'cells': list(combined.values()),
        'termination_reasons': {reason: sum(r['metrics']['termination_reason'] == reason for r in selected)
            for reason in sorted({r['metrics']['termination_reason'] for r in selected})},
        'source_runs': [r['run'] for r in selected],
        'variant_rates':variant_rates,'counterpart_rates':counterpart_rates,
        'support_classifiers':sorted({r['support_classifier'] for r in selected}),
        'executed_motion_descriptions':(['Four-limb supported crawl with prior- and touch-triggered limb tuck; causal tactile benefit not established'] if family=='C03' and all(r['metrics'].get('protocol_source_hashes',{}).get('controllers/low_tasks.py')=='54bcfe71a042c7a78f3d7218b1e8e276797f74883151d91a592e926e92f28b6e' for r in selected) else sorted({r['metrics'].get('feet','Learned walking gait')+' Arms: '+r['metrics'].get('arms','See controller record') for r in selected}) if family=='W03' else sorted({r['executed_scope'].get('actual_motion',r['metrics'].get('executed_motion',r['metrics'].get('arms','See exact controller record'))) for r in selected})),
        'task_scopes':sorted({r['metrics'].get('task_scope',r['metrics'].get('executed_scope','Original family goal; task-specific completion predicates apply')) for r in selected}),
        'execution_scope_records':[{'run':r['run'],'scope':r['executed_scope'],'task_evidence':r['task_evidence']} for r in selected],
        'requested_motion_scope_complete':not any(r['metrics'].get('standing_transition_demonstrated') is False or r['executed_scope'].get('upright_transition_demonstrated') is False for r in selected),
        'uses_prior_elevation_prediction':any(r['metrics'].get('prior_elevation_prediction_input',False) for r in selected),
        'performance':{'all_attempt_mean_observed_duration_s':float(np.mean([r['duration_s'] for r in selected])),
            'successful_scope_median_completion_s':float(np.median(successful)) if successful else None,
            'all_attempt_mean_path_length_m':mean_metric('path_length_m'),
            'all_attempt_mean_xy_pose_rmse_m':mean_metric('xy_pose_rmse_m'),
            'all_attempt_mean_yaw_pose_rmse_deg':mean_metric('yaw_pose_rmse_deg'),
            'all_attempt_mean_peak_sampled_contact_force_n':mean_metric('maximum_sampled_normal_force_n')},
    }


def protocol_identity(run):
    """Separate changed sensor/controller/geometry code, even in one folder."""
    run=Path(run); snapshot=run/'source_snapshot'
    metrics=read_json(run/'metrics.json')
    truth=read_json(run/'evaluator_truth.json') if (run/'evaluator_truth.json').is_file() else {}
    physics=int(truth.get('physics_revision',1))
    if metrics.get('protocol_sha256'):
        return {'physics_revision':physics,'sha256':metrics['protocol_sha256'],
                'source_hashes':metrics.get('protocol_source_hashes',metrics.get('source_sha256',{})),'identity_source':'execution-declared used sources'}
    paths=[snapshot/name for name in ('run.py','scenes.py','sensors.py','navigation.py','localization.py',
        'controllers/__init__.py','controllers/duet.py','controllers/qualification.py')]
    if metrics['family_id'].startswith('C'):
        paths.extend(snapshot/name for name in ('controllers/low_tasks.py','controllers/crawl.py','controllers/homie.py'))
    elif metrics['family_id']=='W03':
        paths.extend(snapshot/name for name in ('stairs_run.py','controllers/unitree_lab.py'))
    evidence={p.relative_to(snapshot).as_posix():sha(p) for p in paths if p.is_file()}
    for name in ('controller.json','sensor_contract.json'):
        if (run/name).is_file():evidence[name]=sha(run/name)
    return {'physics_revision':physics,'sha256':hashlib.sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest(),
            'source_hashes':evidence}


def current_scene_catalog(root):
    """Link exact current XML/prior/truth and explicitly register old illustration reuse."""
    root=Path(root)
    candidates=sorted(p for p in root.glob('scene_revision_*') if (p/'scene_manifest.json').is_file())
    current=candidates[-1] if candidates else root
    manifest=read_json(current/'scene_manifest.json')
    old=read_json(root/'scene_manifest.json') if (root/'scene_manifest.json').is_file() else None
    old_lookup={row['scene_id']:row for row in old['scenes']} if old else {}
    entries=[];physics=set();rows=[]
    for row in manifest['scenes']:
        for kind,path in row['files'].items():
            if sha(current/path)!=row['sha256'][kind]:raise ValueError(f'Current scene artifact changed: {path}')
        truth=read_json(current/row['files']['truth']);physics.add(int(truth.get('physics_revision',1)))
        reuse=False
        if row['scene_id'] in old_lookup:
            previous=read_json(root/old_lookup[row['scene_id']]['files']['truth'])
            reuse=all(previous.get(k)==truth.get(k) for k in ('obstacles','start_pose','goal'))
        links={k:(current/v).relative_to(root).as_posix() for k,v in row['files'].items()}
        entries.append(dict(row,current_files=links,static_layout_image_reusable=reuse,
                            static_image=f"scene_overviews/{row['scene_id']}.png"))
        rows.append('<tr><td>'+row['scene_id']+'</td><td>'+''.join(f'<a href="{v}">{k.upper()}</a> &nbsp; ' for k,v in links.items())+f'</td><td><a href="scene_overviews/{row["scene_id"]}.png">Static scene image</a></td></tr>')
    if len(physics)!=1:raise ValueError('Current scene catalog contains multiple physics revisions')
    revision=next(iter(physics))
    result={'current_scene_directory':current.relative_to(root).as_posix(),'physics_revision':revision,
        'manifest_sha256':sha(current/'scene_manifest.json'),'scenes':entries,
        'static_image_contract':'The existing images illustrate identical visible layout/start/goal geometry, checked against current recipes. Their render predates the sole-mask revision; images are not dynamics or execution evidence.',
        'all_static_layouts_verified_unchanged':all(e['static_layout_image_reusable'] for e in entries),
        'historical_scene_directory':'scenes','historical_manifest':'scene_manifest.json'}
    write_json(root/'current_scene_registry.json',result)
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>Current scene recipes</title><style>body{max-width:1300px;margin:30px auto;font:17px/1.5 system-ui}td,th{padding:8px 20px;text-align:left}tr:nth-child(even){background:#edf3f6}</style><h1>Current scenes: physics revision '+str(revision)+'</h1><p>Native sole spheres support the robot on floor/treads; foot-shell skin detects obstacle contact. Old XMLs remain historical. <a href="current_scene_registry.json">Hashes and geometry correspondence</a></p><p>'+result['static_image_contract']+'</p><table><tr><th>Scene</th><th>Exact current sources</th><th>Layout illustration</th></tr>'+''.join(rows)+'</table></html>'
    (root/'scene_catalog.html').write_text(page,encoding='utf-8')
    return result


def choose_current(cohorts, physics_revision):
    """Latest valid protocol per family; never select by success or pool revisions."""
    chosen={}
    for family in FAMILIES:
        fid=family['id'];candidates=[]
        for key,runs in cohorts.items():
            selected=[r for r in runs if r['metrics']['family_id']==fid and
                      r['protocol']['physics_revision']==physics_revision and
                      r['metrics']['cohort'] in ('measured','development')]
            if selected:
                # Compare cohort timing, not outcome. A new failed revision is
                # current evidence; a former successful revision stays historical.
                priority=1 if selected[0]['metrics']['cohort']=='measured' else 0
                latest=max(r['completed_mtime_ns'] for r in selected)
                candidates.append(((latest,priority,key),key))
        chosen[fid]=max(candidates)[1] if candidates else None
    return chosen


def campaign_progress(root):
    root=Path(root);result=[]
    for path in sorted((root/'runs').glob('*/progress.json')):
        row=None
        for attempt in range(3):
            try:row=read_json(path);break
            except (json.JSONDecodeError,OSError):time.sleep(.03)
        if row is None:
            result.append({'campaign':path.parent.name,'file':path.relative_to(root).as_posix(),
                'completed':0,'planned':0,'complete':False,'execution_errors':[],'progress_update_in_flight':True})
            continue
        completed=int(row.get('completed_new',0))+int(row.get('completed_existing',0))
        result.append({'campaign':path.parent.name,'file':path.relative_to(root).as_posix(),
            'completed':completed,'planned':int(row.get('planned',0)),
            'complete':completed>=int(row.get('planned',0)) and not row.get('execution_errors'),
            'execution_errors':row.get('execution_errors',[])})
    return result


def live_progress_snapshot(root):
    root=Path(root);campaigns=campaign_progress(root);incomplete=[];aborted=[]
    for truth in (root/'runs').rglob('evaluator_truth.json'):
        folder=truth.parent
        if (folder/'audit.json').is_file():continue
        if (folder/'execution_error.json').is_file():aborted.append(str(folder))
        else:incomplete.append(str(folder))
    result={'generated_utc':datetime.now(timezone.utc).isoformat(),'campaigns':campaigns,
        'incomplete_unfinalized_folders':incomplete,'aborted_folders':aborted,
        'completed_refresh_is_not_completed_trial_matrix':True,
        'registered_campaigns_complete':bool(campaigns) and all(c['complete'] for c in campaigns)}
    write_json(root/'campaign_status.json',result)
    rows=''.join(f'<tr><td>{html.escape(c["campaign"])}</td><td>{c["completed"]} / {c["planned"]}</td><td>{"complete" if c["complete"] else "still incomplete"}</td></tr>' for c in campaigns)
    page='<!doctype html><html lang="en"><meta charset="utf-8"><style>body{font:17px/1.5 system-ui;color:#203b4d;background:#edf3f6}td,th{padding:5px 17px;text-align:left}</style><strong>Live campaign progress</strong><p>A completed report refresh does not mean the requested experiment matrix is complete.</p><table><tr><th>Campaign</th><th>Completed / planned</th><th>Status</th></tr>'+rows+'</table><p>Unfinalized folders: '+str(len(incomplete))+'. Aborted development folders are kept separately. <a href="campaign_status.json">Full status</a></p></html>'
    (root/'campaign_status.html').write_text(page,encoding='utf-8')
    return result


def warm_cache(root, watch_seconds=0):
    """Background-friendly audit/summary work; never publishes a partial report."""
    root=Path(root).resolve();started=time.monotonic();seen=set();count=0;errors=[]
    while True:
        found=False
        for metric in sorted((root/'runs').rglob('metrics.json')):
            if 'source_snapshot' in metric.parts or not (metric.parent/'audit.json').is_file():continue
            token=(str(metric),metric.stat().st_mtime_ns,(metric.parent/'audit.json').stat().st_mtime_ns)
            if token in seen:continue
            found=True;seen.add(token)
            try:summarize_cached(root,metric.parent);count+=1
            except Exception as error:errors.append({'run':str(metric.parent),'error':str(error)})
            if count%10==0:
                live_progress_snapshot(root)
                print(json.dumps({'cache_warmed':count,'errors':len(errors)}),flush=True)
        progress=campaign_progress(root)
        if not watch_seconds or time.monotonic()-started>=watch_seconds or (progress and all(row['complete'] for row in progress)):break
        if not found:time.sleep(2)
    result={'cached_runs':count,'errors':errors,'elapsed_s':time.monotonic()-started}
    write_json(root/'analysis_cache'/'last_warm_status.json',result);print(json.dumps(result),flush=True)
    return result


def publish_latest(root, report):
    """Replace only convenience aliases; keep source figures/videos immutable."""
    import os
    root=Path(root)
    def replace_copy(source,destination,hardlink=False):
        source,destination=Path(source),Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_name('.'+destination.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
        if hardlink:
            try:os.link(source,temporary)
            except OSError:shutil.copy2(source,temporary)
        else:shutil.copy2(source,temporary)
        # Replacing the alias directory entry never truncates an archived hardlink.
        temporary.replace(destination)
    latest={'revision':report['revision'],'current_rows':report['current']['selected_cohort_by_family'],
        'trial_matrix_complete':report['current']['trial_matrix_complete'],
        'requested_motion_scope_complete':report['current']['requested_motion_scope_complete'],
        'families':{}}
    gallery=[]
    replace_copy(root/report['current']['figure'],root/'contact_rate_images/latest_contact_rates.png')
    replace_copy(root/report['current']['attempt_matrix'],root/'contact_rate_images/latest_attempt_matrix.png')
    latest['contact_rate_image']='contact_rate_images/latest_contact_rates.png'
    latest['attempt_matrix']='contact_rate_images/latest_attempt_matrix.png'
    if report['current'].get('success_only_figure'):
        replace_copy(root/report['current']['success_only_figure'],root/'contact_rate_images/latest_success_only_contact_rates.png')
        latest['success_only_image']='contact_rate_images/latest_success_only_contact_rates.png'
    for family in FAMILIES:
        fid=family['id'];group=report['current']['groups'][fid];source=root/group['surface_images']
        destination=root/'body_surface_heatmaps'/fid
        aliases={'body_surface_contact_heatmap.png':'latest_body_surface_heatmap.png',
                 'specific_body_parts_heatmap.png':'latest_specific_body_parts.png',
                 'variant_contact_rates.png':'latest_variant_contact_rates.png',
                 'surface_cells.json':'latest_surface_cells.json','task_contact_roles.json':'latest_task_contact_roles.json',
                 'candidate_surface_cells.csv':'candidate_surface_cells.csv','candidate_surface_cells_notes.txt':'candidate_surface_cells_notes.txt'}
        aliases.update({f'part_{part}.png':f'latest_part_{part}.png' for part in PARTS})
        for old,new in aliases.items():replace_copy(source/old,destination/new)
        entry={'source_cohort':group['source_cohort'],'immutable_surface_directory':group['surface_images'],
            'surface_aliases':{k:(destination/v).relative_to(root).as_posix() for k,v in aliases.items()},
            'attempts':group['attempts'],'successes':group.get('successes',0),'executed_scope':group.get('task_scopes',[])}
        video_folder=root/'example_videos'/fid;video_folder.mkdir(parents=True,exist_ok=True)
        if fid in report['videos']:
            from .browser_video import ensure_browser_video
            video=report['videos'][fid];archive=root/video['folder'];delivery=ensure_browser_video(archive)
            video['browser_delivery']=delivery
            replace_copy(archive/delivery['delivery'],video_folder/'latest_trial.mp4',hardlink=True)
            entry['video']=dict(video,alias=f'example_videos/{fid}/latest_trial.mp4')
            relative=Path(os.path.relpath(archive,video_folder)).as_posix()
            poster=next(name for name in ('first_task_contact.png','first_non_support_contact.png','first_contact.png') if (archive/name).is_file())
            body=f'<p>Actual outcome: <strong>{html.escape(video["outcome"])}</strong>. {html.escape(video["selection"])}</p><video controls preload="metadata" poster="{relative}/{poster}" src="latest_trial.mp4"></video><p><a href="{relative}/media_qa.json">Coordinate/time/camera QA</a> | <a href="{relative}/browser_video_qa.json">Browser delivery QA</a> | <a href="{relative}/frame_contacts.csv">Synchronized frame evidence</a> | <a href="{relative}/contact_body.mp4">Immutable archived source video</a></p>'
        else:
            alias=video_folder/'latest_trial.mp4'
            if alias.exists():alias.unlink()  # Convenience alias only; immutable archive remains.
            body='<p>No current rendered example is published for this family. A static scene is not execution evidence.</p>'
        page=f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{fid} actual example</title><style>body{{max-width:1300px;margin:30px auto;padding:0 24px;font:18px/1.5 system-ui;color:#203b4d}}video{{width:100%}}</style><h1>{fid}: {html.escape(family["name"])}</h1><p>Source: {html.escape(str(group["source_cohort"]))}; {group.get("successes",0)} executed-scope goals / {group["attempts"]} attempts.</p><p>Executed scope: {html.escape("; ".join(group.get("task_scopes",[])))}</p>'+body+'</html>'
        (video_folder/'index.html').write_text(page,encoding='utf-8');write_json(video_folder/'latest.json',entry)
        latest['families'][fid]=entry
        gallery_block=f'<section><h2><a href="{fid}/index.html">{fid}: {html.escape(family["name"])}</a></h2><p>{group.get("successes",0)} executed-scope goals / {group["attempts"]} attempts. Source cohort: {html.escape(str(group["source_cohort"]))}</p><p>Executed scope: {html.escape("; ".join(group.get("task_scopes",[])))}</p>'
        if fid in report['videos']:
            gallery_block+=f'<p>Example outcome: {html.escape(report["videos"][fid]["outcome"])}</p><video controls preload="metadata" src="{fid}/latest_trial.mp4"></video><p><a href="{fid}/index.html">Outcome, selection method and coordinate/camera QA</a></p>'
        else:gallery_block+='<p>No current executed video is available.</p>'
        gallery.append(gallery_block+'</section>')
    gallery_page='<!doctype html><html lang="en"><meta charset="utf-8"><title>Current tactile-navigation example videos</title><style>body{max-width:1300px;margin:30px auto;padding:0 24px;font:18px/1.5 system-ui;color:#203b4d;background:#edf3f6}section{padding:20px;margin:20px 0;background:white}video{width:100%}</style><h1>Actual example videos: seven task families</h1><p>Observer motion and synchronized yellow contact marks on the articulated robot. The complete trial includes settling, failures are retained in the dataset, and illustrative example selection favors a successful executed-scope trial when one exists.</p>'+''.join(gallery)+'</html>'
    (root/'example_videos/index.html').write_text(gallery_page,encoding='utf-8')
    write_json(root/'latest_results.json',latest)
    return latest


def update_motion_overview(root, report):
    """Keep original static illustrations, with a separate measured-motion overlay."""
    root=Path(root);folder=root/'scene_overviews';cards=[];records=[]
    clarifications={
        'W03':'Executed: learned rough forward gait with tactile speed reduction and recentering. Arms follow the learned full-body controller. No deliberate reach-and-place foot sweep, hand sweep, or qualified backward withdrawal is claimed.',
        'C01':'Executed: prone entry, supported crawling beneath the car, and prone far-side motion. Standing-to-crawl and crawl-to-standing transitions are not demonstrated.',
        'C02':'Executed: bipedal crouch with physical waist fold (0.20 rad default; touch can raise this to 0.35 rad), withdrawal/reapproach, whole-body overhead clearance, and upright foot-only recovery. Both motion and evaluation changed from the historical C02 campaign.',
        'C03':'Executed: supported prone crawling with prior- and touch-triggered limb tuck. A measured hip-spread reduction is required at the constriction. Full bipedal crouching and standing transitions are not demonstrated.'}
    for family in FAMILIES:
        fid=family['id'];group=report['current']['groups'][fid]
        actual='; '.join(group.get('executed_motion_descriptions',[])) or 'No measured task motion.'
        scope='; '.join(group.get('task_scopes',[]));note=clarifications.get(fid,'')
        if fid=='W03' and 'Learned rough gait' not in actual:note=''
        if fid=='C02':note=' '.join(sorted({r['scope'].get('revision_reason','') for r in group.get('execution_scope_records',[])}))
        if fid in ('C01','C03') and group.get('requested_motion_scope_complete') is not False:
            note='Use the selected source cohort and executed scope above for current posture capability; original static illustrations remain design previews.'
        secondary=group.get('secondary_whole_body_exit')
        if secondary:
            note+=f' {group.get("successes",0)}/{group["attempts"]} meet the recorded primary predicate; {secondary["whole_collision_body_clear_among_primary_completed"]}/{secondary["attempts_checked"]} are additionally conservatively verified whole collision-body clear.'
        records.append({'family_id':fid,'planned_motion':family['motion'],'actual_motion':actual,'executed_scope':scope,
            'clarification':note,'source_cohort':group['source_cohort'],'attempts':group['attempts'],'successes':group.get('successes',0)})
        cards.append(f'<section><h2>{fid}: {html.escape(family["name"])}</h2><p><strong>Planned motion:</strong> {html.escape(family["motion"])}</p><p><strong>Actually measured motion:</strong> {html.escape(actual)}</p><p>{html.escape(note)}</p><p><strong>Executed scope:</strong> {html.escape(scope)}. {group.get("successes",0)}/{group["attempts"]} scope goals.</p><p><a href="../example_videos/{fid}/index.html">Actual executed example and selection method</a> | <a href="../body_surface_heatmaps/{fid}/latest_body_surface_heatmap.png">Measured contact heatmap</a></p><a href="{fid}-V01.png"><img src="{fid}-V01.png"></a><p><a href="{fid}_ten_variants.png">All ten static layouts</a></p></section>')
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>Scene layouts and executed motions</title><style>body{max-width:1480px;margin:30px auto;padding:0 20px;font:18px/1.5 system-ui;background:#edf3f6;color:#19394b}section{background:white;padding:20px;margin:22px 0}img{width:100%}</style><h1>Seven scene families: planned and measured motions</h1><p>Images are preserved static design previews, including posture illustrations and planned actions. Their text does not establish executed capability. The measured-motion text immediately above each image and the linked actual videos define what was run. Geometry is unchanged in the current sole-support physics revision.</p><p>Navigation receives a nominal prior map and uncertain pose, with no runtime world pose or camera images. Observer cutaways are for analysis only.</p>'+''.join(cards)+'</html>'
    (folder/'index.html').write_text(page,encoding='utf-8')
    write_json(folder/'executed_motion_overlay.json',{'revision':report['revision'],'static_images_unchanged':True,'families':records})


def rate_figure(groups, output, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(16.5, 10.5))
    for axis, role, title in zip(axes, ('environment', 'support'), ('Non-support contacts (includes obstacle touches and fall impacts)', 'Support contact (retained, separately summarized)')):
        values = np.full((len(FAMILIES), len(PARTS)), np.nan)
        for i, family in enumerate(FAMILIES):
            group = groups[family['id']]
            if group['attempts']:
                for j, part in enumerate(PARTS):
                    values[i, j] = next(row['sampled_time_percent'] for row in group['rates'] if row['body_part'] == part and row['side'] == 'either' and row['role'] == role)
        cmap = plt.colormaps['YlOrRd'].copy(); cmap.set_bad('#e1e7eb')
        rendered = axis.imshow(np.ma.masked_invalid(values), vmin=0, vmax=100, cmap=cmap, aspect='auto')
        axis.set_xticks(range(len(PARTS)), [p.replace('_', '\n') for p in PARTS], fontsize=10)
        axis.set_yticks(range(len(FAMILIES)), [f"{f['id']}  goals {groups[f['id']].get('successes',0)}/{groups[f['id']]['attempts']}" for f in FAMILIES])
        axis.set_title(title, loc='left', fontsize=15)
        for i in range(len(FAMILIES)):
            for j in range(len(PARTS)):
                value = values[i, j]
                axis.text(j, i, 'N/A' if np.isnan(value) else f'{value:.1f}', ha='center', va='center', fontsize=10,
                          color='white' if value > 65 else '#253c4b')
        fig.colorbar(rendered, ax=axis, label='% of recorded robot-time', fraction=.025)
    fig.suptitle('Whole-body tactile navigation\n'+textwrap.fill(label,width=110), fontsize=17, y=.99)
    prone=[fid for fid in ('C01','C03') if groups[fid].get('requested_motion_scope_complete') is False]
    scope_note='Goals use each family\'s recorded executed-scope predicate.'
    if 'C01' in prone:scope_note+=' C01: pelvis goal/checkpoints; whole-body exit is audited separately.'
    posture_note=('Current '+('/'.join(prone))+' crawl protocols start and end prone; standing transitions are not demonstrated.') if prone else 'Refer to the recorded executed scope for posture-transition and whole-body clearance criteria.'
    fig.text(.5, .018, 'Either side touching >=1 N; unique part per 20 ms sample, duration weighted. Failures and zero-contact attempts retained.\n'
             'N/A = no executed trials; 0.0 = measured zero after rounding. Support roles follow each task adapter, including crawl hand/forearm support.\n'
             '50 Hz samples can miss briefer impacts. Contact frequency is not proven navigation benefit or a mounting recommendation.\n'
             +scope_note+'\n'+posture_note, ha='center', fontsize=9.5)
    fig.tight_layout(rect=(.01, .115, .99, .91)); fig.savefig(output, dpi=140); plt.close(fig)


def variant_figure(group, output, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(15.5,10.5))
    rows=group.get('variant_rates',[])
    for axis,role in zip(axes,('environment','support')):
        matrix=np.full((10,len(PARTS)),np.nan)
        for row in rows:
            for j,part in enumerate(PARTS):
                value=next(r['sampled_time_percent'] for r in row['rates'] if r['body_part']==part and r['role']==role)
                if value is not None:matrix[row['variant']-1,j]=value
        cmap=plt.colormaps['YlOrRd'].copy();cmap.set_bad('#e2e9ed')
        plot=axis.imshow(np.ma.masked_invalid(matrix),aspect='auto',vmin=0,vmax=100,cmap=cmap)
        axis.set_xticks(range(len(PARTS)),[p.replace('_','\n') for p in PARTS],fontsize=9)
        axis.set_yticks(range(10),[f"V{v:02d} n={group['variant_attempts'][str(v)]}" for v in range(1,11)])
        axis.set_title(role.capitalize()+' contact by variant',loc='left')
        for i in range(10):
            for j in range(len(PARTS)):
                value=matrix[i,j];axis.text(j,i,'N/A' if np.isnan(value) else f'{value:.1f}',ha='center',va='center',fontsize=8,color='white' if value>65 else '#203b4d')
        fig.colorbar(plot,ax=axis,label='% of observed robot-time',fraction=.025)
    fig.suptitle(group['family_id']+' | '+label,fontsize=18)
    fig.text(.5,.018,'Each variant keeps failed and contact-free trials; either-side union, >=1N, 50Hz duration-weighted samples. N/A is missing execution.',ha='center',fontsize=10)
    fig.tight_layout(rect=(.01,.05,.99,.96));fig.savefig(output,dpi=130);plt.close(fig)


def attempt_matrix(groups, output):
    image=Image.new('RGB',(1550,720),'#f4f7f9');draw=ImageDraw.Draw(image)
    draw.text((25,18),'Current attempted-trial matrix | goal completions / attempts',font=_font(31,True),fill='#203b4d')
    draw.text((25,65),'Each cell needs at least 10 attempts. Counts include failures. Completion is for the explicitly stated executed scope.',font=_font(19),fill='#4e6574')
    for v in range(10):draw.text((215+v*130,115),f'V{v+1:02d}',font=_font(20,True),fill='#203b4d')
    for i,family in enumerate(FAMILIES):
        group=groups[family['id']];y=155+i*73
        draw.text((28,y+20),family['id'],font=_font(24,True),fill='#203b4d')
        lookup={r['variant']:r for r in group.get('variant_rates',[])}
        for v in range(1,11):
            row=lookup.get(v,{'attempts':0,'successes':0});n=row['attempts'];x=175+(v-1)*130
            color='#cce4d9' if n>=10 else '#f2dfb8' if n else '#e2e9ed'
            draw.rounded_rectangle((x,y,x+120,y+62),radius=7,fill=color)
            text='N/A' if not n else f"{row['successes']}/{n}"
            draw.text((x+29,y+18),text,font=_font(23,True),fill='#294558')
    image.save(output)


def _body_image(model, data, rows, azimuth, size=400, selected_geometry=None, maximum=1.):
    camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0, 0, .78]; camera.distance = 2.30; camera.elevation = -8; camera.azimuth = azimuth
    if selected_geometry:
        gids = sorted(selected_geometry)
        centers = data.geom_xpos[gids]; radius = model.geom_rbound[gids]
        lo = np.min(centers-radius[:, None], axis=0); hi = np.max(centers+radius[:, None], axis=0)
        camera.lookat[:] = (lo+hi)/2; camera.distance = max(.25, float(max(hi-lo))*2.5)
    options = mujoco.MjvOption(); options.geomgroup[:] = 0; options.geomgroup[2] = 1
    import matplotlib
    cmap = matplotlib.colormaps['YlOrRd']
    with mujoco.Renderer(model, height=size, width=size, max_geom=15000) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        scene = renderer.scene
        for geom in scene.geoms[:scene.ngeom]:
            if selected_geometry and geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid not in selected_geometry:
                geom.rgba[3] = 0; geom.transparent = 1
            else:
                geom.rgba[:] = [.62, .66, .69, 1]; geom.matid = -1; geom.specular = .1
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        # A render-only neutral background, also used in the synchronized videos.
        forward = np.asarray(scene.camera[0].forward); up = np.asarray(scene.camera[0].up); right = np.cross(forward, up)
        backdrop = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(backdrop, mujoco.mjtGeom.mjGEOM_BOX, np.array([5.,5.,.001]),
            np.asarray(camera.lookat)+1.5*forward, np.column_stack((right, up, -forward)).ravel(), np.array([.90,.93,.95,1.],dtype=np.float32))
        backdrop.emission = .35; scene.ngeom += 1
        for row in rows:
            bid = model.body(row['body_name']).id
            point = data.xpos[bid]+data.xmat[bid].reshape(3,3)@np.asarray(row['point_body_local_m'])
            geom = scene.geoms[scene.ngeom]
            color = np.asarray(cmap(min(1., row['sampled_time_percent']/max(maximum, 1e-12))), dtype=np.float32)
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([.009]*3), point, np.eye(3).ravel(), color)
            geom.emission = .5; scene.ngeom += 1
        return Image.fromarray(renderer.render().copy())


def surface_figures(group, folder, label):
    """Actual model visual shells plus empirical link-local contact-cell heat."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    fid = group['family_id']
    if group['attempts']:
        model = mujoco.MjModel.from_binary_path(str(Path(group['source_runs'][0])/'model.mjb'))
        data = mujoco.MjData(model)
        if model.nkey: mujoco.mj_resetDataKeyframe(model,data,0)
    else:
        model, data, _ = build_scene(fid, 1)
    data.qpos[:2] = 0; data.qpos[3:7] = [1,0,0,0]
    # Neutral articulated atlas pose only; it is explicitly not task execution.
    for side, sign in (('left',1), ('right',-1)):
        for name, value in (('shoulder_pitch',-.35), ('shoulder_roll',sign*.30), ('elbow',.6)):
            data.qpos[int(model.joint(f'{side}_{name}_joint').qposadr[0])] = value
    mujoco.mj_forward(model, data)
    rows = group['cells']; maxima = {role: max((r['sampled_time_percent'] for r in rows if r['role']==role), default=0.) for role in ('environment','support')}
    image = Image.new('RGB',(1660,1100),'#f4f7f9'); draw=ImageDraw.Draw(image)
    draw.text((25,20),f'{fid} | body-surface contact heat | {label}',font=_font(31,True),fill='#203b4d')
    state = f"{group['attempts']} attempts; {group.get('successes',0)} executed-scope goals; {group['duration_s']:.2f} robot-seconds; failures included" if group['attempts'] else 'NO EXECUTED DATA | gray means missing, not zero'
    draw.text((25,65),state,font=_font(21,True),fill='#6d5150')
    for col, role in enumerate(('environment','support')):
        selected = [r for r in rows if r['role']==role]
        draw.text((25+col*820,112),f'{role.capitalize()} contact | peak cell {maxima[role]:.3f}% of time',font=_font(22,True),fill='#244458')
        for j, angle in enumerate((210,30)):
            image.paste(_body_image(model,data,selected,angle,size=405,maximum=maxima[role]),(15+col*820+j*405,155))
            draw.text((35+col*820+j*405,565),'Front / outer side' if j==0 else 'Rear / opposite side',font=_font(18),fill='#4d6473')
    y=620
    notes=['Colors: pale yellow -> orange -> red = increasing cell occupancy, separately scaled per contact role.',
           'The 10 mm local-coordinate grid merges contact frames; each cell is counted once per sample.',
           'Spheres visualize 9 mm display footprints on actual G1 meshes; they are not physical patch area.',
           'Neutral pose atlas: points are transformed from each measured link-local coordinate, not world-fixed.',
           'Both sides are retained. Gray surface has no observed heat in executed trials, or is missing when n=0.',
           'Shell/collision alignment limits mounting precision; sole support uses four spheres per foot, not a continuous pressure sole.',
           'A hotspot is a candidate to validate; frequency alone cannot establish earlier detection or navigation gain.']
    for line in notes:
        draw.text((25,y),line,font=_font(20),fill='#4b6170'); y+=39
    import matplotlib
    palette=matplotlib.colormaps['YlOrRd']
    for col,role in enumerate(('environment','support')):
        x0=25+820*col
        draw.text((x0,930),'Observed cell occupancy (% of robot-time)',font=_font(18,True),fill='#334f61')
        for x in range(690):draw.line((x0+x,963,x0+x,986),fill=tuple(int(255*c) for c in palette(x/689)[:3]))
        draw.text((x0,993),'0',font=_font(17),fill='#334f61')
        draw.text((x0+315,993),f'{maxima[role]/2:.3f}%',font=_font(17),fill='#334f61')
        draw.text((x0+610,993),f'{maxima[role]:.3f}%',font=_font(17),fill='#334f61')
    image.save(folder/'body_surface_contact_heatmap.png')
    inventory=collision_inventory(model)
    atlas = Image.new('RGB',(1800,1900),'#f4f7f9'); draw=ImageDraw.Draw(atlas)
    draw.text((22,18),f'{fid} | specific body parts | {label}',font=_font(31,True),fill='#203b4d')
    draw.text((22,63),'All contacts, including support; each part has its own peak scale. Bilateral close-ups show the named side with the highest observed cell.',font=_font(19),fill='#4e6472')
    draw.text((22,86),state,font=_font(15,True),fill='#6d5150')
    maxima_by_part={}
    for index,part in enumerate(PARTS):
        x=15+(index%4)*445; y=108+(index//4)*440
        all_selected=[r for r in rows if r['body_part']==part]
        best=max(all_selected,key=lambda r:r['occupied_s'],default=None)
        focus_side=best['side'] if best else 'none' if part in ('head','torso','pelvis') else 'left'
        selected=[r for r in all_selected if r['side']==focus_side]
        maximum=max((r['sampled_time_percent'] for r in selected),default=0.)
        maxima_by_part[part]=maximum
        gids={r['geom_id'] for r in inventory if r['body_part']==part and r['side']==focus_side and not r['collision_enabled']}
        suffix='' if focus_side=='none' else f' ({focus_side})'
        draw.text((x+8,y),LABELS[part]+suffix,font=_font(17,True),fill='#243f50')
        for j, angle in enumerate((210,30)):
            atlas.paste(_body_image(model,data,selected,angle,size=215,selected_geometry=gids,maximum=maximum),(x+j*215,y+31))
        status='N/A: no execution' if not group['attempts'] else f'Peak 10 mm cell: {maximum:.4f}% robot-time'
        draw.text((x+8,y+255),status,font=_font(15,True),fill='#5e514a')
        if best:
            point=', '.join(f'{v:+.3f}' for v in best['point_body_local_m'])
            draw.text((x+8,y+285),f"{best['side']} | {best['touching_attempts']} touching attempts",font=_font(15),fill='#455d6e')
            draw.text((x+8,y+309),f'Link-local m: {point}',font=_font(13),fill='#455d6e')
            draw.text((x+8,y+333),f"{best['role']}/{best.get('counterpart_role','?')}: {best['sampled_touch_events']} episodes",font=_font(13),fill='#455d6e')
        else:
            draw.text((x+8,y+285),'No location can be ranked from this evidence.',font=_font(14),fill='#455d6e')
        for pixel in range(260):
            draw.line((x+9+pixel,y+365,x+9+pixel,y+378),fill=tuple(int(255*c) for c in palette(pixel/259)[:3]))
        draw.text((x+9,y+385),'Lower',font=_font(12),fill='#4e6472')
        draw.text((x+220,y+385),'Higher',font=_font(12),fill='#4e6472')
        draw.text((x+280,y+366),'Within-part scale',font=_font(12),fill='#4e6472')
        atlas.crop((x,y,x+435,y+420)).save(folder/f'part_{part}.png')
    atlas.save(folder/'specific_body_parts_heatmap.png')
    # The atlas has three spare panels: use them for an explicit color key.
    draw=ImageDraw.Draw(atlas);x0,y0=500,1540
    draw.text((x0,y0),'Observed contact-cell heat',font=_font(25,True),fill='#203b4d')
    for x in range(1000):draw.line((x0+x,y0+55,x0+x,y0+90),fill=tuple(int(255*c) for c in palette(x/999)[:3]))
    draw.text((x0,y0+104),'Lower occupancy',font=_font(20),fill='#4e6472')
    draw.text((x0+760,y0+104),'Higher occupancy',font=_font(20),fill='#4e6472')
    for i,line in enumerate(('Each body part has its own peak color scale.',
        'Gray: no observed contact, or unmeasured when n = 0.',
        '10 mm coordinate bins are not calibrated physical patch areas.',
        'Observed candidates are not optimized mounting locations.')):
        draw.text((x0,y0+150+36*i),line,font=_font(20),fill='#4e6472')
    atlas.save(folder/'specific_body_parts_heatmap.png')
    write_json(folder/'surface_cells.json',{'family_id':fid,'label':label,'cell_pitch_m':CELL_PITCH,'attempts':group['attempts'],
        'duration_s':group['duration_s'],'normal_force_threshold_n':FORCE_THRESHOLD,'cells':rows,'per_part_all_contact_peak_percent':maxima_by_part})
    candidates=[]
    for part in PARTS:
        sides=('none',) if part in ('head','torso','pelvis') else ('left','right')
        for side in sides:
            unique={}
            for row in rows:
                if row['body_part']!=part or row['side']!=side:continue
                key=(row['body_name'],*row['cell_index'])
                if key not in unique or row['occupied_s']>unique[key]['occupied_s']:unique[key]=row
            ranked=sorted(unique.values(),key=lambda r:r['occupied_s'],reverse=True)[:3]
            if not ranked:ranked=[None]
            for rank,row in enumerate(ranked,1):
                candidates.append({'family_id':fid,'source_cohort':group.get('source_cohort',label),'body_part':part,'side':side,
                    'rank':rank if row else None,'status':'observed_candidate_not_optimized_physical_patch' if row else 'measured_no_observed_touch' if group['attempts'] else 'unmeasured',
                    'body_link_name':row['body_name'] if row else '', 'example_geom_name':row['geom_name'] if row else '',
                    'local_x_m':row['point_body_local_m'][0] if row else None,'local_y_m':row['point_body_local_m'][1] if row else None,'local_z_m':row['point_body_local_m'][2] if row else None,
                    'cell_pitch_m':CELL_PITCH,'contact_role':row['role'] if row else '', 'counterpart_role':row.get('counterpart_role','') if row else '',
                    'occupied_s_for_category':row['occupied_s'] if row else 0. if group['attempts'] else None,
                    'occupancy_percent_for_category':row['sampled_time_percent'] if row else 0. if group['attempts'] else None,
                    'temporally_separated_cell_episodes':row['sampled_touch_events'] if row else 0 if group['attempts'] else None,
                    'distinct_touching_attempts':row['touching_attempts'] if row else 0 if group['attempts'] else None,
                    'peak_normal_force_n':row['peak_normal_force_n'] if row else None})
    with (folder/'candidate_surface_cells.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(candidates[0]));writer.writeheader();writer.writerows(candidates)
    (folder/'candidate_surface_cells_notes.txt').write_text(
        'Observed candidate cells, not optimized physical patches. Top three unique body-local 10 mm bins per part/side.\n'
        'Coordinates are a representative observed native contact in the bin, expressed in the named robot link.\n'
        'If a bin has several contact roles/counterparts, the dominant observed category is reported; no category union is invented.\n'
        'An episode starts after >60 ms below the 1 N contact threshold in this cell/category. Episodes are temporally separated, not statistically independent trials.\n'
        'One physical touch can cross several cells. Distinct touching attempts are counted separately.\n'
        'Three-dimensional coordinate bins are not calibrated surface patch areas; density is not information utility.\n'
        'Native foot support comes from four spheres per foot. Shoulder/other shell proxies are not hardware mounting CAD.\n',encoding='utf-8')
    return ['body_surface_contact_heatmap.png','specific_body_parts_heatmap.png','surface_cells.json']


def validated_c02_secondary(root, cohorts, selected_key):
    """Attach a historical replay only when source rows and criterion hashes match."""
    if not selected_key:return None,[]
    current=[r for r in cohorts[selected_key] if r['metrics']['family_id']=='C02']
    if not current:return None,[]
    selected_hashes=current[0]['protocol']['source_hashes'];withheld=[]
    for path in sorted((root/'task_evidence').glob('*/C02_structural_replay_v01/summary.json')):
        evidence=read_json(path);declared=evidence['source_hashes']
        criterion_names=('c02_waist_tasks.py','collision_extents.py')
        applicable=all(any(Path(name).name==expected and selected_hashes.get('controllers/'+expected)==value for name,value in declared.items()) for expected in criterion_names)
        if not applicable:
            withheld.append({'file':path.relative_to(root).as_posix(),'reason':'Current C02 criterion-source hashes differ from this historical replay; comparison withheld.'});continue
        originals=[r for runs in cohorts.values() for r in runs if r['metrics']['family_id']=='C02' and Path(r['run']).parent.resolve()==Path(evidence['source_campaign']).resolve()]
        by_name={Path(r['run']).name:r for r in originals};problems=[]
        if set(by_name)!={r['run_id'] for r in evidence['trials']}:problems.append('Historical replay trial set differs from audited source cohort')
        for source_name,source_hash in declared.items():
            if not Path(source_name).is_file() or sha(source_name)!=source_hash:problems.append('Replay implementation changed: '+source_name)
        for row in evidence['trials']:
            source=by_name.get(row['run_id'])
            if source is None:continue
            for name,expected in row['source_sha256'].items():
                actual=source['metrics']['model_sha256'] if name=='model.mjb' else source['source_sha256'].get(name) or sha(Path(source['run'])/name)
                if actual!=expected:problems.append(row['run_id']+': '+name+' source hash mismatch')
        observed=sum(bool(r['criterion_observed_by_record_end']) for r in evidence['trials'])
        censored=sum(bool(r['censored_due_to_original_early_success']) for r in evidence['trials'])
        if observed!=evidence['criterion_observed_by_record_end_count'] or censored!=evidence['censored_early_original_success_count']:problems.append('Replay summary counts do not match its trial rows')
        if problems:
            withheld.append({'file':path.relative_to(root).as_posix(),'reason':'Historical secondary comparison withheld','problems':problems});continue
        return {'file':path.relative_to(root).as_posix(),'sha256':sha(path),'historical_attempts':len(originals),
            'observed_passes':observed,'early_stop_censored':censored,'upper_bound_passes':observed+censored,
            'current_attempts':len(current),'current_successes':sum(bool(r['metrics']['success']) for r in current),
            'comparison_limit':evidence['comparison_limit'],'criterion_source_hashes_verified':True,
            'all_historical_trial_source_hashes_verified':True},withheld
    return None,withheld


def refresh(root, *, videos=False, fps=20):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    revision=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    directory=root/'reports'/revision;directory.mkdir(parents=True)
    (directory/'reporting_source.py').write_bytes(Path(__file__).read_bytes())
    scene_registry=current_scene_catalog(root)
    cohorts=defaultdict(list);rejected=[];in_progress=[]
    for metric_path in sorted((root/'runs').rglob('metrics.json')):
        if 'source_snapshot' in metric_path.parts:continue
        run=metric_path.parent
        if not (run/'audit.json').is_file():in_progress.append(str(run));continue
        try:
            result=summarize_cached(root,run);m=result['metrics'];experiment=run.relative_to(root/'runs').parts[0]
            identity=protocol_identity(run);result['protocol']=identity;result['completed_mtime_ns']=metric_path.stat().st_mtime_ns
            key=f"{experiment}__{m['cohort']}__{m['strategy']}__p{identity['physics_revision']}__{identity['sha256'][:6]}"
            cohorts[key].append(result)
        except Exception as error:rejected.append({'run':str(run),'reason':str(error)})
    selected=choose_current(cohorts,scene_registry['physics_revision'])
    progress=live_progress_snapshot(root)
    report={'schema':'restart_audited_report_v2','revision':revision,'generated_utc':datetime.now(timezone.utc).isoformat(),
        'cohorts':{},'rejected_runs':rejected,'in_progress':in_progress,'current_scene_registry':'current_scene_registry.json',
        'physics_revision':scene_registry['physics_revision'],'methods':{'sample_hz':50,'threshold_n':FORCE_THRESHOLD,'cell_pitch_m':CELL_PITCH,
        'denominator':'Observed robot-time including failures and zero-contact attempts; each state held to next sample/terminal',
        'bilateral':'Either side union per frame, not per-side average',
        'support':'Walking foot/ankle upward reaction; crawling and stairs require their own role adapter',
        'episodes':'New episode after >60ms absence; sampling can merge/miss brief contacts',
        'current_selection':'Latest completed source cohort per family within current physics revision, independent of success; no revision pooling',
        'hardware_mounting_or_causal_claim':False},'videos':{},'campaign_progress':progress}
    replay_proofs=[]
    for proof in sorted((root/'runs').rglob('permitted_input_replay_audit.json')):
        replay_proofs.append({'file':proof.relative_to(root).as_posix(),'sha256':sha(proof),'result':read_json(proof)})
    report['permitted_input_replay_proofs']=replay_proofs
    comparisons=[]
    for path in sorted((root/'comparisons').glob('*/index.html')):
        comparisons.append({'file':path.relative_to(root).as_posix(),'sha256':sha(path),
            'data_file':(path.parent/'comparison.json').relative_to(root).as_posix() if (path.parent/'comparison.json').is_file() else None})
    report['comparison_pages']=comparisons
    documents=list((root/'runs').glob('*/scientific_audit.json'))+list((root/'runs').glob('*/data_dictionary.json'))+list((root/'research').glob('*_PROTOCOL_SUMMARY.json'))
    documents += [p for p in (root/'study_inventory.json',root/'new_study_tests.json',root/'new_study_tests.log') if p.is_file()]
    documents += list((root/'task_evidence').glob('*/C02_structural_replay_v01/summary.json'))
    report['method_documents']=[{'file':p.relative_to(root).as_posix(),'sha256':sha(p)} for p in sorted(documents)]
    history=[]
    for cohort,runs in cohorts.items():
        folder=directory/cohort;folder.mkdir();groups={f['id']:aggregate(runs,f['id']) for f in FAMILIES}
        label=cohort.replace('__',' | ');rate_figure(groups,folder/'combined_contact_rates.png',label)
        rows=[dict(family_id=g['family_id'],attempts=g['attempts'],duration_s=g['duration_s'],**r) for g in groups.values() for r in g['rates']]
        with (folder/'contact_rates.csv').open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]) if rows else ['family_id','attempts','duration_s','body_part','side','role','sampled_time_percent']);writer.writeheader();writer.writerows(rows)
        report['cohorts'][cohort]={'groups':groups,'figure':(folder/'combined_contact_rates.png').relative_to(root).as_posix(),
            'protocol':runs[0]['protocol'],'cohort':runs[0]['metrics']['cohort'],'experiment_directory':Path(runs[0]['run']).parent.name,
            'source_runs':[{'path':r['run'],'source_sha256':r['source_sha256'],'audit':r['audit']} for r in runs]}
        summary='; '.join(f"{fid}: {g['successes']}/{g['attempts']} goals reached" for fid,g in groups.items() if g['attempts'])
        status='HISTORICAL / superseded in current view' if cohort not in selected.values() else 'Current source cohort'
        history.append(f'<details><summary>{status}: {html.escape(label)}</summary><p>{html.escape(summary)}</p><p>All attempts retained; no pooling with another revision.</p><a href="{(folder/"contact_rates.csv").relative_to(root).as_posix()}">Side-specific CSV</a><img src="{(folder/"combined_contact_rates.png").relative_to(root).as_posix()}"></details>')
    current_groups={fid:(report['cohorts'][key]['groups'][fid] if key else aggregate([],fid)) for fid,key in selected.items()}
    success_groups={};stratified=[]
    for fid,key in selected.items():
        available=[r for r in cohorts[key] if r['metrics']['family_id']==fid] if key else []
        for outcome,name in ((True,'successful_executed_scope'),(False,'failed_attempt')):
            subgroup=aggregate([r for r in available if bool(r['metrics']['success'])==outcome],fid)
            if outcome:success_groups[fid]=subgroup
            for row in subgroup['rates']:
                stratified.append(dict(family_id=fid,stratum=name,source_cohort=key,attempts=subgroup['attempts'],
                    duration_s=subgroup['duration_s'],**row))
    stratified_path=directory/'success_failure_contact_rates.csv'
    with stratified_path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(stratified[0]) if stratified else ['family_id','stratum','source_cohort','attempts','duration_s','body_part','side','role','sampled_time_percent']);writer.writeheader();writer.writerows(stratified)
    kinds={report['cohorts'][key]['cohort'] for key in selected.values() if key}
    heading='Current measured trials' if kinds=={'measured'} else 'Current development trials' if kinds=={'development'} else 'Current evidence; cohort identified for each row'
    label=f"{heading} | physics revision {scene_registry['physics_revision']}"
    rate_path=root/'contact_rate_images'/f'{revision}__CURRENT.png';rate_path.parent.mkdir(parents=True,exist_ok=True)
    rate_figure(current_groups,rate_path,label)
    success_path=root/'contact_rate_images'/f'{revision}__SUCCESS_ONLY_SENSITIVITY.png'
    rate_figure(success_groups,success_path,'SUCCESS-ONLY SENSITIVITY | N/A when no scope-successful trial; all-trial figure remains primary')
    matrix_path=root/'contact_rate_images'/f'{revision}__attempt_matrix.png';attempt_matrix(current_groups,matrix_path)
    report['current']={'selected_cohort_by_family':selected,'figure':rate_path.relative_to(root).as_posix(),
        'attempt_matrix':matrix_path.relative_to(root).as_posix(),'groups':current_groups,'label':label,
        'success_only_figure':success_path.relative_to(root).as_posix(),
        'success_failure_rates_csv':stratified_path.relative_to(root).as_posix(),
        'success_only_attempt_counts':{fid:g['attempts'] for fid,g in success_groups.items()}}
    trial_matrix_complete=all(g['status']=='complete_matrix' for g in current_groups.values())
    requested_motion_complete=trial_matrix_complete and all(g.get('requested_motion_scope_complete') is True for g in current_groups.values())
    report['current']['trial_matrix_complete']=trial_matrix_complete
    report['current']['requested_motion_scope_complete']=requested_motion_complete
    measured_total=sum(len(rows) for rows in cohorts.values() if rows[0]['metrics']['cohort']=='measured')
    current_measured=sum(g['attempts'] for fid,g in current_groups.items() if selected[fid] and report['cohorts'][selected[fid]]['cohort']=='measured')
    report['inventory_counts']={'current_measured':current_measured,'historical_measured':measured_total-current_measured,
        'controls':sum(len(rows) for rows in cohorts.values() if rows[0]['metrics']['cohort']=='control'),
        'development':sum(len(rows) for rows in cohorts.values() if rows[0]['metrics']['cohort']=='development')}
    report['secondary_task_evidence']=[]
    for path in sorted((root/'task_evidence').glob('*/C01_terminal_clearance*.json')):
        evidence=read_json(path);key=selected.get('C01')
        if not key:continue
        selected_runs=[r for r in cohorts[key] if r['metrics']['family_id']=='C01']
        if not selected_runs or Path(selected_runs[0]['run']).parent.resolve()!=Path(evidence['campaign']).resolve():continue
        trials={row['run_id']:row for row in evidence['trials']};accepted=[];mismatch=[]
        for run in selected_runs:
            row=trials.get(Path(run['run']).name)
            if row is None:mismatch.append({'run':run['run'],'reason':'Missing secondary row'});continue
            valid=True
            for name,digest in row['source_sha256'].items():
                actual=run['metrics']['model_sha256'] if name=='model.mjb' else run['source_sha256'].get(name) or sha(Path(run['run'])/name)
                if actual!=digest:valid=False;mismatch.append({'run':run['run'],'file':name,'reason':'Secondary source hash mismatch'})
            if valid:accepted.append(row)
        if mismatch:
            report.setdefault('secondary_evidence_errors',[]).extend(mismatch);continue
        primary=[row for row in accepted if row['primary_completed']]
        secondary={'file':path.relative_to(root).as_posix(),'sha256':sha(path),'family_id':'C01',
            'attempts_checked':len(accepted),'primary_goal_completions':len(primary),
            'whole_collision_body_clear_among_primary_completed':sum(row['entire_collision_body_beyond_rear_plane'] for row in primary),
            'worst_remaining_overlap_m':max((max(0.,-row['collision_clearance_beyond_rear_m']) for row in primary),default=None),
            'scope':evidence['scope'],'definition':evidence['secondary_definition'],'endpoint_only':True}
        report['secondary_task_evidence'].append(secondary)
        current_groups['C01']['secondary_whole_body_exit']=secondary
        current_groups['C01']['task_scopes']=[evidence['primary_outcome_scope']]
    comparison,withheld=validated_c02_secondary(root,cohorts,selected.get('C02'))
    report['secondary_comparisons_withheld']=withheld
    if comparison:
        current_groups['C02']['secondary_same_criterion']=comparison
        report['secondary_task_evidence'].append(dict(comparison,family_id='C02'))
    cards=[];provenance=[]
    for family in FAMILIES:
        fid=family['id'];key=selected[fid];group=current_groups[fid]
        short_label=(report['cohorts'][key]['cohort']+' | '+report['cohorts'][key]['experiment_directory']) if key else 'NOT EXECUTED'
        group['source_cohort']=key
        maps=root/'body_surface_heatmaps'/fid/(revision+'__CURRENT');surface_figures(group,maps,short_label)
        variant_figure(group,maps/'variant_contact_rates.png',short_label)
        write_json(maps/'task_contact_roles.json',group.get('counterpart_rates',[]))
        group['surface_images']=maps.relative_to(root).as_posix();group['source_cohort']=key
        status=f"{group.get('successes',0)}/{group['attempts']} executed-scope goals reached; {group['status']}"
        if group.get('requested_motion_scope_complete') is False:status+='; requested standing/posture transitions remain unvalidated'
        provenance.append(f'<tr><td>{fid}</td><td>{html.escape(short_label)}</td><td>{group["attempts"]}</td><td>{html.escape(status)}</td></tr>')
        actual_motion='; '.join(group.get('executed_motion_descriptions',[])) or 'No executed task motion yet.'
        scopes='; '.join(group.get('task_scopes',[]))
        block=[f'<section><h2>{fid}: {html.escape(family["name"])}</h2><p><strong>{html.escape(status)}</strong> | {html.escape(short_label)}</p><p><strong>Planned motion:</strong> {html.escape(family["motion"])}</p><p><strong>Actually executed controller/motion:</strong> {html.escape(actual_motion)}</p><p><strong>Executed scope:</strong> {html.escape(scopes)}</p><p>Variant counts: {html.escape(str(group["variant_attempts"]))}. Support classifier: {html.escape(str(group.get("support_classifiers",[])))}</p><img src="{maps.relative_to(root).as_posix()}/body_surface_contact_heatmap.png"><p><a href="{maps.relative_to(root).as_posix()}/specific_body_parts_heatmap.png">Specific body parts</a> | <a href="{maps.relative_to(root).as_posix()}/variant_contact_rates.png">All ten variants: contact rates</a> | <a href="{maps.relative_to(root).as_posix()}/surface_cells.json">Link-local cell data</a> | <a href="{maps.relative_to(root).as_posix()}/task_contact_roles.json">Floor / tread / obstacle contact rates</a></p>']
        block.append(f'<p><a href="{maps.relative_to(root).as_posix()}/candidate_surface_cells.csv">Observed candidate cells: local coordinates, occupancy, separated cell episodes and touching attempts</a> | <a href="{maps.relative_to(root).as_posix()}/candidate_surface_cells_notes.txt">Cell definitions and limitations</a>. These are observed 10 mm bins, not optimized physical patches or statistically independent collisions.</p>')
        for reason in sorted({row['scope'].get('revision_reason','') for row in group.get('execution_scope_records',[]) if row['scope'].get('revision_reason')}):
            block.append('<p><strong>Revision scope:</strong> '+html.escape(reason)+'</p>')
        performance=group.get('performance',{})
        xy=performance.get('all_attempt_mean_xy_pose_rmse_m')
        if xy is not None:
            completion=performance.get('successful_scope_median_completion_s')
            completion_label='N/A: no completion' if completion is None else f'{completion:.2f} s'
            block.append(f'<p><strong>Localization is separate from completion:</strong> mean trial XY pose RMSE = {xy:.3f} m across all attempts. Median successful-scope completion time = {completion_label}. Completion is externally scored from evaluator-only truth; it does not prove accurate internal pose or goal recognition.</p>')
        if group.get('uses_prior_elevation_prediction'):
            block.append('<p>Terrain input comes from the nominal prior map evaluated at the robot\'s estimated pose. This is a prior-derived elevation prediction, not a live camera/heightmap or exact runtime world pose.</p>')
        if group.get('secondary_whole_body_exit'):
            secondary=group['secondary_whole_body_exit'];overlap=secondary['worst_remaining_overlap_m']
            overlap_label='N/A' if overlap is None else f'{1000*overlap:.2f} mm'
            block.append(f'<p><strong>Separate whole-body exit check:</strong> {secondary["whole_collision_body_clear_among_primary_completed"]}/{secondary["attempts_checked"]} attempts were independently verified as both primary goal-completed and whole collision-body clear; this is {secondary["whole_collision_body_clear_among_primary_completed"]}/{secondary["primary_goal_completions"]} of the original pelvis-goal/checkpoint completions. The other primary completions ended before full clearance was verified. Worst remaining overlap: {overlap_label}. This endpoint-only check does not demonstrate standing transitions. <a href="{secondary["file"]}">Independent clearance evidence and source hashes</a></p>')
        if group.get('secondary_same_criterion'):
            comparison=group['secondary_same_criterion']
            block.append(f'<p><strong>Historical C02 re-evaluation:</strong> applying the hash-matched structural criterion to saved original trajectories yields {comparison["observed_passes"]} observed passes and {comparison["early_stop_censored"]} early-stop censored cases ({comparison["observed_passes"]}–{comparison["upper_bound_passes"]}/{comparison["historical_attempts"]}). The current package has {comparison["current_successes"]}/{comparison["current_attempts"]} structural completions. {html.escape(comparison["comparison_limit"])} Original raw outcomes are preserved. <a href="{comparison["file"]}">Same-criterion replay evidence and censoring</a></p>')
        if key:
            available=[r for r in cohorts[key] if r['metrics']['family_id']==fid]
            candidates=[r for r in available if r['metrics']['success']] or available
            median=float(np.median([r['duration_s'] for r in candidates]));chosen=min(candidates,key=lambda r:abs(r['duration_s']-median))
            selection='Successful nearest median duration if any, otherwise failed nearest median; illustrative, not typicality evidence'
            touch_example=next((r for r in available if fid=='C02' and Path(r['run']).name=='C02-V03-S08' and Path(r['run']).parent.name=='c02_waist_structural_campaign_v01'),None)
            if touch_example is not None:
                chosen=touch_example
                selection='Behavior-selected measured trial showing two head-overhead touch recoveries, not a median or typical trial. Touch at 7.98 s and 8.74 s increases waist fold before structural exit. Stiff simulation produced about 485 N summed head contact load at the first recovery; this is not gentle or hardware-qualified contact.'
            from . import media
            renderer_digest=sha(Path(media.__file__))
            base=root/'example_videos'/fid/(report['cohorts'][key]['experiment_directory']+'_'+chosen['protocol']['sha256'][:6])
            target=base/(Path(chosen['run']).name+'__media_'+renderer_digest[:8]);compatibility=None
            illustrative=root/'example_videos/C02/illustrative_touch_adaptation/C02-V03-S08_d58f38a62329'
            if touch_example is not None and (illustrative/'media_qa.json').is_file():target=illustrative
            # Reviewed render-only delta: bebe87f4 adds overhead_slab cutaway,
            # a geometry present only in C03. Keep already verified other scenes.
            if renderer_digest=='bebe87f4eb1edd904d5acf775fe36079411c6efceefec3baaa2f95d010d24a29' and fid!='C03' and not target.exists():
                previous=base/(Path(chosen['run']).name+'__media_134e3805')
                if (previous/'media_qa.json').is_file() and read_json(previous/'media_qa.json')['renderer_sha256']=='134e38053ccd56ffec87dd9b2d2b37a0ae8ca4bac9e640954cc7ff3f4eee0414':
                    target=previous;compatibility='Verified renderer134e3805 retained: the only later code change makes the C03 overhead slab transparent; this family has no such geometry. Stored renderer source and all recorded-source hashes remain available.'
            if videos or (target/'media_qa.json').is_file():
                try:
                    qa=render(chosen['run'],target,fps=fps);relative=target.relative_to(root).as_posix()
                    report['videos'][fid]={'source':chosen['run'],'folder':relative,'source_cohort':key,
                        'selection':selection,
                        'outcome':chosen['metrics']['termination_reason'],'renderer_compatibility':compatibility}
                    poster=next(name for name in ('first_task_contact.png','first_non_support_contact.png','first_contact.png') if (target/name).is_file())
                    block.append(f'<p>Actual example: {html.escape(chosen["metrics"]["termination_reason"])}; {html.escape(chosen["metrics"]["cohort"])}. {html.escape(selection)} Full counts above retain failures.</p><video controls preload="metadata" poster="{relative}/{poster}" src="{relative}/contact_body_browser.mp4"></video>')
                except Exception as error:report.setdefault('media_errors',[]).append({'run':chosen['run'],'error':str(error)})
        block.append('</section>');cards.append(''.join(block))
    protocol='''CURRENT STUDY EVIDENCE CONTRACT
Nominal prior map and uncertain initial pose; no runtime root translation/yaw,
scene-object identity or camera/depth observation enters navigation. Local skin,
encoders and IMU update a pose belief. Viewer cameras are evaluator-only.

Rates: duration-weight each observed interval. Count a part once if either side
has >=1 N normal force; simultaneous contacts do not multiply occupancy. Keep
failed and contact-free attempts. Export left/right and episode-average rates.
Keep environment and support separate. Walking uses foot/ankle upward reaction;
crawling uses all upward support including hands/forearms. Preserve counterpart
roles to distinguish flat ground, elevated tread support, and scene obstacles.
50 Hz sampling can miss/merge brief contacts. An event starts after >60 ms absence.

Surface images: unique 10 mm link-local cells per sample, rendered on real model
visual meshes in a neutral atlas pose; each part has its own peak color scale.
Colors and display spheres are not calibrated physical patch area. Native sole
support is four discrete spheres per foot, not a continuous plantar mesh. Proxy shapes,
registration and finite sampling limit mounting resolution. Frequency alone is
not evidence of optimal location, early detection or causal navigation benefit.

Source signatures prevent mixing changed geometry/controller/sensor revisions.
Current rows select the latest completed cohort per family in current physics
revision; samples from different rows/cohorts are never pooled. Historical failed
development trials stay historical and are never renamed measured experiments.
'''
    (root/'source_protocol.txt').write_text(protocol,encoding='utf-8')
    if not rejected and not report.get('media_errors') and not report.get('secondary_evidence_errors'):
        report['latest_aliases']=publish_latest(root,report)
        update_motion_overview(root,report)
    write_json(directory/'report.json',report)
    errors='' if not rejected else '<p class="warning">Some runs failed validation; their measurements are withheld. See refresh_state.json.</p>'
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>New tactile navigation study</title><style>body{max-width:1660px;margin:30px auto;padding:0 24px;background:#edf3f6;color:#203b4d;font:17px/1.5 system-ui}section{background:white;padding:22px;margin:25px 0}img,video{width:100%;max-width:1660px}summary{cursor:pointer;font-weight:600}details{padding:14px;background:#f2f6f8;margin:12px 0}.warning{color:#a23525}td,th{padding:7px 18px;text-align:left}</style><h1>Seven new tactile-navigation families</h1><p>Prior map + uncertain pose, no vision. Touch supports pose correction and motion decisions. Scene construction is separate from actual execution; failed trials remain failures.</p><p><a href="scene_catalog.html">Current scene XML / prior / truth</a> | <a href="scene_overviews/index.html">70 static layouts and motion descriptions</a> | <a href="scene_overviews/scene_families_overview.png">Family overview</a> | <a href="source_protocol.txt">Measurement contract</a> | <a href="refresh_state.json">Refresh status</a></p><p>Target: 10 variants x 10 attempts per family. N/A means missing execution; measured zero remains zero. Old controllers are retained below as historical cohorts. Current rows never pool revisions.</p>'+errors+f'<h2>{html.escape(label)}</h2><img src="{rate_path.relative_to(root).as_posix()}"><table><tr><th>Family</th><th>Row provenance</th><th>Attempts</th><th>Outcome</th></tr>'+''.join(provenance)+'</table>'+f'<p><a href="{matrix_path.relative_to(root).as_posix()}">Full 7 x 10 attempt/completion matrix</a></p>'+''.join(cards)+'<h2>Separate source cohorts and historical development</h2>'+''.join(history)+'</html>'
    progress_html='<iframe title="Live campaign progress" src="campaign_status.html" style="width:100%;height:360px;border:1px solid #bdced9"></iframe>'
    proof_html='<p>Permitted-input replay checks (sampled episodes, not all trials): '+''.join(f'<a href="{p["file"]}">{html.escape(Path(p["file"]).parent.name)}</a> &nbsp; ' for p in replay_proofs)+'</p>' if replay_proofs else ''
    comparison_html='<p>Matched comparisons: '+''.join(f'<a href="{p["file"]}">{html.escape(Path(p["file"]).parent.name)}</a> &nbsp; ' for p in comparisons)+'</p>' if comparisons else ''
    document_html='<details><summary>Task-specific protocol dictionaries and scientific audits</summary>'+''.join(f'<p><a href="{p["file"]}">{html.escape(p["file"])}</a></p>' for p in report['method_documents'])+'</details>' if documents else ''
    page=page.replace('<h2>'+html.escape(label)+'</h2>',progress_html+proof_html+comparison_html+document_html+'<h2>'+html.escape(label)+'</h2>',1)
    page=page.replace('<a href="scene_catalog.html">','<a href="example_videos/index.html">Current example video gallery</a> | <a href="latest_results.json">Stable result paths</a> | <a href="scene_catalog.html">',1)
    counts=report['inventory_counts']
    page=page.replace('<h2>'+html.escape(label)+'</h2>',f'<p><strong>Data inventory:</strong> {counts["current_measured"]} current measured attempts; {counts["historical_measured"]} historical measured attempts retained separately; {counts["controls"]} controls; {counts["development"]} development attempts. No cohort pooling.</p>'+'<h2>'+html.escape(label)+'</h2>',1)
    sensitivity_html=f'<details><summary>Success-only sensitivity analysis (primary figure retains every failed trial)</summary><p>Conditioned on the original explicitly scoped success predicate; this does not estimate overall success rate and is not a mounting recommendation. N/A means no successful attempt is available. Failure impacts can dominate the all-attempt maps.</p><a href="{stratified_path.relative_to(root).as_posix()}">Separate success/failure contact rates CSV</a><img src="{success_path.relative_to(root).as_posix()}"></details>'
    page=page.replace('<h2>Separate source cohorts and historical development</h2>',sensitivity_html+'<h2>Separate source cohorts and historical development</h2>',1)
    (root/'index.html').write_text(page,encoding='utf-8')
    (directory/'index.html').write_text(page.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../../">',1),encoding='utf-8')
    write_json(root/'refresh_state.json',{'revision':revision,'report':(directory/'report.json').relative_to(root).as_posix(),
        'status':'complete' if not rejected and not report.get('media_errors') and not report.get('secondary_evidence_errors') else 'completed_with_withheld_errors',
        'rejected_runs':rejected,'in_progress_runs':in_progress,'media_errors':report.get('media_errors',[]),
        'secondary_evidence_errors':report.get('secondary_evidence_errors',[]),
        'current_selected_cohorts':selected,'cohorts':list(cohorts),'physics_revision':scene_registry['physics_revision'],
        'report_sha256':sha(directory/'report.json'),'scene_catalog':'scene_catalog.html',
        'trial_matrix_complete':trial_matrix_complete,'requested_motion_scope_complete':requested_motion_complete,
        'campaign_progress':progress,'campaign_status_file':'campaign_status.json'})
    print(json.dumps({'revision':revision,'cohorts':len(cohorts),'audited_runs':sum(map(len,cohorts.values())),'rejected':len(rejected),'media_errors':len(report.get('media_errors',[]))}),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path('study/tactile_navigation_restart'))
    parser.add_argument('--videos',action='store_true');parser.add_argument('--fps',type=float,default=20)
    parser.add_argument('--warm-cache',action='store_true');parser.add_argument('--watch-seconds',type=float,default=0)
    args=parser.parse_args()
    if args.warm_cache:warm_cache(args.root,args.watch_seconds)
    else:refresh(args.root,videos=args.videos,fps=args.fps)


if __name__=='__main__':main()
