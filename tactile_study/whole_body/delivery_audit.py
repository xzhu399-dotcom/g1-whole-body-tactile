"""Independent whole-body release matrix, media provenance and link checks."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
from pathlib import Path
from ..uncertain_map.delivery_audit import local_links,decode_video
from . import reporting as report
from .analysis import read
from .visuals import PART_VIEWS,SUPPORT_VIEWS


def audit(root=report.DEFAULT_ROOT):
    root=Path(root).resolve();errors=[];videos={};body_maps={}
    state=read(root/'refresh_state.json');data=read(root/state['report']);latest=read(root/'latest_results.json')
    if state['status']!='complete' or not state['matrix_complete'] or not state['drift_matrix_complete']:errors.append('Publication is incomplete')
    if state['revision']!=latest['revision'] or data['revision']!=state['revision']:errors.append('Publication revisions differ')
    if report.sha(root/state['report'])!=state['report_sha256']:errors.append('Report digest changed')
    if state['rejected_runs'] or state['withheld_campaigns'] or state['media_errors']:errors.append('Unresolved qualification or media failures')
    if len(data['input_audits'])!=1400 or not all(x['passed'] for x in data['input_audits']):errors.append('Expected1400 passed input audits')
    replayed=[r for r in data['input_audits'] if read(Path(r['run'])/'metrics.json')['seed']==101]
    if len(replayed)!=140 or any(r.get('saved_replay_status')!='passed' or not r.get('replay_input_digest_verified') for r in replayed):errors.append('Prespecified140 seed101 replays missing or unverified')
    for scope,groups,families,expected_pairs in (
        ('nominal',data['groups_by_mode'],report.FAMILIES,600),
        ('drift',data['drift_sensitivity']['groups_by_mode'],('W01',),100)):
        comparison=data['paired_comparison'] if scope=='nominal' else data['drift_sensitivity']['paired_comparison']
        if len(comparison['pairs'])!=expected_pairs or comparison['withheld_pairs']:errors.append(scope+' paired matrix incomplete')
        for family in families:
            priors=set()
            for mode in report.MODES:
                group=groups[mode][family];identities=[]
                if group['attempts']!=100:errors.append(f'{scope}/{family}/{mode}: not100 attempts')
                for run in group['source_runs']:
                    m=read(Path(run)/'metrics.json');identities.append((m['variant'],m['seed']))
                    if m['cohort'] not in ('measured','control') or m['strategy']!=mode or report.profile(m)!=scope:errors.append('Source cohort/mode/profile disagrees: '+run)
                    priors.add(m['public_prior_sha256'])
                expected={(v,s) for v in range(1,11) for s in report.EXPECTED_SEEDS}
                if set(identities)!=expected or len(identities)!=100:errors.append(f'{scope}/{family}/{mode}: seed/variant mismatch')
            if len(priors)!=1:errors.append(scope+'/'+family+' public prior differs across conditions')
    if data['historical_stairs']['current_attempts']!=0:errors.append('Historical W03 was pooled')
    for family in report.FAMILIES:
        try:
            record=data['videos'][family];folder=root/record['folder'];qa=read(folder/'media_qa.json');browser=read(folder/'browser_video_qa.json')
            alias=root/f'example_videos/{family}/latest_trial.mp4'
            if report.sha(alias)!=browser['delivery_sha256'] or report.sha(folder/browser['delivery'])!=browser['delivery_sha256']:raise ValueError('Video delivery digest differs')
            if any(report.sha(Path(record['source'])/name)!=value for name,value in qa['source_sha256'].items()):raise ValueError('Native video source changed')
            decoded=decode_video(alias)
            if decoded['codec'].lower() not in ('h264','avc1'):raise ValueError('Browser codec is not H.264')
            for key in ('frames','width','height','fps'):
                if abs(decoded[key]-qa['video'][key])>1e-6:raise ValueError('Full video decode differs: '+key)
            if not qa['body_geometry_fit_qa']['all_rendered_body_views_passed']:raise ValueError('Body clipping verification failed')
            if qa['origin_reconstruction_qa']['maximum_origin_error_m']>1e-4:raise ValueError('Contact coordinate mapping failed')
            camera=qa['head_camera_qa']
            if camera.get('vision_to_navigation') is not False or camera.get('software_blackout_applied') is not False:raise ValueError('Camera exclusion or actual-RGB provenance is missing')
            if read(Path(record['source'])/'metrics.json').get('camera_to_controller') is not False:raise ValueError('Source controller receives camera input')
            if report.sha(folder/camera['sample_file'])!=camera['sample_file_sha256']:raise ValueError('Camera diagnostic sample log changed')
            samples=read(folder/camera['sample_file'])
            if not samples or len(samples)!=camera['rendered_samples'] or not camera.get('actual_rgb_provenance'):raise ValueError('Actual camera diagnostics missing')
            if sum(s['cover_pixels']!=19200 for s in samples)!=camera['samples_with_noncover_pixels']:raise ValueError('Cover-visibility counts differ')
            if any(len(s['actual_rgb_sha256'])!=64 or not 0<=s['cover_pixels']<=19200 or not 0<=s['obstacle_pixels']<=19200 for s in samples):raise ValueError('Invalid camera sample provenance/counts')
            with (folder/'frame_contacts.csv').open(encoding='utf-8',newline='') as stream:frames=list(csv.DictReader(stream))
            if len(frames)!=decoded['frames']:raise ValueError('Synchronized contact frame count differs')
            for row in frames:
                t=float(row['source_time_s'])
                if not row.get('head_actual_rgb_sha256'):raise ValueError('Per-frame diagnostic RGB provenance missing')
                for key in ('oldest_contact_time_s','newest_contact_time_s'):
                    if row[key] and not t-.050001<=float(row[key])<=t+1e-9:raise ValueError('Yellow contacts violate preceding50ms window')
            videos[family]={'passed':True,**decoded,'source_run':record['source']}
            maps=latest['families'][family];directory=root/maps['immutable_surface_directory'];manifest=read(directory/'manifest.json')
            if not read(directory/'render_qa.json')['all_views_passed']:raise ValueError('Body-part geometry fit failed')
            if len(manifest['images'])!=len(PART_VIEWS)+len(SUPPORT_VIEWS)+2:raise ValueError('Missing required part images')
            for name,digest in manifest['images'].items():
                if report.sha(directory/name)!=digest:raise ValueError('Immutable body image changed: '+name)
                if report.sha(root/maps['surface_aliases'][name])!=digest:raise ValueError('Current body image differs: '+name)
            body_maps[family]={'passed':True,'individual_parts':list(PART_VIEWS),'anatomical_review':'research/ANATOMICAL_FRAME_REVIEW.json'}
            learned=root/data['learned_information_examples'][family]['folder'];lm=read(learned/'learned_information.json')
            if lm['true_pose_or_scene_geometry_loaded'] is not False:raise ValueError('Learned map uses evaluator geometry')
            forbidden={'metrics.json','model.mjb','trajectory.npz','evaluator_truth.json','native_contacts.jsonl.gz','sensor_surface_contacts.jsonl.gz'}
            if forbidden.intersection(lm['fingerprint']['source_sha256']):raise ValueError('Learned map input allowlist violated')
            if report.sha(learned/'learned_information.png')!=lm['image_sha256']:raise ValueError('Learned map image changed')
        except Exception as exc:errors.append(family+': '+str(exc))
    catalog=read(root/'current_scene_registry.json')
    if len(catalog['scenes'])!=60 or catalog['revision']!=state['revision']:errors.append('Scene registry must contain60 current variants')
    for scene in catalog['scenes']:
        try:
            image=root/scene['image'];manifest=read(image.with_suffix('.json'))
            if report.sha(image)!=manifest['image_sha256']:raise ValueError('Scene image changed')
            fit=manifest['observer_geometry_and_goal_fit']
            if fit['maximum_normalized_extent']>.75001 or not fit['includes_complete_start_and_goal_disks']:raise ValueError('Scene geometry fit failed')
        except Exception as exc:errors.append('Scene '+str(scene.get('variant'))+': '+str(exc))
    pages=[root/'index.html',root/'scene_catalog.html',root/'scene_overviews/index.html',root/'example_videos/index.html',root/'research/index.html']
    pages += [root/f'example_videos/{f}/index.html' for f in report.ALL_FAMILIES]
    pages += [root/f'body_surface_heatmaps/{f}/index.html' for f in report.FAMILIES]
    missing=[entry for path in pages for entry in local_links(path)]
    if missing:errors.append('Broken local links: '+str(missing))
    result={'schema':'whole_body_delivery_audit_v1','status':'passed' if not errors else 'failed',
        'checked_at_utc':datetime.now(timezone.utc).isoformat(),'revision':state['revision'],'errors':errors,
        'nominal_attempts':1200,'drift_attempts':200,'current_families':list(report.FAMILIES),'historical_only':['W03'],
        'video_full_decode':videos,'body_part_maps':body_maps,'local_pages_checked':len(pages),'missing_links':missing}
    report.write(root/'delivery_audit.json',result)
    return result


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=report.DEFAULT_ROOT)
    result=audit(p.parse_args().root);print(json.dumps(result,indent=2))
    if result['status']!='passed':raise SystemExit(1)
