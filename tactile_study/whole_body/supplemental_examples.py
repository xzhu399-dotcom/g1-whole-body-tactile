"""Immutable, selected successful chest/back cue examples from recorded trials.

These supplements do not replace the main representative examples or estimate
typical performance. Rendering restores recorded states; it runs no physics.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import html
import json
from pathlib import Path

import cv2
from . import media, common
from ..restart.browser_video import ensure_browser_video
from ..uncertain_map.cache_lock import run_cache_lock
from ..uncertain_map.campaign_status import load_status

CAMPAIGN = 'runs/low_whole_body_nominal_v01'
CASES = (
    ('C03-V08-S107-whole_body', 'chest', 'chest_contact_requests_neutral_posture_and_detour'),
    ('C01-V10-S109-whole_body', 'back', 'back_contact_requests_lower_back_envelope'),
)
DEFAULT_ROOT = Path(__file__).resolve().parents[2]/'study/tactile_navigation_whole_body'
SELECTION = ('Selected successful cases that demonstrate recorded body-cue responses. '
             'They are not typical trials or isolated evidence of one patch\'s causal value. '
             'The paired distal-only trials failed; aggregate low-task completion was54/300 in each condition.')
STYLE = ('body{max-width:1500px;margin:28px auto;padding:0 24px;font:18px/1.5 system-ui;'
         'color:#203b4d;background:#edf3f6}section{background:white;padding:22px;margin:20px 0}'
         'video,img{width:100%;max-width:100%}.note{background:#fff0d5;padding:16px}'
         'button{font:inherit;padding:8px 12px;cursor:pointer}code{overflow-wrap:anywhere}')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return media.sha(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    content = json.dumps(value, indent=2)+'\n'
    if path.exists():
        if read(path) != value:
            raise ValueError('Immutable supplemental record differs: '+str(path))
        return
    path.write_text(content, encoding='utf-8')


def renderer_sources():
    package = Path(__file__).parents[1]
    names = ('whole_body/media.py', 'whole_body/common.py', 'whole_body/analysis.py',
             'whole_body/supplemental_examples.py', 'contact_body_media.py',
             'realistic.py', 'restart/browser_video.py')
    return {name: sha(package/name) for name in names}


def verify_qa(run, folder):
    qa, browser = read(folder/'media_qa.json'), read(folder/'browser_video_qa.json')
    if read(folder/'render_status.json').get('status') != 'complete':
        raise ValueError('Incomplete recorded media')
    if any(sha(run/name) != digest for name, digest in qa['source_sha256'].items()):
        raise ValueError('Recorded media source changed')
    if qa['origin_reconstruction_qa']['maximum_origin_error_m'] > 1e-4:
        raise ValueError('Native body-local contact reconstruction failed')
    if not qa['body_geometry_fit_qa']['all_rendered_body_views_passed']:
        raise ValueError('Articulated body camera clipping check failed')
    camera = qa['head_camera_qa']
    if camera.get('vision_to_navigation') is not False or camera.get('software_blackout_applied') is not False:
        raise ValueError('Use the corrected diagnostic-RGB camera adapter')
    if not camera.get('actual_rgb_provenance') or sha(folder/camera['sample_file']) != camera['sample_file_sha256']:
        raise ValueError('Actual diagnostic camera provenance missing')
    if browser['status'] != 'passed' or browser['delivery_video']['fourcc'].lower() not in ('avc1', 'h264'):
        raise ValueError('Browser H.264 full-decode check failed')
    if sha(folder/browser['delivery']) != browser['delivery_sha256']:
        raise ValueError('H.264 delivery changed')
    if browser['delivery_video']['decoded_frames'] != qa['video']['frames']:
        raise ValueError('Rendered and browser frame counts differ')
    return qa, browser


def cue_frame(run, folder, region, event, browser):
    with (folder/'frame_contacts.csv').open(encoding='utf-8', newline='') as stream:
        frames = list(csv.DictReader(stream))
    t = float(event['time_s'])
    candidates = [f for f in frames if t-1e-8 <= float(f['source_time_s']) <= t+.050001]
    if not candidates:
        raise ValueError('No video frame can show the event within its causal contact window')
    frame = min(candidates, key=lambda f:float(f['source_time_s']))
    rendered_t = float(frame['source_time_s']); native = []
    with gzip.open(run/'sensor_surface_contacts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['time_s'] > rendered_t+1e-9:
                break
            if row['normal_force_n'] < 1 or row['time_s'] < rendered_t-.050001:
                continue
            anatomical = common.anatomical_region(row['body_part'], row['side'],
                          row['point_body_local_m'], row.get('normal_body_local'))
            if anatomical == region:
                native.append({key:row[key] for key in ('time_s', 'step', 'body_part', 'side',
                              'body_name', 'point_body_local_m', 'normal_body_local', 'normal_force_n')})
    if not native or 'torso/' not in frame['body_regions']:
        raise ValueError('Chosen cue frame lacks the stated native torso contact')
    number = int(frame['frame']); capture = cv2.VideoCapture(str(folder/browser['delivery']))
    capture.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, rgb = capture.read(); next_frame = int(capture.get(cv2.CAP_PROP_POS_FRAMES)); capture.release()
    if not ok or next_frame != number+1:
        raise ValueError('Could not extract exact decoded cue frame')
    image = folder/'cue_frame.png'
    if image.exists():
        raise ValueError('Cue still already exists without a completed supplemental manifest')
    if not cv2.imwrite(str(image), rgb):
        raise ValueError('Could not save decoded cue frame')
    return {'event_time_s':t, 'video_frame':number,
            'video_time_s':number/browser['delivery_video']['fps'], 'rendered_source_time_s':rendered_t,
            'native_region_records_in_preceding_50ms':native,
            'yellow_pixel_counts_all_regions':[int(frame['view1_yellow_pixels']),int(frame['view2_yellow_pixels'])],
            'image':'cue_frame.png', 'image_sha256':sha(image),
            'interpretation':'Exact decoded full-frame still; yellow includes all physical contacts, including stance. Native records verify the stated region is in its trailing50ms evidence window.'}


def stage_case(root, run_id, region, event_kind, fps, revision, dependencies):
    run = root/CAMPAIGN/run_id; metrics = read(run/'metrics.json')
    audit = read(run/'audit.json')
    if (audit['status'] != 'passed' or not metrics['success'] or metrics['cohort'] != 'measured'
            or metrics['strategy'] != 'whole_body' or metrics['uncertainty_profile'] != 'nominal'
            or metrics['camera_to_controller'] is not False or metrics['runtime_world_pose_to_navigation'] is not False):
        raise ValueError('Supplemental selection is not a qualified blind measured success')
    events = [e for e in read(run/'navigation_events.json') if e.get('tactile_triggered')
              and e['kind'] == event_kind and region in e.get('source_regions', [])]
    if not events:
        raise ValueError('Requested body-cue decision is absent')
    pair = run.with_name(run_id.replace('-whole_body', '-distal_only')); paired = read(pair/'metrics.json')
    for key in ('model_sha256', 'public_prior_sha256', 'initial_actual_pose_evaluator_only', 'pairing_protocol_id'):
        if metrics[key] != paired[key]:
            raise ValueError('Supplemental paired-control mismatch: '+key)
    if paired['success'] or paired['strategy'] != 'distal_only' or read(pair/'audit.json')['status'] != 'passed':
        raise ValueError('Expected an audited failed paired distal trial')
    files = ('model.mjb', 'trajectory.npz', 'metrics.json', 'native_contacts.jsonl.gz',
             'sensor_surface_contacts.jsonl.gz', 'navigation.jsonl.gz', 'navigation_events.json', 'audit.json')
    recipe = {'schema':'supplemental_body_cue_recipe_v1', 'run_id':run_id, 'region':region,
              'event_kind':event_kind, 'fps':fps, 'revision':revision,
              'source_sha256':{name:sha(run/name) for name in files}, 'render_sources':dependencies}
    key = fingerprint(recipe)
    folder = root/'example_videos/body_cue_cases'/f'{run_id}__media_{dependencies["whole_body/media.py"][:8]}__{key[:12]}'
    with run_cache_lock(root, folder):
        manifest_path = folder/'supplemental_case.json'
        if manifest_path.exists():
            previous = read(manifest_path)
            if previous['fingerprint'] != recipe:
                raise ValueError('Immutable case recipe differs')
            verify_qa(run, folder)
            if sha(folder/previous['cue_frame']['image']) != previous['cue_frame']['image_sha256']:
                raise ValueError('Immutable cue still changed')
            return previous
        if folder.exists() and not (folder/'media_qa.json').exists():
            raise ValueError('Partial render preserved; use a fresh --render-revision')
        media.render(run, folder, fps=fps)
        browser = ensure_browser_video(folder)
        qa, browser = verify_qa(run, folder)
        if renderer_sources() != dependencies:
            raise ValueError('Renderer dependencies changed during generation')
        cue = cue_frame(run, folder, region, events[0], browser)
        record = {'schema':'supplemental_body_cue_case_v1', 'status':'passed',
                  'source_campaign':CAMPAIGN, 'source_run':run.relative_to(root).as_posix(),
                  'run_id':run_id, 'family_id':metrics['family_id'], 'condition':'whole_body',
                  'uncertainty_profile':'nominal', 'cohort':'measured', 'completed':True,
                  'protocol_sha256':metrics['protocol_sha256'], 'selected_region':region,
                  'selection':SELECTION, 'events':events, 'cue_frame':cue,
                  'paired_distal':{'source_run':pair.relative_to(root).as_posix(), 'completed':False,
                       'termination_reason':paired['termination_reason'], 'metrics_sha256':sha(pair/'metrics.json')},
                  'folder':folder.relative_to(root).as_posix(), 'fingerprint':recipe,
                  'native_audit':audit, 'origin_qa':qa['origin_reconstruction_qa'],
                  'body_fit_qa':qa['body_geometry_fit_qa'], 'camera_qa':qa['head_camera_qa'],
                  'browser_qa':browser, 'media_qa_sha256':sha(folder/'media_qa.json'),
                  'frame_contacts_sha256':sha(folder/'frame_contacts.csv'),
                  'physics_rerun':False, 'generated_utc':datetime.now(timezone.utc).isoformat()}
        write_new(manifest_path, record)
        return record


def build(root=DEFAULT_ROOT, *, fps=20, render_revision='v1'):
    root = Path(root).resolve(); campaign = root/CAMPAIGN
    qualification = load_status(root)['campaigns'].get(campaign.name, {})
    if qualification.get('status') != 'validated':
        raise ValueError('Source campaign is not scientifically qualified')
    dependencies = renderer_sources()
    cases = [stage_case(root, *case, fps, render_revision, dependencies) for case in CASES]
    collection_key = fingerprint({'cases':[fingerprint(c['fingerprint']) for c in cases], 'selection':SELECTION})
    folder = root/'example_videos/body_cue_cases/collections'/collection_key[:16]
    manifest_path = folder/'manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest['case_fingerprints'] != [fingerprint(c['fingerprint']) for c in cases]:
            raise ValueError('Immutable collection differs')
        return manifest_path
    folder.mkdir(parents=True, exist_ok=False)
    cards=[]
    for index, case in enumerate(cases):
        local = '../../'+Path(case['folder']).name
        cue=case['cue_frame']; video=f'{local}/{case["browser_qa"]["delivery"]}'
        title=f'{case["family_id"]}: selected successful {case["selected_region"]} cue'
        cards.append(f'<section><h2>{html.escape(title)}</h2><p><code>{case["run_id"]}</code>. '
                     f'Actual cue at {cue["event_time_s"]:.2f}s. The paired distal trial failed.</p>'
                     f'<video id="case{index}" controls preload="metadata" poster="{local}/cue_frame.png" src="{video}"></video>'
                     f'<p><button onclick="document.getElementById(\'case{index}\').currentTime={cue["video_time_s"]};document.getElementById(\'case{index}\').play()">Jump to {case["selected_region"]} cue</button> '
                     f'<a href="{local}/supplemental_case.json">Source, cue and full-decode checks</a></p>'
                     f'<p>Recorded decision: <code>{html.escape(case["events"][0]["kind"])}</code>. '
                     'Yellow includes all measured contacts and ordinary stance. Camera RGB is diagnostic only; navigation never receives it.</p></section>')
    body='<h1>Selected successful chest and back responses</h1><p class="note">'+html.escape(SELECTION)+'</p>'
    body+='<p>This immutable collection belongs to '+html.escape(CAMPAIGN)+'. Check the main report for current cohort selection; retain this page as archived evidence if that cohort is superseded.</p>'+''.join(cards)
    (folder/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Recorded body-cue examples</title><style>'+STYLE+'</style>'+body+'</html>',encoding='utf-8')
    manifest={'schema':'supplemental_body_cue_collection_v1','status':'passed','source_campaign':CAMPAIGN,
              'selection':SELECTION,'condition':'whole_body','uncertainty_profile':'nominal',
              'page':(folder/'index.html').relative_to(root).as_posix(),
              'page_sha256':sha(folder/'index.html'), 'case_fingerprints':[fingerprint(c['fingerprint']) for c in cases],
              'cases':[{key:c[key] for key in ('run_id','family_id','selected_region','folder','condition','uncertainty_profile','protocol_sha256','events','cue_frame','paired_distal','origin_qa','body_fit_qa','camera_qa','browser_qa','media_qa_sha256')} for c in cases],
              'case_manifests':{c['folder']+'/supplemental_case.json':sha(root/c['folder']/'supplemental_case.json') for c in cases},
              'renderer_sources':dependencies,'physics_rerun':False,'generated_utc':datetime.now(timezone.utc).isoformat()}
    write_new(manifest_path,manifest)
    return manifest_path


def for_report(root, selected_cohorts):
    """Return current-source supplements, or label an older collection archived."""
    root=Path(root).resolve(); candidates=[]
    for path in (root/'example_videos/body_cue_cases/collections').glob('*/manifest.json'):
        value=read(path)
        if value.get('status')!='passed':continue
        if sha(root/value['page'])!=value['page_sha256']:raise ValueError('Supplement page changed')
        if any(sha(root/name)!=digest for name,digest in value['case_manifests'].items()):raise ValueError('Supplement case manifest changed')
        campaign=Path(value['source_campaign']).name
        current=all(selected_cohorts.get(c['condition'],{}).get(c['family_id']) ==
                    '__'.join((campaign,c['uncertainty_profile'],'measured',c['condition'],c['protocol_sha256'][:12])) for c in value['cases'])
        status='current' if current else 'archived'
        candidates.append((current,path.stat().st_mtime_ns,{'status':status,'page':value['page'],
            'manifest':path.relative_to(root).as_posix(),'manifest_sha256':sha(path),
            'source_campaign':value['source_campaign'],'selection':value['selection']}))
    return max(candidates,key=lambda x:x[:2])[2] if candidates else None


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);parser.add_argument('--fps',type=float,default=20)
    parser.add_argument('--render-revision',default='v1',help='Fresh value preserves a failed/incomplete media attempt')
    args=parser.parse_args();print(build(args.root,fps=args.fps,render_revision=args.render_revision),flush=True)
