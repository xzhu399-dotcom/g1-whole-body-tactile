"""Independent final-file checks: complete matrices, linked files and full video decode."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2

from . import reporting as report


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.references = []; self.base = None

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == 'base': self.base = attributes.get('href')
        for key in ('href', 'src', 'poster'):
            if key in attributes and tag != 'base': self.references.append(attributes[key])


def local_links(page):
    parsed = Links(); parsed.feed(Path(page).read_text(encoding='utf-8'))
    base = Path(page).parent
    if parsed.base and not urlsplit(parsed.base).scheme: base = (base/unquote(parsed.base)).resolve()
    missing = []
    for value in parsed.references:
        target = urlsplit(value)
        if target.scheme or target.netloc or not target.path: continue
        path = (base/unquote(target.path)).resolve()
        if not path.exists(): missing.append({'page': str(page), 'reference': value})
    return missing


def decode_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened(): raise ValueError('Cannot decode video: '+str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    codec = ''.join(chr((int(capture.get(cv2.CAP_PROP_FOURCC)) >> (8*i)) & 255) for i in range(4))
    frames = 0; shape = None
    while True:
        ok, frame = capture.read()
        if not ok: break
        if frame is None or frame.size == 0: raise ValueError('Empty decoded video frame')
        if shape is not None and frame.shape != shape: raise ValueError('Video frame dimensions changed')
        shape = frame.shape; frames += 1
    capture.release()
    if not frames or fps <= 0: raise ValueError('Empty or invalid-rate video')
    return {'frames': frames, 'fps': fps, 'width': shape[1], 'height': shape[0], 'codec': codec}


def audit(root=report.DEFAULT_ROOT):
    root = Path(root).resolve(); errors = []; video_results = {}; counts = {}
    state = report.read(root/'refresh_state.json')
    data = report.read(root/state['report']); latest = report.read(root/'latest_results.json')
    if report.sha(root/state['report']) != state['report_sha256']: errors.append('Current report digest changed')
    if state['status'] != 'complete': errors.append('Refresh did not finish cleanly')
    if not state['trial_matrix_complete'] or not state['control_matrix_complete']: errors.append('Measured matrices incomplete')
    if state['withheld_pairs'] or state['rejected_runs']: errors.append('Unresolved evidence or pair rejection')
    if state.get('media_errors') or state.get('in_progress_runs'): errors.append('Media errors or unfinished runs remain')
    if latest['revision'] != state['revision']: errors.append('Latest aliases point to another report revision')
    for mode in report.MODES:
        counts[mode] = {}
        for family in report.FAMILIES:
            group = data['groups_by_mode'][mode][family]
            counts[mode][family] = {'attempts': group['attempts'], 'successes': group.get('successes', 0)}
            variants = {int(key): value for key, value in group['variant_attempts'].items()}
            if set(variants) != set(range(1, 11)) or min(variants.values(), default=0) < 10:
                errors.append(mode+' '+family+' does not contain ten variants with at least ten attempts each')
            if group['attempts'] != sum(variants.values()): errors.append(mode+' '+family+' variant/attempt counts disagree')
    total_active = sum(row['attempts'] for row in counts['active_touch'].values())
    total_control = sum(row['attempts'] for row in counts['navigation_skin_off'].values())
    if total_active != state['active_attempts'] or total_control != state['control_attempts']:
        errors.append('Current report/state attempt counts disagree')
    if state['paired_attempts'] != total_active or total_active != total_control:
        errors.append('Current attempts do not form a complete paired matrix')
    for family in report.FAMILIES:
        proof = data['shared_prior_audit'][family]
        expected = sum(counts[mode][family]['attempts'] for mode in report.MODES)
        if not proof['shared_across_selected_runs'] or len(proof['canonical_prior_hashes']) != 1 or proof['attempts_checked'] != expected:
            errors.append(family+' shared prior proof does not cover every current trial')
    if len(data['input_audits']) != total_active+total_control or not all(row['passed'] for row in data['input_audits']):
        errors.append('Saved-input audit failed or does not cover every current trial')
    for family in report.FAMILIES:
        try:
            video = data['videos'][family]; folder = root/video['folder']
            qa, browser = report.read(folder/'media_qa.json'), report.read(folder/'browser_video_qa.json')
            alias = root/f'example_videos/{family}/latest_trial.mp4'
            if report.sha(folder/browser['delivery']) != browser['delivery_sha256']:
                raise ValueError('Immutable delivery digest differs from audited video')
            if report.sha(alias) != browser['delivery_sha256']: raise ValueError('Video alias digest differs from audited delivery')
            decoded = decode_video(alias)
            if decoded['codec'].lower() not in ('h264', 'avc1'): raise ValueError('Delivery is not H.264')
            expected = qa['video']
            for key in ('frames', 'width', 'height'):
                if decoded[key] != expected[key]: raise ValueError('Decoded '+key+' differs from source QA')
            if abs(decoded['fps']-expected['fps']) > 1e-6: raise ValueError('Video rate changed')
            if not qa['body_geometry_fit_qa']['all_rendered_body_views_passed']: raise ValueError('Body view clipping QA failed')
            if qa['origin_reconstruction_qa']['maximum_origin_error_m'] > 1e-4: raise ValueError('Contact coordinate reconstruction failed')
            if not qa['head_camera_qa']['all_rendered_frames_fully_covered']: raise ValueError('Rendered head camera not fully covered')
            with (folder/'frame_contacts.csv').open(encoding='utf-8', newline='') as stream:
                frames = list(csv.DictReader(stream))
            if len(frames) != decoded['frames']: raise ValueError('Video/frame-log count mismatch')
            for row in frames:
                t = float(row['source_time_s'])
                for key in ('oldest_contact_time_s', 'newest_contact_time_s'):
                    if row[key] and not t-.050001 <= float(row[key]) <= t+1e-9: raise ValueError('Contact marks violate trailing50ms timing')
            video_results[family] = {'passed': True, **decoded, 'source_run': video['source']}
            aliases = latest['families'][family]['surface_aliases']
            archive = root/latest['families'][family]['immutable_surface_directory']
            for original, destination in aliases.items():
                if report.sha(archive/original) != report.sha(root/destination): raise ValueError('Surface-map alias differs: '+destination)
            for part in report.shared.PARTS:
                if not (root/f'body_surface_heatmaps/{family}/latest_part_{part}.png').is_file(): raise ValueError('Missing body-part map: '+part)
            learning = data['learned_information_examples'][family]
            learned = root/learning['folder']; manifest = report.read(learned/'learned_information.json')
            if manifest['true_pose_or_scene_geometry_loaded'] is not False: raise ValueError('Learned-information figure contains evaluator geometry')
            forbidden = {'evaluator_truth.json', 'trajectory.npz', 'metrics.json', 'model.mjb', 'native_contacts.jsonl.gz'}
            if forbidden.intersection(manifest['fingerprint']['source_sha256']): raise ValueError('Learned-map input allowlist violated')
            if report.sha(learned/'learned_information.png') != manifest['image_sha256']: raise ValueError('Learned-map image changed')
        except Exception as error:
            errors.append(family+': '+str(error))
    catalog = report.read(root/'current_scene_registry.json')
    if len(catalog['scenes']) != 70: errors.append('Scene registry does not contain70 realized variants')
    for scene in catalog['scenes']:
        image = root/scene['image']; manifest = report.read(image.with_suffix('.json'))
        if report.sha(image) != manifest['image_sha256']: errors.append('Scene image changed: '+str(image))
        fit = manifest.get('observer_geometry_and_goal_fit', {})
        if not fit.get('includes_complete_start_and_goal_disks') or fit.get('maximum_normalized_extent', 1.) > .75001:
            errors.append('Scene framing did not verify complete start/goal markers: '+str(image))
    pages = [root/'index.html', root/'scene_catalog.html', root/'scene_overviews/index.html', root/'research/index.html',
             root/'example_videos/index.html', (root/state['report']).parent/'index.html']
    pages += [root/f'example_videos/{family}/index.html' for family in report.FAMILIES]
    pages += [root/f'body_surface_heatmaps/{family}/index.html' for family in report.FAMILIES]
    missing = [error for page in pages for error in local_links(page)]
    if missing: errors.append('Missing local HTML references')
    # Independent latest-image equality; source figures remain immutable.
    for source, alias in [(data['current']['figure'], 'contact_rate_images/latest_contact_rates.png'),
                          (data['comparison_figure'], 'contact_rate_images/latest_tactile_comparison.png')]:
        if report.sha(root/source) != report.sha(root/alias): errors.append('Current rate-image alias differs')
    result = {'passed': not errors, 'revision': state['revision'], 'checked_utc': datetime.now(timezone.utc).isoformat(),
              'matrices': counts, 'validated_paired_attempts': state['paired_attempts'], 'video_full_decodes': video_results,
              'scene_images_checked': len(catalog['scenes']), 'local_pages_checked': len(pages),
              'missing_local_references': missing, 'errors': errors}
    report.write(root/'delivery_audit.json', result)
    print(result, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=report.DEFAULT_ROOT)
    arguments = parser.parse_args()
    if not audit(arguments.root)['passed']: raise SystemExit(1)
