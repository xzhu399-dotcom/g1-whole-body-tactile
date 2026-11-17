"""Create verified H.264 delivery copies without changing recorded render assets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'Cannot decode video: {path}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    codec_id = int(capture.get(cv2.CAP_PROP_FOURCC))
    codec = ''.join(chr((codec_id >> (8 * i)) & 255) for i in range(4))
    frames = 0
    dimensions = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            current = [int(frame.shape[1]), int(frame.shape[0])]
            if dimensions is not None and current != dimensions:
                raise ValueError(f'Changing video dimensions: {path}')
            dimensions = current
            frames += 1
    finally:
        capture.release()
    if not frames or fps <= 0 or frames != reported:
        raise ValueError(f'Incomplete decode of {path}: {frames}/{reported} frames')
    return {'decoded_frames': frames, 'fps': fps, 'dimensions': dimensions,
            'fourcc': codec, 'duration_s': frames / fps}


def ensure_browser_video(archive: Path) -> dict:
    """Return a codec/geometry/frame-count audit; do not rewrite the source MP4."""
    archive = Path(archive)
    source = archive / 'contact_body.mp4'
    destination = archive / 'contact_body_browser.mp4'
    audit_path = archive / 'browser_video_qa.json'
    source_hash = digest(source)
    if destination.exists() and audit_path.exists():
        previous = json.loads(audit_path.read_text(encoding='utf-8'))
        if (previous.get('status') == 'passed'
                and previous.get('source_sha256') == source_hash
                and previous.get('delivery_sha256') == digest(destination)):
            return previous
        raise ValueError(f'Existing delivery provenance differs: {archive}')
    temporary = archive / 'contact_body_browser.pending.mp4'
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    command = [executable, '-hide_banner', '-loglevel', 'error', '-y',
               '-i', str(source), '-map', '0:v:0', '-an', '-c:v', 'libx264',
               '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'fast',
               '-threads', '2', '-movflags', '+faststart', str(temporary)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('FFmpeg conversion failed: ' + result.stderr[-3000:])
    original, delivery = inspect_video(source), inspect_video(temporary)
    for key in ('decoded_frames', 'dimensions'):
        if original[key] != delivery[key]:
            raise ValueError(f'Transcoding changed {key}: {archive}')
    if abs(original['fps'] - delivery['fps']) > 1e-6:
        raise ValueError(f'Transcoding changed playback rate: {archive}')
    if delivery['fourcc'] not in ('avc1', 'h264', 'H264'):
        raise ValueError(f'Unexpected delivery codec: {delivery["fourcc"]}')
    temporary.replace(destination)
    record = {'status': 'passed', 'source': source.name,
              'source_sha256': source_hash, 'delivery': destination.name,
              'delivery_sha256': digest(destination), 'source_video': original,
              'delivery_video': delivery,
              'conversion': 'H.264 / yuv420p / CRF18 / faststart; no crop, scale, timing or overlays changed',
              'compression': 'Lossy browser delivery copy; original mp4v recording preserved',
              'contact_coordinates': 'Unchanged from source media_qa.json; only the video codec is converted',
              'imageio_ffmpeg_version': imageio_ffmpeg.__version__,
              'converter_source_sha256': digest(Path(__file__))}
    audit_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    arguments = parser.parse_args()
    print(json.dumps(ensure_browser_video(arguments.archive), indent=2))
