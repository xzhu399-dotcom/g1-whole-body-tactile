"""Read-only G1 anatomical-frame check for chest/back image interpretation."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from ..uncertain_map.walking_scenes import build_walking_scene
from .common import anatomical_region


def main():
    model, data, _ = build_walking_scene('W01', 1)
    torso = model.body('torso_link').id
    rotation = data.xmat[torso].reshape(3, 3)
    origin = data.xpos[torso]
    camera = model.camera('head_camera').id
    forward = rotation.T @ (-data.cam_xmat[camera].reshape(3, 3)[:, 2])
    left = rotation.T @ (data.xpos[model.body('left_shoulder_pitch_link').id]-origin)
    right = rotation.T @ (data.xpos[model.body('right_shoulder_pitch_link').id]-origin)
    up = rotation.T @ np.array([0., 0., 1.])
    assert forward[0] > .95 and abs(forward[1]) < 1e-8
    assert left[1] > .09 and right[1] < -.09
    assert up[2] > .99
    expected = {'chest': [-1,0,0], 'back': [1,0,0], 'torso_left': [0,-1,0],
                'torso_right': [0,1,0], 'torso_upper': [0,0,-1], 'torso_lower': [0,0,1]}
    for region, reaction in expected.items():
        assert anatomical_region('torso', 'center', [0,0,0], reaction) == region
    root = Path(__file__).resolve().parents[2]
    result = {'status': 'passed', 'utc': datetime.now(timezone.utc).isoformat(),
        'camera_forward_in_torso_frame': forward.tolist(),
        'left_shoulder_relative_to_torso_m': left.tolist(),
        'right_shoulder_relative_to_torso_m': right.tolist(),
        'neutral_gravity_up_in_torso_frame': up.tolist(),
        'anatomical_axes': {'+X': 'anterior/chest', '-X': 'posterior/back', '+Y': 'left', '+Z': 'superior'},
        'reaction_normals_for_regions': expected,
        'source_sha256': {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(__file__).with_name('common.py'),
                         root/'tactile_study/restart/scenes.py')},
        'scope': 'Offline neutral G1 frame convention, checked against the calibrated head-camera forward axis and bilateral shoulder positions. Camera data are not navigation inputs. Kinematic rotation invariance and prone chest support exclusion have separate common-module tests.'}
    destination = root/'study/tactile_navigation_whole_body/research/ANATOMICAL_FRAME_REVIEW.json'
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
