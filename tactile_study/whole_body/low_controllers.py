"""Bounded, physical torso residuals on the existing learned crawl policy.

The gait checkpoint is unchanged. Waist pitch is a local joint-PD target, not a
root-pose assignment; it must pass separate transfer/motor qualification.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np

from tactile_study.restart.controllers.crawl import CrawlController


class BodyAwareCrawlController(CrawlController):
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.waist_index = self.actual_names.index('waist_pitch_joint')
        self.requested_torso_pitch = self.torso_pitch = 0.
        self.torso_pitch_rate = .12
        actuator = self.actuators[self.waist_index]
        model.actuator_forcelimited[actuator] = 1
        model.actuator_forcerange[actuator] = [-50., 50.]

    def reset(self, data, **kwargs):
        super().reset(data, **kwargs)
        self.requested_torso_pitch = self.torso_pitch = 0.

    def set_torso_pitch(self, value=0.):
        self.requested_torso_pitch = float(np.clip(value, -.12, .08))

    def apply_control(self, data):
        super().apply_control(data)
        index = self.waist_index
        data.ctrl[self.actuators[index]] = np.clip(self.target[index] + self.torso_pitch,
                                                  *self.bounds[index])

    def step(self, data, before_step=None):
        self.torso_pitch += float(np.clip(self.requested_torso_pitch-self.torso_pitch,
                                          -self.dt*self.torso_pitch_rate,
                                          self.dt*self.torso_pitch_rate))
        super().step(data, before_step=before_step)

    def audit(self):
        return {**super().audit(), 'whole_body_residual_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'torso_pitch_target_range_rad': [-.12, .08], 'torso_pitch_rate_rad_s': self.torso_pitch_rate,
                'torso_pitch_actuator_limit_nm': 50.,
                'torso_residual_scope': 'Physical waist-pitch position target; source crawl policy does not observe this added waist DOF; separate motor qualification required',
                'global_pose_input': False, 'vision_input': False, 'runtime_qpos_assignment': False}


GUARD_PROFILES = {'compact_a': (-.18, .72), 'compact_b': (-.45, .95),
                  'compact_c': (-.65, 1.05), 'reference': (-.65, .65)}


def body_guard_targets(time_s, profile='compact_b'):
    """Compact bilateral arm guard; hands do not shield every leading surface."""
    fraction = float(np.clip((time_s-2.)/3., 0., 1.))
    shoulder_pitch, elbow = GUARD_PROFILES[profile]
    result = {}
    for side, sign in (('left', 1.), ('right', -1.)):
        defaults = {'shoulder_pitch': .35, 'shoulder_roll': .18*sign,
                    'shoulder_yaw': 0., 'elbow': .87,
                    'wrist_roll': 0., 'wrist_pitch': 0., 'wrist_yaw': 0.}
        for joint, target in (('shoulder_pitch', shoulder_pitch), ('shoulder_roll', .28*sign),
                              ('shoulder_yaw', 0.), ('elbow', elbow),
                              ('wrist_roll', 0.), ('wrist_pitch', 0.), ('wrist_yaw', 0.)):
            result[f'{side}_{joint}_joint'] = defaults[joint]+(target-defaults[joint])*fraction
    return result
