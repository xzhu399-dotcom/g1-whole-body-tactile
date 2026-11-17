"""Shared tactile information boundary and navigation-only uncertainty study.

The motion controller's IMU is untouched. ``drift`` is an explicitly synthetic
odometry/heading sensitivity condition, not a calibrated Unitree IMU model.
No object identity, world pose or world contact point is used in this module.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import numpy as np


STRATEGIES = ('whole_body', 'distal_only')
DISTAL_PARTS = frozenset(('hand', 'wrist', 'foot', 'ankle'))
ODOMETRY_SUPPORT_PARTS = frozenset((*DISTAL_PARTS, 'forearm'))
STANCE_PARTS = ODOMETRY_SUPPORT_PARTS
UNCERTAINTY_PROFILES = ('nominal', 'drift')


def anatomical_region(body_part, side, point_link_m, normal_link=None):
    """Classify torso surfaces in the G1 link's anatomical frame.

    G1 torso +X is anterior, +Y is left, +Z is superior. Normals supplied here
    are reactions *on* the robot: the outward surface direction is their
    negative. This remains anatomical when the robot crouches or crawls.
    Non-torso parts retain their original taxonomy; side is recorded separately.
    This is a coarse surface label, not physical skin area or mounting CAD.
    """
    if body_part != 'torso':
        return str(body_part)
    if normal_link is not None:
        n = -np.asarray(normal_link, dtype=float)
        if n.shape != (3,) or not np.all(np.isfinite(n)):
            raise ValueError('Expected a finite link-local reaction normal')
        norm = float(np.linalg.norm(n))
        if norm > 1e-9:
            n /= norm
            axis = int(np.argmax(np.abs(n)))
            if abs(n[axis]) >= .65:
                if axis == 0:
                    return 'chest' if n[0] > 0 else 'back'
                if axis == 1:
                    return 'torso_left' if n[1] > 0 else 'torso_right'
                return 'torso_upper' if n[2] > 0 else 'torso_lower'
    # Do not force oblique/ambiguous contacts into a chest/back claim based on
    # an arbitrary link-origin threshold. Full local coordinates remain saved.
    return 'torso_edge'


def prepare_skin(local, sensors=None):
    """Copy measured contacts, with fixed stance eligibility and anatomy.

    The native recorder keeps its original rows unchanged. In particular, the
    old prone transducer calls every upward contact support; that must not
    turn a chest/debris encounter into shared stance odometry in this study.
    """
    result = []
    for original in local:
        row = deepcopy(original)
        normal = np.asarray(row['normal_base'], dtype=float)
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError('Invalid robot-relative contact normal')
        row['is_support'] = bool(row['body_part'] in STANCE_PARTS and normal[2] >= .7)
        link_normal = row.get('normal_link')
        if sensors is not None:
            bid = sensors.model.body(row['robot_link_name']).id
            rotation = sensors.shadow.xmat[bid].reshape(3, 3)
            link_normal = (rotation.T @ normal).tolist()
            row['normal_link'] = link_normal
        row['anatomical_region'] = anatomical_region(
            row['body_part'], row['side'], row['point_link_m'], link_normal)
        result.append(row)
    return result


def support_skin(records):
    """Fixed common stance channel, independent of experimental strategy."""
    return [deepcopy(row) for row in records
            if row['body_part'] in STANCE_PARTS and row['is_support']]


def filter_skin(records, strategy):
    """Mask before all navigation, geometry, pose corrections and reflexes.

    Distal-only is not an all-tactile-off condition. Physical collisions and
    logging are unchanged, and the separate fixed stance channel stays common.
    """
    if strategy not in STRATEGIES:
        raise ValueError('Unknown tactile strategy: '+str(strategy))
    return [deepcopy(row) for row in records
            if strategy == 'whole_body' or row['body_part'] in DISTAL_PARTS]


@dataclass(frozen=True)
class NavigationNoise:
    heading_bias_std_rad_s: float = .002
    heading_bias_walk_std_rad_s_sqrt_s: float = .0002
    heading_rate_white_std_rad_s: float = .003
    translation_scale_std: float = .03
    lateral_slip_bias_std_m_s: float = .002


class NavigationUncertainty:
    """Matched synthetic drift on derived navigation increments only.

    Seeded draws are independent of tactile condition, contact counts, world
    geometry and the input increment. Matched runs share the same noise prefix.
    The packet never contains the realized bias or the clean input increment.
    ``nominal`` leaves every numerical odometry field exactly unchanged.
    """
    def __init__(self, seed=1, profile='nominal', config=None):
        if profile not in UNCERTAINTY_PROFILES:
            raise ValueError('Unknown navigation uncertainty profile')
        self.profile = profile
        self.config = config or NavigationNoise()
        self.rng = np.random.default_rng(seed)
        self.heading_bias = float(self.rng.normal(0., self.config.heading_bias_std_rad_s))
        self.scale = float(self.rng.normal(0., self.config.translation_scale_std))
        self.lateral_bias = float(self.rng.normal(0., self.config.lateral_slip_bias_std_m_s))
        self.bias_walk = 0.
        self.previous_time = None
        self.elapsed = 0.
        self.travel = 0.

    def contract(self):
        return {'profile': self.profile, 'scope': 'navigation_increment_only',
                'changes_low_level_imu': False, 'changes_physics': False,
                'nominal_is_numeric_identity': True,
                'parameters': asdict(self.config) if self.profile == 'drift' else {},
                'calibration': 'Prespecified synthetic sensitivity values; not measured Unitree hardware specifications',
                'mask_pairing': 'Same seed and sampled time grid give the same disturbance prefix in both tactile modes',
                'covariance_scope': 'Conservative marginal growth for correlated bias; this is not a calibrated bias-state filter'}

    def apply_increment(self, time_s, increment):
        time_s = float(time_s)
        if not math.isfinite(time_s) or (self.previous_time is not None and time_s <= self.previous_time):
            raise ValueError('Navigation uncertainty expects strictly increasing finite sample times')
        dt = float(increment['dt_s'])
        if not math.isfinite(dt) or dt < 0.:
            raise ValueError('Invalid odometry time increment')
        if self.previous_time is not None and abs((time_s-self.previous_time)-dt) > 1e-7:
            raise ValueError('Odometry duration differs from sensor sample spacing')
        self.previous_time = time_s
        result = deepcopy(increment)
        if self.profile == 'nominal':
            return result
        old_elapsed = self.elapsed
        self.elapsed += dt
        cfg = self.config
        self.bias_walk += float(self.rng.normal(0., cfg.heading_bias_walk_std_rad_s_sqrt_s*math.sqrt(dt)))
        rate_white = float(self.rng.normal(0., cfg.heading_rate_white_std_rad_s))
        result['delta_yaw_rad'] += dt*(self.heading_bias+self.bias_walk+rate_white)
        delta = np.asarray(result['delta_body_xy_m'], dtype=float)
        if delta.shape != (2,) or not np.all(np.isfinite(delta)):
            raise ValueError('Invalid navigation translation increment')
        delta *= 1.+self.scale
        delta[1] += self.lateral_bias*dt
        result['delta_body_xy_m'] = delta.tolist()
        # Bias variance is temporally correlated; use the increase in its
        # integrated marginal variance, not independent per-frame bias samples.
        integrated_bias_variance = cfg.heading_bias_std_rad_s**2*(self.elapsed**2-old_elapsed**2)
        walk_variance = cfg.heading_bias_walk_std_rad_s_sqrt_s**2*(self.elapsed**3-old_elapsed**3)/3.
        result['yaw_std_rad'] = math.sqrt(float(result['yaw_std_rad'])**2 + integrated_bias_variance + walk_variance
                                         +(cfg.heading_rate_white_std_rad_s*dt)**2)
        result['translation_std_m'] = math.sqrt(float(result['translation_std_m'])**2
            +(cfg.translation_scale_std*float(np.linalg.norm(delta)))**2
            +cfg.lateral_slip_bias_std_m_s**2*(self.elapsed**2-old_elapsed**2))
        self.travel += float(np.linalg.norm(delta))
        result['estimated_travel_m'] = self.travel
        result['navigation_uncertainty'] = {'profile': self.profile, 'scope': 'navigation_increment_only',
            'bias_realization_available': False, 'low_level_imu_unchanged': True}
        return result
