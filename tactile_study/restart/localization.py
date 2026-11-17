"""Prior-map localization from proprioceptive increments and body-local touch.

This module intentionally has no simulator or image import.  Its planar belief
is not an SE(3) estimator: gravity alignment and base height must be supplied by
an inertial/stance-kinematic estimator, never by the simulator's floating base.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
        raise ValueError(f'{label} must be finite')
    return float(value)


def _vector(value, count, label):
    if len(value) != count:
        raise ValueError(f'{label} requires {count} coordinates')
    return tuple(_number(v, label) for v in value)


def wrap_angle(value):
    return (np.asarray(value) + np.pi) % (2*np.pi) - np.pi


def _rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass(frozen=True)
class LocalContact:
    """Measured robot-local skin data, without a counterpart identity.

    point_base_m and normal_base use a gravity-aligned pelvis frame: X/Y rotate
    with body yaw, but roll/pitch have already been removed using the IMU.
    taxel_id identifies an intrinsic robot patch, not a world voxel or object.
    is_support is retained for downstream motion interpretation, not discarded.
    """
    body_part: str
    side: str
    point_base_m: tuple[float, float, float]
    normal_base: tuple[float, float, float] | None = None
    force_n: float = 0.
    taxel_id: str | None = None
    is_support: bool = False

    def __post_init__(self):
        if not self.body_part or not isinstance(self.body_part, str) or not isinstance(self.side, str):
            raise ValueError('Contact needs a robot body channel')
        object.__setattr__(self, 'point_base_m', _vector(self.point_base_m, 3, 'point_base_m'))
        if self.normal_base is not None:
            normal = np.asarray(_vector(self.normal_base, 3, 'normal_base'))
            length = np.linalg.norm(normal)
            if length < 1e-8:
                raise ValueError('Measured normal must have nonzero magnitude')
            object.__setattr__(self, 'normal_base', tuple(normal / length))
        object.__setattr__(self, 'force_n', _number(self.force_n, 'force_n'))
        if self.force_n < 0 or self.taxel_id is not None and not isinstance(self.taxel_id, str):
            raise ValueError('Invalid force or intrinsic taxel ID')
        if not isinstance(self.is_support, bool):
            raise ValueError('is_support must be boolean')


@dataclass(frozen=True)
class PriorPrimitive:
    kind: str
    pos: tuple[float, float, float]
    size: tuple[float, ...]
    quat: tuple[float, float, float, float] = (1., 0., 0., 0.)
    name: str = ''

    def __post_init__(self):
        if self.kind not in ('box', 'cylinder'):
            raise ValueError('Prior primitives support bounded boxes and cylinders')
        object.__setattr__(self, 'pos', _vector(self.pos, 3, 'prior position'))
        object.__setattr__(self, 'size', _vector(self.size, 3 if self.kind == 'box' else 2, 'prior size'))
        object.__setattr__(self, 'quat', _vector(self.quat, 4, 'prior quaternion'))
        if min(self.size) <= 0 or not np.isclose(np.linalg.norm(self.quat), 1., atol=1e-7):
            raise ValueError('Prior sizes must be positive and quaternion must be unit length')
        if not isinstance(self.name, str):
            raise ValueError('Prior feature name must be text')

    def signed_distance_and_normal(self, points):
        """Exact finite primitive SDF and outward reaction normal at each point."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Expected an N by 3 finite point array')
        rotation = _rotation(self.quat)
        local = (points - self.pos) @ rotation
        if self.kind == 'box':
            offset = np.abs(local) - np.asarray(self.size)
            positive = np.maximum(offset, 0.)
            outside = np.linalg.norm(positive, axis=1)
            sdf = outside + np.minimum(np.max(offset, axis=1), 0.)
            signs = np.where(local < 0., -1., 1.)
            normals = positive * signs / np.maximum(outside[:, None], 1e-15)
            inside = outside < 1e-12
            indices = np.argmax(offset, axis=1)
            normals[inside] = 0.
            rows = np.nonzero(inside)[0]
            normals[rows, indices[inside]] = signs[rows, indices[inside]]
        else:
            radial = np.linalg.norm(local[:, :2], axis=1)
            offset = np.column_stack((radial-self.size[0], np.abs(local[:, 2])-self.size[1]))
            positive = np.maximum(offset, 0.)
            outside = np.linalg.norm(positive, axis=1)
            sdf = outside + np.minimum(np.max(offset, axis=1), 0.)
            radial_normal = local[:, :2] / np.maximum(radial[:, None], 1e-15)
            radial_normal[radial < 1e-12] = (1., 0.)
            components = positive / np.maximum(outside[:, None], 1e-15)
            inside = outside < 1e-12
            components[inside] = 0.
            rows = np.nonzero(inside)[0]
            components[rows, np.argmax(offset[inside], axis=1)] = 1.
            normals = np.column_stack((radial_normal * components[:, :1],
                                       np.where(local[:, 2] < 0., -1., 1.) * components[:, 1]))
        return sdf, normals @ rotation.T


@dataclass(frozen=True)
class PublicPriorMap:
    primitives: tuple[PriorPrimitive, ...]
    ground_height_m: float | None = 0.
    map_position_std_m: float = .025
    map_id: str = 'declared_prior'

    def __post_init__(self):
        object.__setattr__(self, 'primitives', tuple(self.primitives))
        if any(not isinstance(p, PriorPrimitive) for p in self.primitives):
            raise TypeError('Expected prior primitives, not a simulator model')
        if self.ground_height_m is not None:
            object.__setattr__(self, 'ground_height_m', _number(self.ground_height_m, 'ground height'))
        object.__setattr__(self, 'map_position_std_m', _number(self.map_position_std_m, 'map uncertainty'))
        if self.map_position_std_m < 0 or not isinstance(self.map_id, str):
            raise ValueError('Invalid declared map uncertainty or identifier')
        if not self.primitives and self.ground_height_m is None:
            raise ValueError('A public prior needs at least one surface')

    @classmethod
    def from_dict(cls, prior):
        # Whitelist geometry fields. Goal/start/topology metadata are the route
        # planner's inputs; a simulator body/geom ID is never accepted as a match.
        surfaces = prior.get('surfaces', [])
        return cls(tuple(PriorPrimitive(kind=p['kind'], pos=p['pos'], size=p['size'],
                   quat=p.get('quat', (1., 0., 0., 0.)), name=p.get('name', '')) for p in surfaces),
                   prior.get('ground_height_m', 0.), prior.get('map_position_std_m', .025),
                   prior.get('map_id', 'declared_prior'))

    def as_dict(self):
        return {'surfaces': [asdict(p) for p in self.primitives], 'ground_height_m': self.ground_height_m,
                'map_position_std_m': self.map_position_std_m, 'map_id': self.map_id}


@dataclass(frozen=True)
class PoseFilterConfig:
    particle_count: int = 384
    contact_position_std_m: float = .020
    normal_std_rad: float = .30
    outlier_probability: float = .03
    minimum_force_n: float = 1.
    odometry_translation_diffusion_m_sqrt_s: float = .006
    odometry_yaw_diffusion_rad_sqrt_s: float = .008
    odometry_std_per_meter: float = .08
    odometry_yaw_std_per_rad: float = .04
    release_gap_s: float = .15
    independent_translation_m: float = .06
    independent_yaw_rad: float = .12
    independent_local_point_m: float = .045
    fallback_patch_bin_m: float = .05
    max_contacts_per_update: int = 8
    resample_ess_fraction: float = .45
    roughening_xy_m: float = .002
    roughening_yaw_rad: float = .003
    reported_yaw_systematic_std_rad: float = .015

    def __post_init__(self):
        for name, value in asdict(self).items():
            if _number(value, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not isinstance(self.particle_count, int) or self.particle_count < 32:
            raise ValueError('At least 32 particles are required')
        if not isinstance(self.max_contacts_per_update, int):
            raise ValueError('max_contacts_per_update must be an integer')
        if self.outlier_probability >= 1 or self.resample_ess_fraction >= 1:
            raise ValueError('Probabilities must lie strictly between zero and one')


class TactilePoseFilter:
    """SE(2) belief, with robust unknown-association touch likelihoods.

    Repeated stationary samples of one robot taxel are not new evidence. A
    patch is fused again after contact release, sufficient measured motion, or
    sufficient local scan displacement. All such decisions are logged. These
    are conservative decorrelation heuristics, not an exact colored-noise model.
    """
    def __init__(self, prior_map, initial_pose_xy_yaw, initial_std_xy_yaw=(.08, .08, .08), *, seed=1, config=None):
        self.prior = prior_map if isinstance(prior_map, PublicPriorMap) else PublicPriorMap.from_dict(prior_map)
        self.config = config or PoseFilterConfig()
        if not isinstance(self.config, PoseFilterConfig):
            raise TypeError('Expected PoseFilterConfig')
        self.initial_pose = _vector(initial_pose_xy_yaw, 3, 'initial pose prior')
        self.initial_std = _vector(initial_std_xy_yaw, 3, 'initial standard deviation')
        if min(self.initial_std) < 0:
            raise ValueError('Initial uncertainty cannot be negative')
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('Seed must be an integer')
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.particles = self.rng.normal(self.initial_pose, self.initial_std, (self.config.particle_count, 3))
        self.particles[:, 2] = wrap_angle(self.particles[:, 2])
        self.weights = np.full(self.config.particle_count, 1/self.config.particle_count)
        self.translation_travel_m = self.yaw_travel_rad = self.prediction_duration_s = 0.
        self._last_contact_update_time = None
        self._accepted, self._last_seen, self._previous_patch_keys = {}, {}, set()
        self.events = []
        self.predictions = self.resamples = self.used_contacts = 0

    def predict(self, delta_body_xy, delta_yaw_rad, dt_s, *, translation_std_m=None, yaw_std_rad=None):
        """Propagate only measured local odometry/gyro increments; no absolute pose."""
        displacement = np.asarray(_vector(delta_body_xy, 2, 'body odometry increment'))
        angle, dt = _number(delta_yaw_rad, 'IMU yaw increment'), _number(dt_s, 'dt_s')
        if dt <= 0:
            raise ValueError('dt_s must be positive')
        distance = float(np.linalg.norm(displacement))
        translation_std = (math.hypot(self.config.odometry_translation_diffusion_m_sqrt_s*math.sqrt(dt),
                           self.config.odometry_std_per_meter*distance) if translation_std_m is None
                           else _number(translation_std_m, 'translation_std_m'))
        yaw_std = (math.hypot(self.config.odometry_yaw_diffusion_rad_sqrt_s*math.sqrt(dt),
                   self.config.odometry_yaw_std_per_rad*abs(angle)) if yaw_std_rad is None
                   else _number(yaw_std_rad, 'yaw_std_rad'))
        if min(translation_std, yaw_std) < 0:
            raise ValueError('Odometry uncertainty cannot be negative')
        noisy = self.rng.normal(displacement, translation_std, (len(self.particles), 2))
        noisy_angle = self.rng.normal(angle, yaw_std, len(self.particles))
        midpoint = self.particles[:, 2] + .5*noisy_angle
        c, s = np.cos(midpoint), np.sin(midpoint)
        self.particles[:, 0] += c*noisy[:, 0] - s*noisy[:, 1]
        self.particles[:, 1] += s*noisy[:, 0] + c*noisy[:, 1]
        self.particles[:, 2] = wrap_angle(self.particles[:, 2] + noisy_angle)
        self.translation_travel_m += distance
        self.yaw_travel_rad += abs(angle)
        self.prediction_duration_s += dt
        self.predictions += 1

    def _patch_key(self, contact):
        patch = contact.taxel_id if contact.taxel_id is not None else ','.join(
            str(int(math.floor(v/self.config.fallback_patch_bin_m))) for v in contact.point_base_m)
        return contact.body_part, contact.side, patch

    def _likelihood(self, contact, base_height_m, height_std_m):
        poses = self.particles
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        px, py, pz = contact.point_base_m
        points = np.column_stack((poses[:, 0]+c*px-s*py, poses[:, 1]+s*px+c*py,
                                  np.full(len(poses), base_height_m+pz)))
        normals = None
        if contact.normal_base is not None:
            nx, ny, nz = contact.normal_base
            normals = np.column_stack((c*nx-s*ny, s*nx+c*ny, np.full(len(poses), nz)))
        height_factor = abs(contact.normal_base[2]) if contact.normal_base is not None else 1.
        variance = self.config.contact_position_std_m**2 + self.prior.map_position_std_m**2 + (height_std_m*height_factor)**2
        best = np.full(len(poses), np.inf)
        penetration = np.zeros(len(poses))

        def score(distance, expected_normal):
            value = distance**2 / variance
            if normals is not None:
                angle = np.arccos(np.clip(np.sum(normals*expected_normal, axis=1), -1., 1.))
                value += (angle/self.config.normal_std_rad)**2
            return value

        for primitive in self.prior.primitives:
            distance, expected = primitive.signed_distance_and_normal(points)
            best = np.minimum(best, score(distance, expected))
            penetration = np.maximum(penetration, np.maximum(-distance, 0.))
        if self.prior.ground_height_m is not None:
            distance = points[:, 2] - self.prior.ground_height_m
            expected = np.zeros_like(points); expected[:, 2] = 1.
            best = np.minimum(best, score(distance, expected))
            penetration = np.maximum(penetration, np.maximum(-distance, 0.))
        # Hidden ground under a box is not a valid surface observation. This
        # prevents flat-floor matches from erasing a measured stair-top height.
        # Use a maximum, not a sum: the matched primitive's signed-distance
        # residual already penalizes its own penetration. Double-counting it
        # would bias the estimated pose toward the outside of every wall.
        best = np.maximum(best, penetration**2 / variance)
        inlier = np.exp(-.5*np.minimum(best, 1400.))
        likelihood = self.config.outlier_probability + (1-self.config.outlier_probability)*inlier
        return likelihood, float(np.max(inlier)), float(np.min(best))

    def update_contacts(self, time_s, contacts: Iterable[LocalContact], *, base_height_m=None, height_std_m=.03):
        time = _number(time_s, 'contact time')
        if time < 0 or self._last_contact_update_time is not None and time <= self._last_contact_update_time:
            raise ValueError('Contact-update times must be nonnegative and strictly increasing')
        observations = list(contacts)
        if any(not isinstance(c, LocalContact) for c in observations):
            raise TypeError('Only LocalContact values may enter the estimator')
        height_std = _number(height_std_m, 'proprioceptive height uncertainty')
        if height_std < 0:
            raise ValueError('Height uncertainty cannot be negative')
        height = None if base_height_m is None else _number(base_height_m, 'proprioceptive base height')
        patches = {}
        for contact in observations:
            if contact.force_n < self.config.minimum_force_n:
                continue
            key = self._patch_key(contact)
            if key not in patches or contact.force_n > patches[key].force_n:
                patches[key] = contact
        selected, suppressed = [], 0
        for key, contact in sorted(patches.items(), key=lambda item: (-item[1].force_n, item[0])):
            previous = self._accepted.get(key)
            released = (key not in self._previous_patch_keys and key in self._last_seen
                        and time-self._last_seen[key] >= self.config.release_gap_s)
            novel = (previous is None or released
                     or self.translation_travel_m-previous['travel_m'] >= self.config.independent_translation_m
                     or self.yaw_travel_rad-previous['yaw_travel_rad'] >= self.config.independent_yaw_rad
                     or math.dist(contact.point_base_m, previous['point_base_m']) >= self.config.independent_local_point_m)
            if novel and len(selected) < self.config.max_contacts_per_update and height is not None:
                selected.append((key, contact))
            else:
                suppressed += 1
            self._last_seen[key] = time
        self._previous_patch_keys = set(patches)
        self._last_contact_update_time = time
        prior = self.estimate()
        records, informative = [], False
        log_weights = np.log(np.maximum(self.weights, 1e-300))
        for key, contact in selected:
            likelihood, maximum_inlier, minimum_score = self._likelihood(contact, height, height_std)
            changed = float(np.ptp(likelihood)) > 1e-12
            log_weights += np.log(likelihood)
            informative |= changed
            self._accepted[key] = {'time_s': time, 'travel_m': self.translation_travel_m,
                'yaw_travel_rad': self.yaw_travel_rad, 'point_base_m': list(contact.point_base_m)}
            records.append({'robot_patch': list(key), 'body_part': contact.body_part, 'side': contact.side,
                'support_retained': contact.is_support, 'maximum_inlier_likelihood': maximum_inlier,
                'minimum_matching_chi_square': minimum_score, 'particle_likelihood_varied': changed})
        if selected:
            updated = np.exp(log_weights - np.max(log_weights))
            self.weights = updated / updated.sum()
            self.used_contacts += len(selected)
        posterior_before_resample = self.estimate()
        resampled = False
        if informative and posterior_before_resample['effective_sample_size'] < self.config.resample_ess_fraction*len(self.particles):
            self._resample()
            resampled = True
        event = {'time_s': time, 'received_contacts': len(observations), 'unique_eligible_patches': len(patches),
                 'fused_patches': len(selected), 'suppressed_correlated_or_excess_patches': suppressed,
                 'reason': 'height_unavailable_no_touch_fusion' if height is None else 'touch_update' if selected else 'no_independent_touch',
                 'height_estimate_m': height, 'height_std_m': height_std, 'contacts': records,
                 'prior_mean_xy_yaw': prior['mean_xy_yaw'], 'posterior_mean_xy_yaw': posterior_before_resample['mean_xy_yaw'],
                 'posterior_covariance_se2': posterior_before_resample['covariance_se2'],
                 'ess_before_resample': posterior_before_resample['effective_sample_size'], 'resampled': resampled}
        if observations or selected:
            self.events.append(event)
        return event

    def _resample(self):
        count = len(self.particles)
        positions = (self.rng.random() + np.arange(count)) / count
        cumulative = np.cumsum(self.weights); cumulative[-1] = 1.
        indices = np.searchsorted(cumulative, positions, side='right')
        self.particles = self.particles[indices].copy()
        self.particles += self.rng.normal(0., (self.config.roughening_xy_m, self.config.roughening_xy_m,
                                              self.config.roughening_yaw_rad), self.particles.shape)
        self.particles[:, 2] = wrap_angle(self.particles[:, 2])
        self.weights.fill(1/count)
        self.resamples += 1

    def estimate(self):
        mean_xy = np.sum(self.particles[:, :2]*self.weights[:, None], axis=0)
        yaw = math.atan2(float(np.sum(np.sin(self.particles[:, 2])*self.weights)),
                         float(np.sum(np.cos(self.particles[:, 2])*self.weights)))
        mean = np.array([*mean_xy, yaw])
        residual = self.particles-mean
        residual[:, 2] = wrap_angle(residual[:, 2])
        empirical = (residual*self.weights[:, None]).T @ residual
        # A declared conservative reporting floor represents shared prior-map
        # and heading errors; it is not a claim of calibrated Bayesian coverage.
        covariance = empirical + np.diag([self.prior.map_position_std_m**2]*2 + [self.config.reported_yaw_systematic_std_rad**2])
        nearest = np.linalg.norm(residual[:, :2], axis=1) <= .15
        return {'mean_xy_yaw': mean.tolist(), 'highest_weight_particle_xy_yaw': self.particles[int(np.argmax(self.weights))].tolist(),
                'covariance_se2': covariance.tolist(), 'empirical_covariance_se2': empirical.tolist(),
                'effective_sample_size': float(1/np.sum(self.weights**2)),
                'weight_within_15cm_of_mean': float(self.weights[nearest].sum()),
                'reported_covariance_includes_declared_systematic_floor': True}

    def snapshot(self):
        return {'schema': 'body_local_tactile_se2_particle_filter_v1', 'prior_map_id': self.prior.map_id,
                'config': asdict(self.config), 'initial_pose_prior_xy_yaw': list(self.initial_pose),
                'initial_std_xy_yaw': list(self.initial_std), 'seed': self.seed, 'estimate': self.estimate(),
                'particles_xy_yaw': self.particles.tolist(), 'weights': self.weights.tolist(),
                'prediction_count': self.predictions, 'prediction_duration_s': self.prediction_duration_s,
                'measured_translation_travel_m': self.translation_travel_m, 'measured_yaw_travel_rad': self.yaw_travel_rad,
                'independent_contacts_fused': self.used_contacts, 'resample_count': self.resamples,
                'contact_update_events': self.events,
                'sensor_contract': 'Body-local skin, stance-kinematic increments and IMU yaw increments only. No absolute runtime pose, camera, obstacle identity or actual scene geometry.',
                'limits': ['SE(2) belief only; gravity alignment and base height must come from proprioception.',
                    'Full crawling roll/pitch singularities and vertical-pose uncertainty require a separately qualified estimator.',
                    'No-touch and featureless-floor intervals do not invent localization corrections.',
                    'Unknown contact association uses a robust best-prior-surface likelihood; repeated geometry can remain ambiguous.',
                    'Covariance and decorrelation thresholds are engineering approximations requiring calibration, not a global localization guarantee.',
                    'Snapshot is for evidence; exact replay uses the saved permitted-input stream and seed.']}
