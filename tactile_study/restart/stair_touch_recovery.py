"""W03-only sensor-resetting pose proposals from unexplained riser touch.

The nominal map and local measured skin geometry generate candidate poses.
Alternative compatible risers are retained. No evaluator coordinate is read.
"""
import math
import numpy as np
from .localization import LocalContact


class RiserPoseProposals:
    def __init__(self, prior, seed=1):
        self.prior = prior
        self.rng = np.random.default_rng(seed)
        self.last_time = -100.
        self.events = []

    def update(self, time_s, pose_filter, local_skin, height_m, height_std_m):
        if height_m is None or time_s-self.last_time < 1.:
            return None
        eligible = [h for h in local_skin if h['body_part'] in ('foot', 'ankle', 'shin')
                    and not h['is_support'] and h['force_n'] >= 12. and h['normal_base'][0] < -.45
                    and abs(h['normal_base'][2]) < .6]
        if not eligible: return None
        hit = max(eligible, key=lambda h: h['force_n'])
        contact = LocalContact(**{k: hit[k] for k in ('body_part', 'side', 'point_base_m', 'normal_base', 'force_n', 'taxel_id', 'is_support')})
        _, maximum_inlier, _ = pose_filter._likelihood(contact, height_m, height_std_m)
        if maximum_inlier >= .05: return None
        estimate = pose_filter.estimate(); mean = np.asarray(estimate['mean_xy_yaw'])
        point, normal = np.asarray(hit['point_base_m']), np.asarray(hit['normal_base'])
        observed_phi = math.atan2(normal[1], normal[0])
        z = height_m+point[2]
        candidates = []
        for surface in self.prior['surfaces']:
            if surface.get('map_role') != 'support' or surface['kind'] != 'box': continue
            center, half = np.asarray(surface['pos']), np.asarray(surface['size'])
            if abs(z-center[2]) > half[2]+max(.035, height_std_m): continue
            q = surface.get('quat', [1., 0., 0., 0.]); angle = 2*math.atan2(q[3], q[0])
            c, s = math.cos(angle), math.sin(angle); rotation = np.array([[c, -s], [s, c]])
            for axis in (0, 1):
                for sign in (-1, 1):
                    n = rotation[:, axis]*sign
                    tangent = rotation[:, 1-axis]
                    pose_yaw = math.atan2(n[1], n[0])-observed_phi
                    yaw_change = (pose_yaw-mean[2]+np.pi)%(2*np.pi)-np.pi
                    if abs(yaw_change) > .35: continue
                    c, s = math.cos(pose_yaw), math.sin(pose_yaw)
                    local_rotated = np.array([[c, -s], [s, c]])@point[:2]
                    along = np.clip(np.dot(mean[:2]+local_rotated-center[:2], tangent), -half[1-axis], half[1-axis])
                    face_point = center[:2]+n*half[axis]+tangent*along
                    base = face_point-local_rotated
                    distance = np.linalg.norm(base-mean[:2])
                    if distance <= .65:
                        candidates.append({'surface': surface['name'], 'base': base,
                                           'yaw': pose_yaw, 'tangent': tangent, 'distance': float(distance)})
        if not candidates: return None
        count = max(1, len(pose_filter.particles)//3)
        probability = np.asarray([math.exp(-.5*(c['distance']/.25)**2) for c in candidates])
        probability /= probability.sum()
        chosen = self.rng.choice(len(candidates), size=count, p=probability)
        indices = np.argsort(pose_filter.weights)[:count]
        prior_weights = pose_filter.weights.copy()
        for index, choice in zip(indices, chosen):
            candidate = candidates[choice]
            base = candidate['base']+candidate['tangent']*self.rng.normal(0., .08)+self.rng.normal(0., .015, 2)
            pose_filter.particles[index] = [*base, candidate['yaw']+self.rng.normal(0., .04)]
        remaining = np.ones(len(prior_weights), dtype=bool); remaining[indices] = False
        pose_filter.weights[remaining] *= .65/pose_filter.weights[remaining].sum()
        pose_filter.weights[indices] = .35/count
        self.last_time = float(time_s)
        event = {'time_s': float(time_s), 'kind': 'unexplained_riser_touch_pose_proposal',
                 'maximum_prior_particle_inlier_likelihood': maximum_inlier,
                 'observed_robot_taxel': hit['taxel_id'], 'prior_mean_xy_yaw': mean.tolist(),
                 'proposal_fraction': .35, 'proposal_count': count,
                 'candidate_prior_faces': [{'surface': c['surface'], 'base_xy': c['base'].tolist(),
                                            'yaw': c['yaw'], 'prior_displacement_m': c['distance'],
                                            'proposal_probability': float(p)} for c, p in zip(candidates, probability)],
                 'selected_candidate_indices': chosen.tolist(), 'replaced_particle_indices': indices.tolist(),
                 'weights_before': prior_weights.tolist(), 'weights_after_proposal': pose_filter.weights.tolist(),
                 'evaluator_input': False}
        self.events.append(event)
        return event
