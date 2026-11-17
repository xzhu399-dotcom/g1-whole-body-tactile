"""Experimental vertical pose correction from tactile support and a prior map.

This is separate from frozen proprioceptive odometry. It never queries a native
counterpart or simulator pose. Corrections require one nominal support height
to hold at >=90% of the current planar particle weight for a local foot taxel.
"""
import numpy as np
from .controllers.rough_prior import PriorElevation


class TactilePriorHeight:
    def __init__(self, prior):
        self.elevation = PriorElevation(prior)
        self.height = None
        self.events = []

    def update(self, time_s, odometry, skin, particles, weights):
        particles, weights = np.asarray(particles), np.asarray(weights)
        if self.height is None:
            self.height = odometry['base_height_estimate_m']
        elif odometry['dt_s'] > 0:
            self.height += odometry['delta_height_m']
        proposals = []
        for hit in skin:
            if hit['body_part'] not in ('foot', 'ankle') or not hit['is_support'] or hit['force_n'] < 15.:
                continue
            p = np.asarray(hit['point_base_m'])
            c, s = np.cos(particles[:, 2]), np.sin(particles[:, 2])
            xy = particles[:, :2]+np.column_stack((c*p[0]-s*p[1], s*p[0]+c*p[1]))
            nominal = np.round(self.elevation.heights(xy), 5)
            candidates = [(float(weights[nominal == value].sum()), value) for value in np.unique(nominal)]
            confidence, level = max(candidates)
            if confidence >= .9:
                proposals.append({'height_m': float(level-p[2]), 'nominal_support_height_m': float(level),
                                  'conditional_particle_mass': confidence, 'force_n': min(float(hit['force_n']), 150.),
                                  'side': hit['side'], 'taxel_id': hit['taxel_id']})
        accepted = []
        if proposals:
            heights = np.asarray([p['height_m'] for p in proposals])
            clusters = [[p for p in proposals if abs(p['height_m']-center) <= .035] for center in heights]
            accepted = max(clusters, key=lambda group: sum(p['force_n'] for p in group))
            if sum(p['force_n'] for p in accepted) < .70*sum(p['force_n'] for p in proposals):
                accepted = []
            if accepted:
                measured = float(np.average([p['height_m'] for p in accepted], weights=[p['force_n'] for p in accepted]))
                if self.height is None: self.height = measured
                elif abs(measured-self.height) <= .15:
                    self.height += float(np.clip(.6*(measured-self.height), -.04, .04))
                else:
                    # Preserve ambiguity when contacts imply inconsistent levels.
                    accepted = []
        result = dict(odometry)
        result['base_height_estimate_m'] = self.height
        result['height_std_m'] = .025 if accepted else max(.035, odometry['height_std_m'])
        result['height_source'] = 'tactile_support_plus_nominal_prior' if accepted else 'prior_height_prediction_without_new_correction'
        event = {'time_s': float(time_s), 'raw_proprioceptive_height_m': odometry['base_height_estimate_m'],
                 'corrected_height_m': self.height, 'accepted_contact_hypotheses': accepted,
                 'live_geometry_or_true_height_input': False,
                 'approximation': 'Conditional support association with planar-pose belief; not a full joint SE(3) posterior.'}
        self.events.append(event)
        return result, event
