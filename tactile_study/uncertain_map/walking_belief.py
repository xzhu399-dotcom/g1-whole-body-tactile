"""Conservative pose correction only against plausible coarse structural anchors."""
import math
import numpy as np

from ..restart.localization import TactilePoseFilter
from ..restart.navigation import rotate


class WalkingBelief:
    def __init__(self, prior, seed):
        self.prior = prior
        self.filter = TactilePoseFilter(prior, prior['prior_start_pose_xy_yaw'], prior['initial_pose_std'], seed=seed)
        self.rejected_unknown_geometry = 0

    @property
    def used_contacts(self):
        return self.filter.used_contacts

    def predict(self, *args, **kwargs):
        return self.filter.predict(*args, **kwargs)

    def estimate(self):
        return self.filter.estimate()

    def update_contacts(self, time_s, contacts, **kwargs):
        pose = np.asarray(self.filter.estimate()['mean_xy_yaw'])
        plausible = []
        for contact in contacts:
            if contact.is_support:
                continue  # Shared support already drives proprioceptive odometry.
            point = pose[:2]+rotate(contact.point_base_m[:2], pose[2])
            normal = rotate(contact.normal_base[:2], pose[2])
            if np.linalg.norm(normal) < .7:
                continue
            accepted = False
            for anchor in self.prior['surfaces']:
                center, size = np.asarray(anchor['pos'][:2]), np.asarray(anchor['size'][:2])
                axis = int(np.argmin(size))
                other = 1-axis
                # Do not mistake an unknown corner/furniture surface for the end cap of an anchor.
                if (abs(normal[axis]) > .85 and abs(point[axis]-center[axis]) < .38
                        and abs(point[other]-center[other]) <= size[other]):
                    accepted = True
                    break
            if accepted:
                plausible.append(contact)
            else:
                self.rejected_unknown_geometry += 1
        return self.filter.update_contacts(time_s, plausible, **kwargs)

    def snapshot(self):
        return {**self.filter.snapshot(), 'unknown_geometry_samples_not_used_for_pose_correction': self.rejected_unknown_geometry,
                'limitations': 'Coarse-anchor pose correction plus uncertain local boundary memory; not a calibrated joint full-map SLAM solution.'}
