"""Low-posture navigation from coarse hints and measured local skin contacts.

No scene, camera, native-contact identifier or simulator pose is accepted here.
The local obstacle sketch is explicitly in an uncertain odometry frame; it is
not presented as a calibrated global SLAM solution.
"""
from __future__ import annotations
import math
import numpy as np

from tactile_study.restart.navigation import rotate, wrap
from tactile_study.restart.controllers.qualification import arms_for_time


class CoarseOdometryBelief:
    def __init__(self, prior):
        self.mean = np.asarray(prior['prior_start_pose_xy_yaw'], dtype=float).copy()
        self.covariance = np.diag(np.square(prior['initial_pose_std']))
        self.travel = 0.

    def predict(self, increment):
        delta = np.asarray(increment['delta_body_xy_m'])
        angle = float(increment['delta_yaw_rad'])
        self.mean[:2] += rotate(delta, self.mean[2] + angle / 2)
        self.mean[2] = wrap(self.mean[2] + angle)
        self.travel += float(np.linalg.norm(delta))
        self.covariance[:2, :2] += np.eye(2) * (float(increment['translation_std_m']) ** 2 + .002 * np.linalg.norm(delta))
        self.covariance[2, 2] += float(increment['yaw_std_rad']) ** 2

    def estimate(self):
        return {'mean_xy_yaw': self.mean.tolist(), 'covariance_se2': self.covariance.tolist(),
                'pose_source': 'Common support/Jacobian odometry and IMU; no fit to unknown metric obstacle geometry',
                'estimated_travel_m': self.travel,
                'global_localization_calibrated': False}

    def snapshot(self):
        return self.estimate()


class ContactSketch:
    def __init__(self):
        self.cells = {}
        self.updates = 0

    def observe(self, time_s, belief, contacts):
        pose = np.asarray(belief['mean_xy_yaw'])
        accepted = 0
        for hit in contacts:
            point = pose[:2] + rotate(hit['point_base_m'][:2], pose[2])
            normal = rotate(hit['normal_base'][:2], pose[2])
            key = tuple(np.floor(point / .10).astype(int))
            old = self.cells.get(key)
            if old is not None and time_s - old['last_time_s'] < .25:
                continue
            self.cells[key] = {'estimated_xy_m': point.tolist(), 'normal_xy': normal.tolist(),
                              'last_time_s': float(time_s), 'body_part': hit['body_part'],
                              'normal_force_n': float(hit['force_n']),
                              'pose_covariance_xy': np.asarray(belief['covariance_se2'])[:2, :2].tolist()}
            accepted += 1
        self.updates += accepted
        return accepted

    def snapshot(self):
        return {'frame': 'uncertain integrated-odometry frame', 'cell_size_m': .10,
                'source': 'Measured local environmental skin transformed by estimated pose only',
                'unknown_space_is_not_free': True, 'updates': self.updates,
                'occupied_cells': list(self.cells.values())}


class CoarseLowNavigator:
    def __init__(self, prior, family, *, strategy='active_touch'):
        if strategy not in ('active_touch', 'navigation_skin_off'):
            raise ValueError('Unknown navigation strategy')
        self.prior = prior
        self.family = family
        self.strategy = strategy
        self.crawl = family != 'C02'
        self.goal = np.asarray(prior['goal_region']['center_xy'], dtype=float)
        self.sketch = ContactSketch()
        self.events = []
        self.contact_recoveries = 0
        self.tactile_decisions = 0
        self.last_touch_time = -10.
        self.last_episode_end = -10.
        self.episode = 0
        self.contact_active = False
        self.recovery_until = -1.
        self.last_recovery = -10.
        self.reaction = np.array([-1., 0.])
        self.target_y = 0.
        self.detour_until_x = -1.
        self.last_side_decision = -10.
        self.detour_sign = 0.
        self.tuck = 0.
        self.fold = .20
        self.extension = 1.
        self.overhead_recoveries = []
        self.first_overhead_touch = None
        self.requested_stop_reason = None
        self.stop_logged = False
        self.probe_count = 0
        self.last_probe_half_cycle = -1

    def event(self, time_s, decision_type, *, tactile_triggered, **values):
        self.events.append({'time_s': float(time_s), 'kind': decision_type,
                            'decision_type': decision_type, 'tactile_triggered': tactile_triggered,
                            'contact_episode_id': self.episode if tactile_triggered else None, **values})
        self.tactile_decisions += int(tactile_triggered)

    def update(self, time_s, belief, local_skin, *, body_rear_offset_x_m=0., body_lateral_bounds_m=(-.35, .35)):
        t = float(time_s)
        pose = np.asarray(belief['mean_xy_yaw'])
        # This second mask protects direct replay/callers as well as the runner.
        contacts = [h for h in local_skin if not h['is_support'] and h['force_n'] >= 2.] if self.strategy == 'active_touch' else []
        if contacts:
            if not self.contact_active and t - self.last_touch_time > .15:
                self.episode += 1
            self.contact_active = True
            self.last_touch_time = t
            self.sketch.observe(t, belief, contacts)
        else:
            self.contact_active = False

        cmd = np.zeros(3)
        height, fold = .73, 0.
        phase = 'settle_prone' if self.crawl else 'settle_and_raise_hands'
        active_time = 2. if self.crawl else 5.
        if t >= active_time:
            if self.crawl and t - self.last_touch_time > 1.5 and self.detour_sign == 0.:
                # Same bounded scanning motion in both arms of the experiment.
                # Touch may interrupt the scan and retain a sensed free side.
                travel = belief.get('estimated_travel_m', 0.)
                self.target_y = .20 * math.sin(2. * travel)
                half_cycle = int(2. * travel / np.pi)
                if half_cycle != self.last_probe_half_cycle:
                    self.last_probe_half_cycle = half_cycle
                    self.probe_count += 1
                    self.event(t, 'shared_coarse_body_probe_arc', tactile_triggered=False,
                               half_cycle=half_cycle, amplitude_m=.20)
            if pose[0] > self.detour_until_x and t - self.last_touch_time > 1.5:
                self.target_y *= .995
                self.detour_sign = 0.
            forward_lookahead = pose[0] + .65
            target = np.array([forward_lookahead, self.target_y])
            heading = math.atan2(target[1] - pose[1], max(.2, target[0] - pose[0]))
            error = wrap(heading - pose[2])
            cmd[2] = np.clip(1.3 * error, -.35, .35)
            cmd[0] = (.5 if self.crawl else .4) if abs(error) < (1.2 if self.crawl else .65) else 0.
            if not self.crawl:
                cmd[1] = np.clip(.3 * rotate(target - pose[:2], -pose[2])[1], -.12, .12)
            phase = 'coarse_heading_supported_crawl' if self.crawl else 'conservative_crouch_unknown_opening'
            if self.crawl:
                # Source policy has no trained lateral command; physical steering
                # is forward plus yaw, with qualified limb-tuck residual.
                cmd[1] = 0.
            elif t >= 5.5:
                height, fold = .45, self.fold
                uncertainty = math.sqrt(max(0., belief['covariance_se2'][0][0]))
                rear = pose[0] + body_rear_offset_x_m
                far_upper_bound = self.prior['uncertain_passage_x_interval_m'][1]
                if rear > far_upper_bound + .12 + min(.25, uncertainty):
                    height, fold = .73, 0.
                    phase = 'conservative_far_region_upright_recovery'
                    cmd[0] = .25

            if contacts:
                strongest = max(contacts, key=lambda h: h['force_n'])
                normal = np.asarray(strongest['normal_base'])
                force = sum(h['force_n'] for h in contacts)
                overhead = any(h['normal_base'][2] < -.25 for h in contacts)
                lateral = abs(normal[1]) > .35
                frontal = normal[0] < -.4
                if self.crawl and (lateral or frontal or overhead) and self.tuck < 1.:
                    old = self.tuck
                    self.tuck = min(1., self.tuck + .04)
                    if old == 0.:
                        self.event(t, 'contact_starts_limb_tuck', tactile_triggered=True,
                                   parts=sorted({h['body_part'] for h in contacts}))
                if not self.crawl and overhead and self.fold < .35:
                    self.fold = .35
                    self.first_overhead_touch = (t, float(pose[0]))
                    self.event(t, 'overhead_touch_increases_waist_fold', tactile_triggered=True,
                               requested_waist_fold_rad=self.fold)
                    height, fold = .45, self.fold
                # A lateral surface normal, or an off-center frontal touch,
                # resolves a local passable-side choice without prior-side hints.
                lateral_coordinate = strongest['point_base_m'][1]
                side_signal = normal[1] if lateral else -lateral_coordinate
                if (lateral or frontal) and abs(side_signal) > .04 and t - self.last_side_decision > 1.25:
                    world_normal = rotate(normal[:2], pose[2])
                    direction = np.sign(world_normal[1]) if abs(world_normal[1]) > .15 else np.sign(side_signal)
                    previous = self.target_y
                    self.target_y = float(np.clip(pose[1] + direction * .24, -.40, .40))
                    self.detour_sign = float(direction)
                    self.detour_until_x = max(self.detour_until_x, pose[0] + .85)
                    self.last_side_decision = t
                    self.event(t, 'local_touch_selects_passable_side', tactile_triggered=True,
                               previous_target_y_m=previous, estimated_target_y_m=self.target_y,
                               body_part=strongest['body_part'], reaction_normal_body=normal.tolist())
                if force > 65. and t > self.recovery_until + .30:
                    reaction = normal[:2]
                    norm = np.linalg.norm(reaction)
                    self.reaction = reaction / norm if norm > .1 else np.array([-1., 0.])
                    self.recovery_until = t + .45
                    self.contact_recoveries += 1
                    self.last_recovery = t
                    self.event(t, 'environment_contact_gait_modulation' if self.crawl else 'environment_contact_withdrawal', tactile_triggered=True,
                               summed_force_n=float(force), parts=sorted({h['body_part'] for h in contacts}))
                    if overhead and not self.crawl:
                        self.overhead_recoveries.append((t, float(pose[0])))
                self.extension = max(.45, self.extension - .04) if force > 35. else min(1., self.extension + .01)
            else:
                self.extension = min(1., self.extension + .005)

            if t < self.recovery_until:
                if self.crawl:
                    # Negative command suppresses forward progress, but this
                    # checkpoint does not reliably crawl backward. Do not claim
                    # an actual withdrawal from the command sign alone.
                    cmd[:] = [-.5, 0., .35 * np.sign(self.reaction[1])]
                else:
                    cmd[:] = [self.reaction[0] * .3, self.reaction[1] * .3, 0.]
                phase = 'tactile_crawl_gait_modulation_and_steer' if self.crawl else 'tactile_withdrawal_recovery'
            if not self.crawl and len(self.overhead_recoveries) >= 3:
                recent = self.overhead_recoveries[-3:]
                if max(x for _, x in recent) - min(x for _, x in recent) < .15 and t > recent[-1][0] + .6:
                    self.requested_stop_reason = 'clearance_unresolved_at_qualified_posture'
                    cmd[:] = 0.
                    phase = self.requested_stop_reason

            if not self.crawl and contacts and self.first_overhead_touch is not None:
                first_t, first_x = self.first_overhead_touch
                if t - first_t > 8. and abs(pose[0] - first_x) < .18 and any(h['normal_base'][2] < -.25 for h in contacts):
                    self.requested_stop_reason = 'clearance_unresolved_at_qualified_posture'
                    cmd[:] = 0.
                    phase = self.requested_stop_reason

        if self.requested_stop_reason and not self.stop_logged:
            self.stop_logged = True
            self.event(t, 'tactile_clearance_limit_stop', tactile_triggered=True,
                       reason=self.requested_stop_reason)

        return {'time_s': t, 'command_body_velocity': cmd.tolist(), 'height_m': height,
                'waist_lean_rad': fold, 'posture_tuck': self.tuck,
                'arm_targets': {} if self.crawl else arms_for_time(t, 'forward', self.extension),
                'phase': phase, 'strategy': self.strategy, 'route_index': 0,
                'contact_recoveries': self.contact_recoveries, 'probe_count': self.probe_count,
                'tactile_triggered_decisions': self.tactile_decisions,
                'estimated_local_route_target_y_m': self.target_y,
                'observed_local_obstacle_cells': len(self.sketch.cells),
                'runtime_world_pose_input': False, 'camera_input': False,
                'requested_stop_reason': self.requested_stop_reason}
