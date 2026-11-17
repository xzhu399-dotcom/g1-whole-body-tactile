"""Whole-body cue selection for confined-space crawl and crouched walking.

Only coarse priors, imperfect odometry and robot-local skin are accepted. The
controller remembers sensed obstruction sides; an unobserved side is a
candidate to explore, never a certified free route.
"""
from __future__ import annotations
import math
import numpy as np

from tactile_study.restart.navigation import rotate, wrap
from tactile_study.uncertain_map.low_tasks import CoarseOdometryBelief, ContactSketch
from .common import filter_skin
from .low_controllers import body_guard_targets


class WholeBodyLowNavigator:
    def __init__(self, prior, family, *, strategy='whole_body'):
        if strategy not in ('whole_body', 'distal_only'):
            raise ValueError('Unknown tactile coverage')
        self.prior, self.family, self.strategy = prior, family, strategy
        self.crawl = family != 'C02'
        self.sketch, self.events = ContactSketch(), []
        self.tactile_decisions = self.contact_recoveries = self.probe_count = 0
        self.last_touch_time = -10.
        self.episode = 0
        self.contact_active = False
        self.last_side_decision = -10.
        self.last_pitch_decision = -10.
        self.last_recovery = -10.
        self.recovery_until = -10.
        self.pose_hold_until = -10.
        self.target_y = self.detour_until_x = self.detour_sign = 0.
        self.detour_anchor_x = -10.
        self.tuck = 0.
        self.torso_pitch_goal = -.04
        self.fold = .20
        self.last_probe_half_cycle = -1
        self.requested_stop_reason = None
        self.stop_logged = False
        self.recent_loads = []
        self.progress_history = []
        self.reaction = np.array([-1., 0.])
        self.upright_recovery = False

    def event(self, t, kind, contacts=(), *, tactile_triggered=True, **values):
        parts = sorted({h['body_part'] for h in contacts})
        regions = sorted({h.get('anatomical_region', h['body_part']) for h in contacts})
        self.events.append({'time_s': float(t), 'kind': kind, 'decision_type': kind,
                            'tactile_triggered': bool(tactile_triggered),
                            'contact_episode_id': self.episode if tactile_triggered else None,
                            'source_parts': parts, 'source_regions': regions,
                            'source_body_part': parts[0] if len(parts) == 1 else 'multiple',
                            **values})
        self.tactile_decisions += int(tactile_triggered)

    def candidate_side(self, pose, strongest):
        normal = np.asarray(strongest['normal_base'])
        world_normal = rotate(normal[:2], pose[2])
        if abs(world_normal[1]) > .15:
            direction = float(np.sign(world_normal[1]))
        elif abs(strongest['point_base_m'][1]) > .04:
            direction = -float(np.sign(strongest['point_base_m'][1]))
        else:
            # Compare only occupied local contact evidence. Unknown cells are
            # not marked free, and the tie-break has no realized-layout input.
            costs = []
            for direction in (-1., 1.):
                candidate = pose[:2]+np.array([.45, .28*direction])
                cost = sum(max(0., .32-np.linalg.norm(candidate-np.asarray(cell['estimated_xy_m'])))
                           for cell in self.sketch.cells.values())
                costs.append(cost)
            direction = (-1., 1.)[int(costs[1] <= costs[0])]
        return direction

    def update(self, time_s, belief, local_skin, *, body_rear_offset_x_m=0., body_lateral_bounds_m=(-.35, .35)):
        t = float(time_s)
        pose = np.asarray(belief['mean_xy_yaw'])
        contacts = [h for h in filter_skin(local_skin, self.strategy) if not h['is_support'] and h['force_n'] >= 2.]
        if contacts:
            if not self.contact_active and t-self.last_touch_time > .15:
                self.episode += 1
            self.contact_active = True
            self.last_touch_time = t
            self.sketch.observe(t, belief, contacts)
        else:
            self.contact_active = False
        cmd = np.zeros(3)
        height, fold, torso_pitch = .73, 0., 0.
        phase = 'settle_supported_prone' if self.crawl else 'settle_compact_arm_guard'
        active_time = 2. if self.crawl else 5.
        if t >= active_time:
            travel = belief.get('estimated_travel_m', 0.)
            if t-self.last_touch_time > 1.5 and pose[0] > self.detour_until_x:
                self.detour_sign = 0.
                self.target_y = (.15 if self.crawl else .10)*math.sin(2.*travel)
            if self.crawl:
                # Common bounded body orientation scan; tactile may interrupt
                # it. Both coverage conditions receive this exact schedule.
                if t >= self.pose_hold_until:
                    self.torso_pitch_goal = -.04+.03*math.sin(3.*travel)
                half_cycle = int(3.*travel/math.pi)
                if half_cycle != self.last_probe_half_cycle:
                    self.last_probe_half_cycle = half_cycle
                    self.probe_count += 1
                    self.event(t, 'bounded_shared_torso_pitch_probe', tactile_triggered=False,
                               pitch_center_rad=-.04, amplitude_rad=.03,
                               estimated_travel_m=float(travel))
                torso_pitch = self.torso_pitch_goal
            else:
                if t >= 5.5:
                    height, fold = .45, self.fold
                    uncertainty = math.sqrt(max(0., belief['covariance_se2'][0][0]))
                    rear = pose[0]+body_rear_offset_x_m
                    if rear > self.prior['uncertain_passage_x_interval_m'][1]+.12+min(.25, uncertainty):
                        self.upright_recovery = True
                    if self.upright_recovery:
                        height, fold = .73, 0.
                        phase = 'upright_recovery_after_estimated_body_clearance'
            target = np.array([pose[0]+.65, self.target_y])
            heading = math.atan2(target[1]-pose[1], .65)
            error = wrap(heading-pose[2])
            # The qualified crouch policy needs stepping to realize yaw/lateral
            # correction. An in-place zero-forward turn can freeze its gait.
            cmd[0] = (.42 if abs(error) < 1.2 else 0.) if self.crawl else (.32 if abs(error) < .65 else .14)
            cmd[2] = np.clip(1.3*error, -.35, .35)
            if not self.crawl:
                cmd[1] = np.clip(.30*rotate(target-pose[:2], -pose[2])[1], -.12, .12)
            if phase.startswith('settle'):
                phase = 'crawl_body_clearance_exploration' if self.crawl else 'compact_guard_crouched_exploration'

            if contacts:
                strongest = max(contacts, key=lambda h: h['force_n'])
                normal = np.asarray(strongest['normal_base'])
                force = sum(h['force_n'] for h in contacts)
                overhead = [h for h in contacts if h['normal_base'][2] < -.25]
                chest_low = [h for h in contacts if h.get('anatomical_region') == 'chest'
                             and (h['normal_base'][2] > .15 or h['normal_base'][0] < -.3)]
                back = [h for h in overhead if h.get('anatomical_region') == 'back']
                broad = [h for h in contacts if h['body_part'] not in ('hand', 'wrist', 'foot', 'ankle')]
                lateral = abs(normal[1]) > .30
                frontal = normal[0] < -.30
                if self.crawl and broad:
                    if self.tuck < 1.:
                        old = self.tuck
                        self.tuck = min(1., self.tuck+.04)
                        if old == 0.:
                            self.event(t, 'body_contact_starts_limb_tuck', broad)
                    # Empty-floor qualification shows negative waist pitch
                    # lowers the upper-back envelope. It does not reliably lift
                    # the chest above ground ribs: those cues select a detour.
                    desired_pitch = -.04 if back and chest_low else -.12 if back else -.04 if chest_low else self.torso_pitch_goal
                    # Hold while the sensed constraint persists. Do not reset
                    # to the exploration sinusoid and manufacture a new event
                    # every second during one sustained body contact.
                    if back or chest_low:
                        self.pose_hold_until = t+1.1
                    if abs(desired_pitch-self.torso_pitch_goal) > .025 and t-self.last_pitch_decision > .8:
                        previous = self.torso_pitch_goal
                        self.torso_pitch_goal = desired_pitch
                        self.pose_hold_until = t+1.1
                        self.last_pitch_decision = t
                        kind = ('opposed_body_clearance_requests_side_search' if back and chest_low
                                else 'back_contact_requests_lower_back_envelope' if back
                                else 'chest_contact_requests_neutral_posture_and_detour')
                        self.event(t, kind, back+chest_low,
                                   previous_target_rad=previous, requested_waist_pitch_rad=desired_pitch)
                    torso_pitch = self.torso_pitch_goal
                if not self.crawl and overhead and self.fold < .35:
                    self.fold = .35
                    height, fold = .45, self.fold
                    self.event(t, 'body_overhead_contact_increases_fold', overhead,
                               requested_waist_fold_rad=self.fold)
                if (lateral or frontal or chest_low or back) and t-self.last_side_decision > 1.25:
                    estimated_contact = pose[:2]+rotate(strongest['point_base_m'][:2], pose[2])
                    committed = (self.detour_sign != 0. and estimated_contact[0] < self.detour_anchor_x+.35
                                 and pose[0] < self.detour_until_x and not lateral)
                    direction = self.detour_sign if committed else self.candidate_side(pose, strongest)
                    proposed = self.target_y if committed else float(np.clip(pose[1]+.40*direction, -.42, .42))
                    if abs(proposed-self.target_y) > .07 or self.detour_sign != direction:
                        previous = self.target_y
                        self.target_y, self.detour_sign = proposed, direction
                        self.detour_until_x = max(self.detour_until_x, pose[0]+.85)
                        self.detour_anchor_x = float(estimated_contact[0])
                        self.last_side_decision = t
                        self.event(t, 'contact_selects_candidate_clearance_side', contacts,
                                   previous_target_y_m=previous, estimated_target_y_m=self.target_y,
                                   candidate_is_not_verified_free=True)
                if force > 65. and t > self.recovery_until+.50:
                    reaction = normal[:2]
                    self.reaction = reaction/max(.1, np.linalg.norm(reaction))
                    self.recovery_until = t+.45
                    self.last_recovery = t
                    self.contact_recoveries += 1
                    self.recent_loads.append((t, pose.copy()))
                    self.event(t, 'load_limited_clearance_pause_and_steer', contacts,
                               summed_force_n=float(force))
            if t < self.recovery_until:
                cmd[:] = ([-.40, 0., .35*(self.detour_sign or 1.)] if self.crawl
                          else [.12*self.reaction[0], .12*self.reaction[1], 0.])
                phase = 'body_load_limited_gait_modulation_and_candidate_side_response'
            if not self.crawl and self.upright_recovery:
                # Complete the finite duck task by holding position during
                # height recovery. Continuing forward throughout the recovery
                # can leave the corridor before the robot becomes upright.
                cmd[:] = 0.
            self.progress_history.append((t, pose.copy()))
            self.progress_history = [(tt, xx) for tt, xx in self.progress_history if t-tt <= 6.]
            self.recent_loads = [(tt, xx) for tt, xx in self.recent_loads if t-tt <= 8.]
            if len(self.recent_loads) >= 7 and t-self.recent_loads[0][0] >= 6.:
                recent = np.asarray([p for _, p in self.recent_loads])
                if np.linalg.norm(np.ptp(recent[:, :2], axis=0)) < .12 and np.ptp(np.unwrap(recent[:, 2])) < .20:
                    self.requested_stop_reason = 'clearance_unresolved_after_repeated_local_load'
            if self.progress_history and t-self.progress_history[0][0] >= 5.9:
                poses = np.asarray([p for _, p in self.progress_history])
                if np.linalg.norm(np.ptp(poses[:, :2], axis=0)) < .05 and np.ptp(np.unwrap(poses[:, 2])) < .15:
                    self.requested_stop_reason = 'common_proprioceptive_progress_stall'
        if self.requested_stop_reason:
            cmd[:] = 0.
            phase = self.requested_stop_reason
            if not self.stop_logged:
                self.stop_logged = True
                self.event(t, 'stop_unresolved_clearance', contacts,
                           tactile_triggered=self.requested_stop_reason != 'common_proprioceptive_progress_stall',
                           reason=self.requested_stop_reason)
        return {'time_s': t, 'command_body_velocity': cmd.tolist(), 'height_m': height,
                'waist_lean_rad': fold, 'crawl_torso_pitch_rad': torso_pitch,
                'posture_tuck': self.tuck, 'arm_targets': {} if self.crawl else body_guard_targets(t),
                'phase': phase, 'strategy': self.strategy, 'route_index': 0,
                'contact_recoveries': self.contact_recoveries, 'probe_count': self.probe_count,
                'tactile_triggered_decisions': self.tactile_decisions,
                'estimated_local_route_target_y_m': self.target_y,
                'observed_local_obstacle_cells': len(self.sketch.cells),
                'runtime_world_pose_input': False, 'camera_input': False,
                'requested_stop_reason': self.requested_stop_reason}
