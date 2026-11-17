"""Raised-hand navigation using coarse structure and locally acquired boundaries.

No simulator, scene-variant table, camera, hidden goal or world-pose query is
available here. Contact decisions operate on robot-local skin and an estimated
pose. Unobserved space remains unknown; absence of skin is never a range image.
"""
import math
import numpy as np

from ..restart.controllers.qualification import arms_for_time
from ..restart.navigation import rotate, wrap


class ContactBoundaryMap:
    def __init__(self):
        self.cells = {}

    def update(self, time_s, belief, contacts):
        pose = np.asarray(belief['mean_xy_yaw'])
        uncertainty = float(np.sqrt(np.trace(np.asarray(belief['covariance_se2'])[:2, :2])))
        for contact in contacts:
            if contact['is_support'] or contact['force_n'] < 1.:
                continue
            point = pose[:2] + rotate(contact['point_base_m'][:2], pose[2])
            normal = rotate(contact['normal_base'][:2], pose[2])
            if np.linalg.norm(normal) < .5:
                continue
            normal /= np.linalg.norm(normal)
            key = tuple(np.floor(point / .08).astype(int))
            previous = self.cells.get(key)
            self.cells[key] = {'point_xy_m': point.tolist(), 'normal_xy': normal.tolist(),
                              'last_seen_s': float(time_s), 'pose_uncertainty_m': uncertainty,
                              'observations': 1 if previous is None else previous['observations']+1}
        # This is local evidence with pose uncertainty, not a perfectly registered global map.
        self.cells = {key: value for key, value in self.cells.items() if time_s-value['last_seen_s'] < 35.}

    def blocked(self, position, radius=.32):
        return any(np.linalg.norm(np.asarray(cell['point_xy_m'])-position) < radius for cell in self.cells.values())

    def snapshot(self):
        return {'schema': 'contact_acquired_boundary_memory_v1', 'cells': list(self.cells.values()),
                'unobserved_space': 'unknown', 'source': 'body-local skin transformed by uncertain odometric pose',
                'free_space_from_absence_of_contact': False}


class WalkingNavigator:
    def __init__(self, prior, family):
        self.prior, self.family = prior, family
        self.map = ContactBoundaryMap()
        self.events = []
        self.mode = 'settle'
        self.last_touch = -100.
        self.last_side_touch = -100.
        self.last_side_pose = None
        self.last_side_point = None
        self.wall_heading = 0.
        self.turn_committed = False
        self.last_turn_event = -100.
        self.extension = 1.
        self.recovery_until = -1.
        self.recovery = np.zeros(2)
        self.contact_recoveries = self.probe_count = 0
        self.scan_direction = 1.
        self.scan_plane = None
        self.scan_start = None
        self.gap_until = -1.
        self.previous_front = False
        self.touch_latched = False
        self.last_progress_t = 5.
        self.progress_pose = None
        self.stall_turn_until = -1.
        self.stall_count = 0
        self.obstacle_tangent = None
        self.detour_origin = None
        self.wall_follow_until = -1.

    def event(self, t, kind, tactile=False, **extra):
        self.events.append({'time_s': float(t), 'kind': kind, 'tactile_triggered': tactile, **extra})

    def update(self, t, belief, contacts, **kwargs):
        t = float(t)
        pose = np.asarray(belief['mean_xy_yaw'])
        hits = [c for c in contacts if not c['is_support'] and c['force_n'] >= 1.]
        self.map.update(t, belief, hits)
        total = sum(c['force_n'] for c in hits)
        front = [c for c in hits if c['normal_base'][0] < -.5 and c['force_n'] > 3.]
        side = [c for c in hits if c['normal_base'][1] < -.55 and c['force_n'] > 2.]
        arm_mode = 'left' if self.family == 'W01' else 'forward'
        command = np.zeros(3)
        if t < 5.:
            # Record initial contact, but do not treat a partly raised hand as a completed clearance probe.
            if hits:
                self.last_touch = t
            return self.output(t, command, arm_mode, 'settle_raise_guard_hands', belief)
        if self.progress_pose is None:
            self.progress_pose = pose[:2].copy()
            self.event(t, 'coarse_map_navigation_started', public_map_id=self.prior['map_id'])
        if hits:
            self.last_touch = t
            if not self.touch_latched:
                self.event(t, 'local_boundary_acquired', False, measurement_source='environment_skin',
                           parts=sorted({c['body_part'] for c in hits}))
            self.touch_latched = True
            normal = np.sum([np.asarray(c['normal_base'][:2])*min(c['force_n'], 60.) for c in hits], axis=0)
            norm = np.linalg.norm(normal)
            if norm > 1e-6 and total > 85. and t > self.recovery_until+.30:
                self.recovery = normal/norm*.12
                self.recovery_until = t+.32
                self.contact_recoveries += 1
                self.event(t, 'tactile_load_withdrawal', True, force_n=total)
            self.extension = max(.72, self.extension-.015) if total > 45. else min(1., self.extension+.01)
        else:
            if t-self.last_touch > .12:
                self.touch_latched = False
            self.extension = min(1., self.extension+.01)
        if self.family == 'W01':
            command, phase = self.wall_task(t, pose, hits, front, side, total)
        elif self.family == 'W02':
            command, phase = self.exit_task(t, pose, hits, front, total)
            if phase in ('acquire_side_boundary', 'follow_side_toward_exit_wall'):
                arm_mode = 'left'
        else:
            command, phase = self.clutter_task(t, pose, hits, front)
        if t < self.recovery_until:
            command[:2] = self.recovery
            command[2] = np.clip(command[2], -.25, .25)
            phase = 'tactile_load_withdrawal'
        # Proprioceptive stall fallback is identical with and without environment skin.
        if np.linalg.norm(pose[:2]-self.progress_pose) > .12:
            self.progress_pose = pose[:2].copy()
            self.last_progress_t = t
        elif t-self.last_progress_t > 13.:
            self.last_progress_t = t
            self.stall_count += 1
            self.stall_turn_until = t+1.2
            self.event(t, 'proprioceptive_stall_search', count=self.stall_count)
        if t < self.stall_turn_until and t >= self.recovery_until:
            command = np.array([-.06, .05*(-1)**self.stall_count, .22*(-1)**self.stall_count])
            phase = 'proprioceptive_stall_search'
        return self.output(t, command, arm_mode, phase, belief)

    def wall_task(self, t, pose, hits, front, side, total):
        relevant = side + front
        if relevant:
            strongest = max(relevant, key=lambda c: c['force_n'])
            normal = rotate(strongest['normal_base'][:2], pose[2])
            normal /= max(1e-9, np.linalg.norm(normal))
            heading = wrap(math.atan2(normal[1], normal[0])+math.pi/2)
            if abs(wrap(heading-self.wall_heading)) > .65 and t-self.last_turn_event > .75:
                self.event(t, 'contact_normal_changes_wall_direction', True, heading_rad=float(heading))
                self.last_turn_event = t
                self.turn_committed = True
            self.wall_heading = wrap(self.wall_heading+.18*wrap(heading-self.wall_heading))
            self.last_side_touch = t
            self.last_side_pose = pose[:2].copy()
            self.last_side_point = pose[:2]+rotate(strongest['point_base_m'][:2], pose[2])
        error = wrap(self.wall_heading-pose[2])
        command = np.array([.13*max(0., math.cos(error)) if abs(error) < .8 else .015,
                            .025 if t-self.last_side_touch > .25 else -.025 if total > 35. else .012,
                            np.clip(1.5*error, -.38, .38)])
        phase = 'follow_contact_learned_wall'
        if not self.turn_committed and self.last_side_pose is not None and t-self.last_side_touch > 1.0:
            forward = rotate(pose[:2]-self.last_side_pose, -self.wall_heading)[0]
            if forward > .52:
                self.wall_heading = wrap(self.wall_heading+math.pi/2)
                self.turn_committed = True
                self.probe_count += 1
                self.event(t, 'search_after_wall_contact_loss', True,
                           evidence='Previously touched boundary followed by same-arm forward travel; search hypothesis, not certified empty space')
        if not self.turn_committed and self.last_side_pose is None and pose[0] > 2.25:
            self.wall_heading = math.pi/2
            self.turn_committed = True
            self.event(t, 'coarse_prior_default_bend_search', tactile=False)
        return command, phase

    def exit_task(self, t, pose, hits, front, total):
        heading_error = wrap(-pose[2])
        yaw = np.clip(1.5*heading_error, -.35, .35)
        if self.mode == 'settle':
            self.mode = 'acquire_side_boundary'
            self.event(t, 'choose_structural_boundary_probe', rationale='The opening location is unknown; first acquire a continuous room boundary')
        side_hits = [c for c in hits if c['normal_base'][1] < -.65 and c['force_n'] > 2.]
        if self.mode == 'acquire_side_boundary':
            if side_hits or pose[1] > 1.25:
                self.mode = 'follow_side_toward_exit_wall'
                self.event(t, 'side_boundary_follow_started', bool(side_hits),
                           evidence='local side skin' if side_hits else 'coarse prior search limit')
            else:
                return np.array([.12, .12, yaw]), self.mode
        if front:
            points = [pose[:2]+rotate(c['point_base_m'][:2], pose[2]) for c in front]
            observed = float(np.median([p[0] for p in points]))
            self.scan_plane = observed if self.scan_plane is None else .9*self.scan_plane+.1*observed
            if self.mode != 'search_exit_boundary':
                self.mode = 'search_exit_boundary'
                self.scan_start = pose[:2].copy()
                self.scan_direction = -1.
                self.event(t, 'exit_wall_touch_starts_boundary_search', True)
            if t > self.gap_until:
                self.gap_until = -1.
        if self.mode == 'follow_side_toward_exit_wall' and pose[0] > 3.35:
            self.mode = 'search_exit_boundary'
            self.scan_start = pose[:2].copy()
            self.scan_direction = -1.
            self.event(t, 'coarse_far_wall_search_region_entered')
        if self.mode == 'follow_side_toward_exit_wall':
            lateral = -.035 if side_hits and sum(c['force_n'] for c in side_hits) > 25. else .012 if pose[1] < 1.25 else 0.
            return np.array([.17 if abs(heading_error) < .5 else 0., lateral, yaw]), self.mode
        if pose[1] > 1.15:
            self.scan_direction = -1.
        elif pose[1] < -1.15:
            self.scan_direction = 1.
        # The range is a coarse prior only. Touch sets the actual wall standoff.
        target_x = (self.scan_plane-.40) if self.scan_plane is not None else 3.75
        vx = np.clip(.5*(target_x-pose[0]), -.06, .10)
        if total > 35.:
            vx = min(vx, -.025)
        if self.scan_plane is not None and t-self.last_touch > .55 and self.extension > .94:
            if self.gap_until < 0:
                self.gap_until = t+5.
                self.probe_count += 1
                self.event(t, 'boundary_gap_probe_started', True,
                           evidence='Loss of a previously acquired wall; forward traversal tests the opening hypothesis')
        if self.gap_until > t:
            if front:
                self.gap_until = -1.
                self.event(t, 'opening_probe_rejected_by_touch', True)
            else:
                return np.array([.13 if abs(heading_error) < .4 else 0., 0., yaw]), 'probe_possible_exit_opening'
        if self.scan_plane is not None and pose[0] > self.scan_plane+.12:
            return np.array([.16, 0., yaw]), 'continue_beyond_estimated_opening'
        # A blind arm still explores the same broad wall zone; it is not forced to wait for a tactile flag.
        return np.array([vx, .10*self.scan_direction, yaw]), 'search_exit_boundary'

    def clutter_task(self, t, pose, hits, front):
        goal = np.asarray(self.prior['goal_region']['center_xy'])
        direction = goal-pose[:2]
        desired = math.atan2(direction[1], direction[0])
        if front:
            strongest = max(front, key=lambda c: c['force_n'])
            normal = rotate(strongest['normal_base'][:2], pose[2])
            normal /= max(1e-9, np.linalg.norm(normal))
            tangent = np.array([-normal[1], normal[0]])
            choices = [tangent, -tangent]
            # Use the goal and measured boundary only, never the hidden object center or passable side.
            scores = []
            for candidate in choices:
                probe = pose[:2]+.42*candidate+.06*normal
                scores.append(np.linalg.norm(goal-probe)+(.5 if self.map.blocked(probe, .25) else 0.))
            chosen = choices[int(np.argmin(scores))]
            if self.obstacle_tangent is None:
                self.obstacle_tangent = chosen
                self.detour_origin = pose[:2].copy()
                self.event(t, 'touch_selects_obstacle_boundary_detour', True, tangent_xy=chosen.tolist())
                self.wall_follow_until = t+14.
        traversed = (float((pose[:2]-self.detour_origin)@self.obstacle_tangent)
                     if self.obstacle_tangent is not None else 0.)
        if self.obstacle_tangent is not None and traversed < .70 and t < self.wall_follow_until:
            desired = math.atan2(self.obstacle_tangent[1], self.obstacle_tangent[0])
            phase = 'follow_discovered_obstacle_boundary'
        else:
            self.obstacle_tangent = None
            self.detour_origin = None
            phase = 'advance_through_unknown_space_with_guard_hands'
        error = wrap(desired-pose[2])
        command = np.array([.15*max(0., math.cos(error)) if abs(error) < .65 else 0., 0.,
                            np.clip(1.5*error, -.4, .4)])
        if np.linalg.norm(direction) < .15:
            command[:] = 0.
        return command, phase

    def output(self, t, command, arm_mode, phase, belief):
        command = np.asarray(command, dtype=float).copy()
        # DUET's published observation phase is disabled below command norm .1.
        # Keep intended moving probes above that gait deadband; true holds stay zero.
        magnitude = np.linalg.norm(command)
        if .015 < magnitude < .105:
            command *= .11/magnitude
        return {'time_s': t, 'command_body_velocity': np.asarray(command).tolist(), 'height_m': .73,
                'arm_targets': arms_for_time(t, arm_mode, self.extension), 'phase': phase,
                'arm_extension': self.extension, 'probe_count': self.probe_count,
                'contact_recoveries': self.contact_recoveries, 'learned_boundary_cells': len(self.map.cells),
                'belief_mean_xy_yaw': belief['mean_xy_yaw'],
                'runtime_world_pose_input': False, 'camera_input': False,
                'navigation_information': 'shared coarse structure plus contact-acquired local boundary memory'}
