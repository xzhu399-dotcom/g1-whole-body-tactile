"""W03 prior-map stair attempt with tactile riser recovery and tread evidence.

The learned velocity policy has no direct foot-clearance action. Its ability to
climb is measured here; touching a riser, falling, or walking alongside steps
cannot receive stair completion credit. All support contacts remain recorded.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np

from .controllers.unitree_lab import UnitreeLabController
from .localization import TactilePoseFilter
from .run import audit_run, line, save_json, yaw
from .scenes import build_scene, prior_map
from .sensors import RobotLocalSensors, StanceOdometry


class StairTouchSupervisor:
    """Velocity-level contact feedback; no root truth or scene-geometry IDs."""
    def __init__(self, prior, speed=.5, *, allow_reverse=True, start_delay_s=3.):
        self.prior = prior
        self.speed = float(speed)
        self.allow_reverse = bool(allow_reverse)
        self.start_delay_s = float(start_delay_s)
        self.goal = np.asarray(prior['goal_region']['center_xy'])
        self.step_surfaces = sorted([s for s in prior['surfaces'] if s['map_role'] == 'support' and s['name'].startswith('stair_')],
                                    key=lambda s: s['pos'][0])
        self.events = []
        self.riser_events = 0
        self.inferred_supports = set()
        self.recovery_start = None
        self.last_riser_event = -100.

    def update(self, time_s, belief, local_skin, odometry):
        t = float(time_s)
        pose = np.asarray(belief['mean_xy_yaw'])
        command = np.zeros(3)
        phase = 'settle'
        if t >= self.start_delay_s:
            c, s = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[c, -s], [s, c]])
            # Height comes from proprioceptive support integration, never from
            # the known tread height or true base height as a pose correction.
            height = odometry['base_height_estimate_m']
            if height is not None:
                for hit in local_skin:
                    if hit['body_part'] not in ('foot', 'ankle') or not hit['is_support'] or hit['force_n'] < 30.:
                        continue
                    p = np.asarray(hit['point_base_m'])
                    xy = pose[:2]+rotation@p[:2]
                    z = height+p[2]
                    for surface in self.step_surfaces:
                        center, half = np.asarray(surface['pos']), np.asarray(surface['size'])
                        if (np.all(abs(xy-center[:2]) <= half[:2]+.025)
                                and abs(z-center[2]-half[2]) < .045 and surface['name'] not in self.inferred_supports):
                            self.inferred_supports.add(surface['name'])
                            self.events.append({'time_s': t, 'kind': 'tactile_prior_tread_support_hypothesis',
                                                'nominal_tread': surface['name'], 'side': hit['side'],
                                                'estimated_contact_xyz': [*xy, z],
                                                'evaluation_confirmation': False})
            riser = [h for h in local_skin if h['body_part'] in ('foot', 'ankle', 'shin')
                     and h['force_n'] >= 12. and h['normal_base'][0] < -.45 and abs(h['normal_base'][2]) < .65]
            if riser and t-self.last_riser_event > 1.7:
                self.last_riser_event = t
                self.recovery_start = t
                self.riser_events += 1
                self.events.append({'time_s': t, 'kind': 'riser_touch_stop_withdraw_reapproach' if self.allow_reverse else 'riser_touch_reduce_speed_and_recenter',
                                    'parts': sorted({h['body_part'] for h in riser}),
                                    'sides': sorted({h['side'] for h in riser}),
                                    'peak_normal_force_n': max(h['force_n'] for h in riser),
                                    'attempt': self.riser_events})
            if self.recovery_start is not None and t-self.recovery_start < (.65 if self.allow_reverse else .25):
                age = t-self.recovery_start
                phase = 'riser_touch_pause' if age < .20 else 'riser_touch_withdraw'
                command[0] = 0. if age < .20 else -.35
                if not self.allow_reverse:
                    # This gait was trained for forward travel. Abrupt zero or
                    # reverse commands during a loaded stair step destabilized
                    # development trials. Keep stepping while touch corrects
                    # pose/height and briefly reduce the commanded progression.
                    phase = 'riser_touch_reduce_speed_and_recenter'
                    command[0] = .75*self.speed
                    target = np.clip(np.arctan2(self.goal[1]-pose[1], .7), -.15, .15)
                    error = (target-pose[2]+np.pi)%(2*np.pi)-np.pi
                    command[2] = np.clip(.5*error, -.2, .2)
            else:
                phase = 'tactile_stair_reapproach' if self.riser_events else 'prior_stair_approach'
                error_y = self.goal[1]-pose[1]
                desired_heading = np.clip(np.arctan2(error_y, .7), -.20, .20)
                heading_error = (desired_heading-pose[2]+np.pi)%(2*np.pi)-np.pi
                command[2] = np.clip(1.5*heading_error, -.2, .2)
                command[0] = self.speed if abs(heading_error) < .35 else 0.
                if np.linalg.norm(pose[:2]-self.goal) < .12:
                    command[:] = 0.; phase = 'estimated_landing_goal'
        return {'time_s': t, 'command_body_velocity': command.tolist(), 'phase': phase,
                'riser_recovery_count': self.riser_events, 'inferred_tread_supports': sorted(self.inferred_supports),
                'body_contact_recoveries': self.riser_events, 'probe_count': self.riser_events,
                'belief_mean_xy_yaw': belief['mean_xy_yaw'], 'runtime_world_pose_input': False,
                'camera_input': False, 'arms': 'learned 29-joint policy; no independent hand sweeps',
                'foot_motion': 'learned gait with contact-triggered pause, backward withdrawal and reapproach; no scripted foot teleport or leg override'}


class StairEvaluator:
    """Independent native-contact support and elevated-landing completion."""
    def __init__(self, model, truth):
        self.model, self.truth = model, truth
        self.required = {p['name'] for p in truth['checkpoints']}
        self.support_samples = {}
        self.landing_last_loaded_time = {}
        self.landing_load_recorded = set()
        self.confirmed = set()
        self.events = []
        self.last_xy = None
        self.path = 0.
        self.errors = []
        self.max_tilt = self.max_force = 0.
        self.non_support_touch = False

    def observe(self, data, belief, surface_rows, native):
        actual = np.r_[data.qpos[:2], yaw(data.qpos[3:7])]
        if self.last_xy is not None: self.path += float(np.linalg.norm(actual[:2]-self.last_xy))
        self.last_xy = actual[:2].copy()
        error = actual-np.asarray(belief['mean_xy_yaw']); error[2] = (error[2]+np.pi)%(2*np.pi)-np.pi
        self.errors.append(error)
        tilt = float(np.arccos(np.clip(1-2*(data.qpos[4]**2+data.qpos[5]**2), -1., 1.)))
        self.max_tilt = max(self.max_tilt, tilt)
        hits = set()
        for row in surface_rows:
            self.max_force = max(self.max_force, row['normal_force_n'])
            self.non_support_touch |= not row['is_support'] and row['normal_force_n'] >= 1.
            if row['body_part'] not in ('foot', 'ankle') or row['reaction_normal_world'][2] < .7 or row['normal_force_n'] < 30.:
                continue
            contact = native[row['contact_index']]
            other = contact[2] if contact[1] == row['geom_id'] else contact[1]
            name = self.model.geom(other).name
            if name.startswith('scene__support__stair_'):
                tread = 'tread_'+name.rsplit('_', 1)[-1]
                checkpoint = next(c for c in self.truth['checkpoints'] if c['name'] == tread)
                if abs(row['point_world_m'][2]-checkpoint['height_m']) < .025:
                    hits.add((tread, row['side']))
            elif name == 'scene__support__upper_landing':
                hits.add(('upper_landing', row['side']))
        for key in set(self.support_samples)|hits:
            self.support_samples[key] = self.support_samples.get(key, 0)+1 if key in hits else 0
            if key[0] == 'upper_landing' and self.support_samples[key] >= 4:
                # Four sampled contacts span at least60ms from first to last.
                self.landing_last_loaded_time[key[1]] = float(data.time)
                if key[1] not in self.landing_load_recorded:
                    self.landing_load_recorded.add(key[1])
                    self.events.append({'time_s': float(data.time), 'kind': 'landing_foot_loaded_for_60ms',
                                        'side': key[1], 'minimum_force_n': 30., 'sample_span_s': .06})
            if self.support_samples[key] >= 3 and key[0] not in self.confirmed:
                self.confirmed.add(key[0])
                self.events.append({'time_s': float(data.time), 'kind': 'native_loaded_tread_support_confirmed',
                                    'checkpoint': key[0], 'side': key[1], 'minimum_force_n': 30.,
                                    'consecutive_50hz_samples': self.support_samples[key]})
        if data.qpos[2] < .35 or tilt > np.pi/3 or not np.isfinite(data.qpos).all():
            return 'fall', False, actual.tolist()
        goal = self.truth['goal']
        height_ok = data.qpos[2] > goal['support_height_m']+.40
        support_ok = all(float(data.time)-self.landing_last_loaded_time.get(side, -100.) <= 1. for side in ('left', 'right'))
        feet_inside = False
        if support_ok and self.required <= self.confirmed:
            landing_id = self.model.geom('scene__support__upper_landing').id
            landing_center = data.geom_xpos[landing_id, :2]
            landing_half = self.model.geom_size[landing_id, :2]
            foot_geoms = [i for i in range(self.model.ngeom)
                          if 'ankle_roll_link__' in self.model.geom(i).name
                          and self.model.geom(i).name.startswith('robot__')
                          and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])]
            # Bounding spheres conservatively contain every collision shape,
            # including the full-foot shell and native sole support spheres.
            feet_inside = bool(foot_geoms) and all(np.all(
                abs(data.geom_xpos[i, :2]-landing_center)+self.model.geom_rbound[i] <= landing_half-.005)
                for i in foot_geoms)
        success = bool(height_ok and tilt < np.deg2rad(20.) and feet_inside and support_ok and self.required <= self.confirmed)
        return ('goal_reached' if success else None), success, actual.tolist()

    def summary(self):
        errors = np.asarray(self.errors)
        return {'path_length_m': self.path, 'xy_pose_rmse_m': float(np.sqrt(np.mean(np.sum(errors[:, :2]**2, axis=1)))),
                'yaw_pose_rmse_deg': float(np.rad2deg(np.sqrt(np.mean(errors[:, 2]**2)))),
                'final_pose_error_xy_yaw': errors[-1].tolist(),
                'maximum_tilt_deg': float(np.rad2deg(self.max_tilt)), 'maximum_sampled_normal_force_n': self.max_force,
                'required_checkpoints_verified': sorted(self.confirmed & self.required),
                'required_checkpoint_count': len(self.required), 'non_support_contact_observed': self.non_support_touch}


def execute(output, *, variant=1, seed=1, duration=35., speed=.5, cohort='development', controller_kind='unitree_lab'):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model, data, truth = build_scene('W03', variant)
    prior = prior_map('W03', variant)
    if controller_kind == 'unitree_lab': controller = UnitreeLabController(model)
    elif controller_kind == 'duet':
        from .controllers.duet import DuetController
        controller = DuetController(model, transfer=True)
    elif controller_kind == 'rough_prior':
        from .controllers.rough_prior import RoughPriorController
        controller = RoughPriorController(model, prior, transfer=True)
    else: raise ValueError('Unknown controller')
    rng = np.random.default_rng(seed)
    actual_initial = np.asarray(prior['prior_start_pose_xy_yaw'])+rng.normal(0., prior['initial_pose_std'])
    controller.reset(data, base_position=(*actual_initial[:2], .74 if controller_kind == 'rough_prior' else .8), yaw=actual_initial[2])
    sensors = RobotLocalSensors(model, seed=seed+1000)
    odometry = StanceOdometry(sensors, initial_ground_height=prior['ground_height_m'])
    belief_filter = TactilePoseFilter(prior, prior['prior_start_pose_xy_yaw'], prior['initial_pose_std'], seed=seed+2000)
    navigator = StairTouchSupervisor(prior, speed=speed, allow_reverse=controller_kind != 'rough_prior',
                                    start_delay_s=0. if controller_kind == 'rough_prior' else 3.)
    vertical_estimator = None
    pose_proposals = None
    if controller_kind == 'rough_prior':
        from .stair_height import TactilePriorHeight
        from .stair_touch_recovery import RiserPoseProposals
        vertical_estimator = TactilePriorHeight(prior)
        pose_proposals = RiserPoseProposals(prior, seed=seed+3000)
    evaluator = StairEvaluator(model, truth)
    mujoco.mj_saveModel(model, str(output/'model.mjb'), None)
    model_hash = hashlib.sha256((output/'model.mjb').read_bytes()).hexdigest()
    save_json(output/'prior_map.json', prior); save_json(output/'evaluator_truth.json', truth)
    save_json(output/'controller.json', controller.audit())
    protocol = {'revision': 'W03_tactile_riser_recovery_v07_structural_ascent', 'controller_kind': controller_kind,
                'speed_command_m_s': speed, 'sample_dt_s': .02, 'duration_limit_s': duration,
                'riser_trigger': 'foot/ankle/shin; force>=12N; reaction normal x<-.45 and abs(z)<.65',
                'response': ('0.25s at75% forward command with tactile pose recentering;learned step cycle continues' if controller_kind == 'rough_prior' else
                             '0.20s pause,0.45s backward command -0.35m/s,then learned gait reapproach'),
                'contact_confirmation': '30N upward foot load on each real tread for three consecutive sampled frames',
                'completion': 'Every tread loaded;each foot landing load spans60ms within last1s;entire current foot collision bounds inside landing;pelvis above landing+0.40m;tilt<20deg.',
                'evaluator_change': 'Structural stair ascent replaces tiny center target and simultaneous double-support requirement;previous rejected development runs remain unchanged.',
                'no_inputs': ['runtime world pose', 'counterpart identity', 'camera', 'live heightmap'],
                'stair_height_used_to_correct_odometry': False,
                'separate_tactile_prior_vertical_estimator': controller_kind == 'rough_prior',
                'nominal_prior_elevation_prediction_to_controller': controller_kind == 'rough_prior',
                'rough_prior_elevation_uncertainty': '85th support-height percentile of17 weighted pose hypotheses',
                'unexplained_riser_touch_pose_proposal': 'Only max particle inlier<.05;compatible prior finite faces;35% mixture weight;no evaluator pose.',
                'status': 'candidate protocol; retain falls and zero-contact attempts'}
    save_json(output/'protocol.json', protocol)
    protocol_hash = hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()
    save_json(output/'sensor_contract.json', {'sensor': asdict(sensors.config), 'pose_filter': asdict(belief_filter.config),
              'permitted': 'Nominal map, uncertain initial pose, encoder/IMU/robot-local skin packets.',
              'forbidden': 'Runtime root pose/displacement, counterpart identity, RGB/depth/live heightmap.',
              'flat_support_height_constraint': False, 'stair_support_retained': True,
              'contact_sampling_hz': 50, 'physics_hz': 500})
    snapshot = output/'source_snapshot'; snapshot.mkdir()
    for path in Path(__file__).parent.rglob('*.py'):
        dest = snapshot/path.relative_to(Path(__file__).parent); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, dest)
    source_paths = [Path(__file__), Path(__file__).with_name('sensors.py'), Path(__file__).with_name('localization.py'),
                    Path(__file__).with_name('scenes.py'), Path(__file__).with_name('run.py'),
                    Path(__file__).parent/'controllers/duet.py', Path(__file__).parents[1]/'sim.py',
                    Path(__file__).parents[1]/'walking.py']
    if controller_kind == 'unitree_lab': source_paths.append(Path(__file__).parent/'controllers/unitree_lab.py')
    if controller_kind == 'rough_prior':
        source_paths += [Path(__file__).parent/'controllers/rough_prior.py', Path(__file__).with_name('stair_height.py'),
                         Path(__file__).with_name('stair_touch_recovery.py'),
                         Path(__file__).parent/'controllers/unitree_lab.py']
    source_hashes = {str(p.relative_to(Path(__file__).parents[2])): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    save_json(output/'source_hashes.json', source_hashes)
    times, poses, velocities, steps, controls, motor_forces, beliefs, commands, observations = [], [], [], [], [], [], [], [], []
    result, success, action = None, False, None
    with (gzip.open(output/'native_contacts.jsonl.gz', 'wt', encoding='utf-8') as native_log,
          gzip.open(output/'sensor_surface_contacts.jsonl.gz', 'wt', encoding='utf-8') as surface_log,
          gzip.open(output/'permitted_inputs.jsonl.gz', 'wt', encoding='utf-8') as inputs_log,
          gzip.open(output/'navigation.jsonl.gz', 'wt', encoding='utf-8') as nav_log,
          gzip.open(output/'evaluator.jsonl.gz', 'wt', encoding='utf-8') as eval_log):
        for k in range(round(duration/controller.dt)):
            if k % round(.02/controller.dt) == 0:
                controller.apply_control(data); mujoco.mj_forward(model, data)
                proprio = sensors.proprioception(data)
                native, surface, local = sensors.read_contacts(data, k)
                increment = odometry.update(data.time, proprio, local)
                if increment['dt_s'] > 0:
                    belief_filter.predict(increment['delta_body_xy_m'], increment['delta_yaw_rad'], increment['dt_s'],
                                          translation_std_m=increment['translation_std_m'], yaw_std_rad=increment['yaw_std_rad'])
                raw_increment = increment
                vertical_event = None
                if vertical_estimator is not None:
                    increment, vertical_event = vertical_estimator.update(data.time, raw_increment, local,
                                                                         belief_filter.particles, belief_filter.weights)
                proposal_event = None
                if pose_proposals is not None:
                    proposal_event = pose_proposals.update(data.time, belief_filter, local,
                                                          increment['base_height_estimate_m'], increment['height_std_m'])
                belief_filter.update_contacts(data.time, sensors.public_contacts(local),
                                             base_height_m=increment['base_height_estimate_m'], height_std_m=increment['height_std_m'])
                belief = belief_filter.estimate()
                action = navigator.update(data.time, belief, local, increment)
                controller.set_command(action['command_body_velocity'])
                if controller_kind == 'rough_prior':
                    controller.set_perception(proprio, increment, belief, sensors,
                                              particles=belief_filter.particles, weights=belief_filter.weights)
                result, success, actual = evaluator.observe(data, belief, surface, native)
                line(native_log, {'step': k, 'time_s': float(data.time), 'contacts': native})
                for row in surface:
                    contact = native[row['contact_index']]; other = contact[2] if contact[1] == row['geom_id'] else contact[1]
                    row['counterpart_geom_name'] = model.geom(other).name
                    row['counterpart_role'] = ('support' if model.geom(other).name.startswith('scene__support__') else
                                               'flat_ground' if model.geom(other).type == mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle')
                    line(surface_log, row)
                line(inputs_log, {'time_s': float(data.time), 'step': k, 'proprioception': proprio,
                                  'local_skin': local, 'derived_odometry': raw_increment,
                                  'map_tactile_height': vertical_event, 'tactile_pose_proposal': proposal_event})
                line(nav_log, {'time_s': float(data.time), 'step': k, 'belief': belief, 'action': action,
                               'independent_contacts_fused': belief_filter.used_contacts})
                line(eval_log, {'time_s': float(data.time), 'step': k, 'actual_pose_xy_yaw': actual, 'task_result': result})
                times.append(float(data.time)); poses.append(data.qpos.copy()); velocities.append(data.qvel.copy()); steps.append(k)
                controls.append(data.ctrl.copy()); motor_forces.append(data.actuator_force.copy())
                beliefs.append(belief['mean_xy_yaw']); commands.append(action['command_body_velocity'])
                observations.append(controller.last_observation.copy())
                if result: break
            controller.step(data)
        if times and data.time <= times[-1]: controller.step(data)
        times.append(float(data.time)); poses.append(data.qpos.copy()); velocities.append(data.qvel.copy()); steps.append(controller.counter)
    np.savez_compressed(output/'trajectory.npz', time_s=times, qpos=poses, qvel=velocities, physics_step=steps,
                        torque=motor_forces, actuator_control=controls, belief_mean_xy_yaw=beliefs, command_body_velocity=commands, policy_observation=observations)
    save_json(output/'final_belief.json', belief_filter.snapshot()); save_json(output/'navigation_events.json', navigator.events)
    if vertical_estimator is not None: save_json(output/'vertical_pose_events.json', vertical_estimator.events)
    if pose_proposals is not None: save_json(output/'pose_proposal_events.json', pose_proposals.events)
    save_json(output/'task_evidence.json', {'evaluator_support_events': evaluator.events,
                                          'completion_requires': protocol['completion']})
    metrics = {'schema': 'restart_prior_map_tactile_trial_v1', 'run_id': output.name, 'family_id': 'W03', 'group_id': 'W03',
               'variant': variant, 'trial_id': seed, 'seed': seed, 'cohort': cohort, 'strategy': 'active_touch',
               'success': success, 'completed': success, 'termination_reason': result or 'time_limit',
               'simulated_duration_s': float(data.time), 'duration_s': float(data.time), 'sampled_frames': len(times)-1,
               'physics_dt_s': controller.dt, 'control_dt_s': .02, 'contact_sampling_dt_s': .02,
               'start_prior': prior['prior_start_pose_xy_yaw'], 'actual_initial_pose_evaluator_only': actual_initial.tolist(),
               'model_sha256': model_hash, 'tactile_enabled': True, 'independent_contacts_fused': belief_filter.used_contacts,
               'body_contact_recoveries': navigator.riser_events, 'active_probes_selected': navigator.riser_events,
               'last_navigation_phase': action['phase'], 'whole_body_skin': True, 'camera_to_controller': False,
               'runtime_world_pose_to_navigation': False, 'controller_kind': controller_kind,
               'protocol_sha256': protocol_hash, 'source_sha256': source_hashes,
               'executed_scope': 'Complete W03 ascent attempted with a candidate learned gait and tactile riser recovery; only independently confirmed treads count.',
               'odometry': 'Current-contact Jacobian/encoder/IMU integration; no flat-plane height correction on stairs.',
               'arms': 'Learned full-body actions' if controller_kind in ('unitree_lab', 'rough_prior') else 'DUET default arm PD; no active hand sweep',
               'prior_elevation_prediction_input': controller_kind == 'rough_prior', 'live_heightmap_input': False,
               'map_tactile_vertical_pose_correction': controller_kind == 'rough_prior',
               'feet': ('Learned rough gait; tactile riser speed reduction/recentering with continuous step cycling;native support spheres.' if controller_kind == 'rough_prior' else
                        'Learned walking gait; tactile riser pause/withdraw/reapproach; native support spheres, no claimed fine sole surface.'),
               'inferred_tread_supports': sorted(navigator.inferred_supports),
               'external_wrenches_applied': bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),
               'runtime_root_state_assignment': False, 'wallclock_s': time.perf_counter()-started, **evaluator.summary()}
    save_json(output/'metrics.json', metrics)
    audit_run(output)
    print(json.dumps(metrics, separators=(',', ':')), flush=True)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--variant', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1); parser.add_argument('--duration', type=float, default=35.)
    parser.add_argument('--speed', type=float, default=.5); parser.add_argument('--controller', choices=('unitree_lab', 'duet', 'rough_prior'), default='unitree_lab')
    parser.add_argument('--cohort', choices=('development', 'measured', 'control'), default='development')
    args = parser.parse_args()
    execute(args.output, variant=args.variant, seed=args.seed, duration=args.duration, speed=args.speed,
            cohort=args.cohort, controller_kind=args.controller)
