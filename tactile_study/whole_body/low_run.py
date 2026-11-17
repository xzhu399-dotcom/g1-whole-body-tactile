"""Execute matched whole-body versus distal-skin confined-space attempts."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np

from .low_prior import public_prior, prior_sha256
from .common import prepare_skin, support_skin, filter_skin, NavigationUncertainty
from .low_scenes import build_low_scene
from .low_tasks import WholeBodyLowNavigator, CoarseOdometryBelief
from .low_controllers import BodyAwareCrawlController
from tactile_study.restart.controllers.homie_waist_lean import HomieWaistLean
from tactile_study.restart.controllers.c02_waist_tasks import StructuralDuckEvaluator, robot_projection_bounds
from tactile_study.restart.controllers.low_tasks import horizontal_heading
from tactile_study.restart.controllers.collision_extents import RobotCollisionExtents
from tactile_study.restart.controllers.duet import gravity
from tactile_study.restart.navigation import wrap
from tactile_study.restart.sensors import RobotLocalSensors, StanceOdometry
from tactile_study.restart.run import save_json, line, audit_run

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STUDY = ROOT / 'study/tactile_navigation_whole_body'

SOURCES = ['whole_body/common.py', 'whole_body/low_prior.py',
           'whole_body/low_scenes.py', 'whole_body/low_tasks.py', 'whole_body/low_run.py',
           'whole_body/low_controllers.py',
           'uncertain_map/coarse_prior.py', 'uncertain_map/low_prior.py',
           'uncertain_map/low_tasks.py', 'uncertain_map/low_scenes.py',
           'restart/scenes.py', 'restart/sensors.py', 'restart/navigation.py', 'restart/run.py',
           'restart/controllers/crawl.py', 'restart/controllers/homie.py',
           'restart/controllers/homie_waist_lean.py', 'restart/controllers/c02_waist_tasks.py',
           'restart/controllers/low_tasks.py', 'restart/controllers/collision_extents.py',
           'restart/controllers/qualification.py', 'restart/controllers/duet.py',
           'sim.py', 'walking.py']


def source_hashes():
    source = Path(__file__).parents[1]
    return {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in SOURCES}


class UncertainDuckEvaluator(StructuralDuckEvaluator):
    """Keep the aperture checkpoint, permit recovery anywhere in the exit corridor."""
    def __init__(self, model, truth):
        super().__init__(model, truth)
        walls = [o for o in truth['obstacles'] if o['name'].startswith('corridor_side_')]
        negative, positive = sorted(walls, key=lambda o: o['pos'][1])
        self.exit_y_bounds = [negative['pos'][1] + negative['size'][1], positive['pos'][1] - positive['size'][1]]
        self.far = max(item['pos'][0]+item['size'][0] for item in truth['obstacles'] if not item['name'].startswith('corridor_side_'))

    def observe(self, data, belief, surfaces):
        # Parent computes exact aperture/checkpoint and native support evidence.
        reason, success, pose = super().observe(data, belief, surfaces)
        if reason in ('crouch_fall', 'non_bipedal_floor_support'):
            return reason, False, pose
        feet = self.support_history[-1][1]
        q = data.qpos[3:7]
        tilt = float(np.arccos(np.clip(1 - 2 * (q[1]**2 + q[2]**2), -1, 1)))
        condition = bool(len(self.checkpoints) == len(self.truth['checkpoints'])
                         and self.minimum_rear_x >= self.far + .02 and data.qpos[2] > .65
                         and tilt < np.deg2rad(25) and feet and self.posture_violations == 0
                         and self.exit_y_bounds[0] <= data.qpos[1] <= self.exit_y_bounds[1])
        if condition:
            if getattr(self, 'exit_corridor_hold_start', None) is None:
                self.exit_corridor_hold_start = float(data.time)
        else:
            self.exit_corridor_hold_start = None
        both = set().union(*(row[1] for row in self.support_history)) == {'left', 'right'}
        if self.exit_corridor_hold_start is not None and data.time - self.exit_corridor_hold_start >= .20 and both:
            self.verified_exit = True
            return 'duck_whole_body_exit_and_upright_recovery', True, pose
        self.verified_exit = False
        return None, False, pose

    def summary(self):
        value = super().summary()
        value['completion_criterion'] = 'Actual aperture low checkpoint; entire collision body beyond duct by2cm; feet-only upright recovery held200ms anywhere inside actual exit corridor; no touch quota.'
        value['exit_corridor_y_bounds_m'] = self.exit_y_bounds
        return value


class CrawlPassageEvaluator:
    """Independent geometric passage score, with no touch/posture-change quota."""
    def __init__(self, model, truth, family):
        self.model, self.truth, self.family = model, truth, family
        self.extents = RobotCollisionExtents(model)
        items = [o for o in truth['obstacles'] if not o['name'].startswith('corridor_side_')]
        self.far = max(o['pos'][0] + o['size'][0] for o in items)
        boundaries = [o for o in truth['obstacles'] if o['name'].startswith('corridor_side_')]
        negative = min(boundaries, key=lambda o: o['pos'][1])
        positive = max(boundaries, key=lambda o: o['pos'][1])
        self.y_bounds = [negative['pos'][1] + negative['size'][1], positive['pos'][1] - positive['size'][1]]
        self.errors, self.support = [], []
        self.checkpoints = set()
        self.previous = None
        self.path_length = self.max_force = 0.
        self.rear = self.top = None
        self.verified_exit = False
        self.initial_spread = self.minimum_spread = None

    def observe(self, data, belief, surfaces):
        pose = np.r_[data.qpos[:2], horizontal_heading(data, True)]
        difference = pose - np.asarray(belief['mean_xy_yaw'])
        difference[2] = wrap(difference[2])
        self.errors.append(difference)
        if self.previous is not None:
            self.path_length += float(np.linalg.norm(pose[:2] - self.previous))
        self.previous = pose[:2].copy()
        if surfaces:
            self.max_force = max(self.max_force, max(row['normal_force_n'] for row in surfaces))
        if data.time > 2 and (data.qpos[2] < .10 or gravity(data.qpos[3:7])[0] < .5):
            return 'crawl_collapse_or_loss_of_prone_support', False, pose.tolist()
        _, self.top = self.extents.bounds(data, np.array([0., 0., 1.]))
        self.rear, _ = self.extents.bounds(data, np.array([1., 0., 0.]))
        for checkpoint in self.truth['checkpoints']:
            if (abs(pose[0] - checkpoint['plane_x_m']) <= .10
                    and checkpoint['y_interval_m'][0] <= pose[1] <= checkpoint['y_interval_m'][1]
                    and self.top <= checkpoint['maximum_robot_surface_z_m']):
                self.checkpoints.add(checkpoint['name'])
        parts = {row['body_part'] for row in surfaces if row['is_support'] and row['normal_force_n'] >= 8.}
        self.support = [(t, p) for t, p in self.support if data.time - t <= .30]
        self.support.append((float(data.time), parts))
        combined = set().union(*(p for _, p in self.support))
        stable_support = bool(combined & {'foot', 'ankle'}) and bool(combined & {'hand', 'wrist', 'forearm'})
        spread = np.mean([abs(data.qpos[self.model.jnt_qposadr[self.model.joint(f'{side}_hip_roll_joint').id]]) for side in ('left', 'right')])
        if 4 < data.time < 6:
            self.initial_spread = float(spread)
        if data.time > 8:
            self.minimum_spread = float(spread) if self.minimum_spread is None else min(self.minimum_spread, float(spread))
        self.verified_exit = bool(len(self.checkpoints) == len(self.truth['checkpoints'])
                                  and self.rear > self.far + .02 and stable_support
                                  and self.y_bounds[0] < pose[1] < self.y_bounds[1])
        return ('prone_whole_body_passage_completed' if self.verified_exit else None), self.verified_exit, pose.tolist()

    def summary(self):
        errors = np.asarray(self.errors)
        return {'path_length_m': self.path_length,
                'xy_pose_rmse_m': float(np.sqrt(np.mean(np.sum(errors[:, :2] ** 2, axis=1)))),
                'yaw_pose_rmse_deg': float(np.rad2deg(np.sqrt(np.mean(errors[:, 2] ** 2)))),
                'final_pose_error_xy_yaw': errors[-1].tolist(),
                'maximum_sampled_normal_force_n': self.max_force,
                'required_checkpoints_verified': sorted(self.checkpoints),
                'terminal_collision_rear_x_m': self.rear, 'actual_last_structure_far_plane_x_m': self.far,
                'final_robot_surface_top_m': self.top, 'structural_whole_body_exit_verified': self.verified_exit,
                'standing_transition_demonstrated': False,
                'hip_spread_reduction_rad': None if self.initial_spread is None or self.minimum_spread is None else self.initial_spread - self.minimum_spread,
                'completion_criterion': 'Every physical low-clearance checkpoint plus entire collision body beyond last structure by2cm with recent upper-limb/foot support; no contact-count or commanded-tuck requirement.'}


def execute(output, *, family='C01', variant=1, seed=1, duration=45.,
            strategy='whole_body', navigation_uncertainty='nominal', cohort='development', study_root=None, protocol=None):
    output = Path(output).resolve()
    root = Path(study_root or DEFAULT_STUDY).resolve()
    if output.exists():
        raise FileExistsError(f'Preserved existing run: {output}')
    frozen = None
    if cohort != 'development':
        if protocol is None:
            raise ValueError('Measured/control runs require frozen protocol')
        frozen = json.loads(Path(protocol).read_text(encoding='utf-8'))
        if source_hashes() != frozen['source_hashes']:
            raise ValueError('Source files differ from frozen campaign')
    output.mkdir(parents=True)
    started = time.perf_counter()
    executed_hashes = source_hashes()
    model, data, truth = build_low_scene(family, variant)
    prior = public_prior(family)
    crawl = family in ('C01', 'C03')
    controller = BodyAwareCrawlController(model, transfer=True, control_dt=.008) if crawl else HomieWaistLean(model)
    initial = np.asarray(prior['prior_start_pose_xy_yaw']) + np.random.default_rng(seed).normal(0., prior['initial_pose_std'])
    if crawl:
        controller.reset(data, pose='crawl', base_position=(*initial[:2], .25), yaw=initial[2])
    else:
        controller.reset(data, base_position=(*initial[:2], .8), yaw=initial[2])
    sensors = RobotLocalSensors(model, seed=1000 + seed, navigation_axis='body_z' if crawl else 'body_x')
    odometry = StanceOdometry(sensors, initial_ground_height=0., flat_support_height_constraint=False)
    estimator = CoarseOdometryBelief(prior)
    navigator = WholeBodyLowNavigator(prior, family, strategy=strategy)
    uncertainty = NavigationUncertainty(seed=seed+4000, profile=navigation_uncertainty)
    evaluator = CrawlPassageEvaluator(model, truth, family) if crawl else UncertainDuckEvaluator(model, truth)
    for name, value in [('prior_map.json', prior), ('evaluator_truth.json', truth), ('controller.json', controller.audit()),
                        ('sensor_contract.json', {'allowed': 'Common limb-support/Jacobian odometry, IMU, encoders, family-wide coarse prior; whole-body or distal-only environmental skin',
                         'prohibited': 'Runtime scene queries, actual pose, counterpart identity, exact layout or route waypoints, cameras',
                         'strategy': strategy, 'navigation_uncertainty': uncertainty.contract(), 'sampling_hz': 50, 'sensor': asdict(sensors.config),
                         'support_classifier': 'common_limb_support_only; broad-body upward contacts remain task skin',
                         'skin_off_scope': 'distal_only masks head/torso/proximal limbs from all navigation/reflex/map updates; common stance-limb odometry remains'})]:
        save_json(output / name, value)
    save_json(output / 'executed_scope.json', {'initial_posture': 'prone' if crawl else 'upright',
              'final_required_posture': 'prone' if crawl else 'upright',
              'executed_motion': 'Learned crawl plus bounded physical torso-pitch residual, local body-clearance steering and limb tuck' if crawl else 'Learned crouch with compact guard, body-contact waist fold and candidate-side steering',
              'pose_limit': 'Conservative odometry plus touch-derived local obstacle sketch; accurate global localization is not claimed',
              'success_does_not_require_touch': True})
    snapshot = output / 'source_snapshot'
    source_root = Path(__file__).parents[1]
    for name in SOURCES:
        destination = snapshot / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / name, destination)
    mujoco.mj_saveModel(model, str(output / 'model.mjb'), None)
    digest = hashlib.sha256((output / 'model.mjb').read_bytes()).hexdigest()
    cache = root / 'compiled_models'
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / (digest + '.mjb')
    if cached.exists():
        (output / 'model.mjb').unlink()
        os.link(cached, output / 'model.mjb')
    else:
        try:
            os.link(output / 'model.mjb', cached)
        except FileExistsError:
            pass
    times, poses, velocities, steps, controls, forces, beliefs, commands, observations = ([] for _ in range(9))
    reason, success, action = None, False, None
    touch_frames = 0
    with gzip.open(output / 'native_contacts.jsonl.gz', 'wt', encoding='utf-8') as native_log, \
         gzip.open(output / 'sensor_surface_contacts.jsonl.gz', 'wt', encoding='utf-8') as surface_log, \
         gzip.open(output / 'permitted_inputs.jsonl.gz', 'wt', encoding='utf-8') as inputs_log, \
         gzip.open(output / 'navigation.jsonl.gz', 'wt', encoding='utf-8') as navigation_log, \
         gzip.open(output / 'evaluator.jsonl.gz', 'wt', encoding='utf-8') as evaluation_log:
        for step in range(round(duration / controller.dt)):
            if step % round(.02 / controller.dt) == 0:
                controller.apply_control(data)
                mujoco.mj_forward(model, data)
                proprioception = sensors.proprioception(data)
                native, surfaces, measured_local = sensors.read_contacts(data, step)
                prepared_local = prepare_skin(measured_local, sensors=sensors)
                support_local = support_skin(prepared_local)
                increment = uncertainty.apply_increment(float(data.time), odometry.update(data.time, proprioception, support_local))
                if increment['dt_s'] > 0:
                    estimator.predict(increment)
                belief = estimator.estimate()
                permitted_local = filter_skin(prepared_local, strategy)
                angle = belief['mean_xy_yaw'][2]
                offset, _ = robot_projection_bounds(model, sensors.shadow, np.array([np.cos(angle), -np.sin(angle), 0.]))
                lateral_bounds = robot_projection_bounds(model, sensors.shadow, np.array([np.sin(angle), np.cos(angle), 0.]))
                action = navigator.update(data.time, belief, permitted_local, body_rear_offset_x_m=offset,
                                          body_lateral_bounds_m=lateral_bounds)
                controller.set_command(action['command_body_velocity'], height=action['height_m'],
                                       arm_targets=action['arm_targets'], waist_lean_rad=action['waist_lean_rad'])
                if crawl:
                    controller.set_posture(tuck=action['posture_tuck'])
                    controller.set_torso_pitch(action['crawl_torso_pitch_rad'])
                reason, success, actual = evaluator.observe(data, belief, surfaces)
                if reason is None and navigator.requested_stop_reason:
                    reason = navigator.requested_stop_reason
                line(native_log, {'step': step, 'time_s': float(data.time), 'contacts': native})
                for row in surfaces:
                    contact = native[row['contact_index']]
                    other = contact[2] if contact[1] == row['geom_id'] else contact[1]
                    row['counterpart_geom_name'] = model.geom(other).name
                    row['counterpart_role'] = 'flat_ground' if model.geom(other).type == mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle'
                    line(surface_log, row)
                touch_frames += int(any(not row['is_support'] for row in measured_local))
                line(inputs_log, {'step': step, 'time_s': float(data.time), 'proprioception': proprioception,
                                  'local_skin': permitted_local, 'derived_odometry': increment,
                                  'derived_body_rear_offset_x_m': offset,
                                  'derived_body_lateral_bounds_m': list(lateral_bounds),
                                  'environment_skin_available': True,
                                  'tactile_coverage': strategy, 'navigation_uncertainty': navigation_uncertainty,
                                  'uncertainty_profile': navigation_uncertainty,
                                  'support_odometry_skin_only': support_local,
                                  'support_odometry_shared_between_conditions': True})
                line(navigation_log, {'step': step, 'time_s': float(data.time), 'belief': belief, 'action': action,
                                      'independent_contacts_fused': 0, 'observed_local_map_cells': len(navigator.sketch.cells)})
                line(evaluation_log, {'step': step, 'time_s': float(data.time), 'actual_pose_xy_yaw': actual,
                                     'task_result': reason})
                times.append(float(data.time)); poses.append(data.qpos.copy()); velocities.append(data.qvel.copy())
                steps.append(step); controls.append(data.ctrl.copy()); forces.append(data.actuator_force.copy())
                beliefs.append(belief['mean_xy_yaw']); commands.append(action['command_body_velocity'])
                observations.append(controller.last_observation.copy())
                if reason is not None:
                    break
            controller.step(data)
        if times and data.time <= times[-1]:
            controller.step(data)
        times.append(float(data.time)); poses.append(data.qpos.copy()); velocities.append(data.qvel.copy()); steps.append(controller.counter)
    np.savez_compressed(output / 'trajectory.npz', time_s=times, qpos=poses, qvel=velocities, physics_step=steps,
                        actuator_control=controls, actuator_force=forces, belief_mean_xy_yaw=beliefs,
                        command_body_velocity=commands, policy_observation=observations)
    save_json(output / 'final_belief.json', estimator.snapshot())
    save_json(output / 'observed_local_map.json', navigator.sketch.snapshot())
    save_json(output / 'navigation_events.json', navigator.events)
    metrics = {'schema': 'restart_prior_map_tactile_trial_v1', 'run_id': output.name, 'family_id': family,
               'group_id': family, 'variant': variant, 'trial_id': seed, 'seed': seed, 'cohort': cohort, 'strategy': strategy,
               'success': success, 'completed': success, 'termination_reason': reason or 'time_limit',
               'simulated_duration_s': float(data.time), 'duration_s': float(data.time), 'sampled_frames': len(times)-1,
               'duration_budget_s': duration,
               'physics_dt_s': controller.dt, 'control_dt_s': controller.dt * controller.decimation,
               'contact_sampling_dt_s': .02, 'model_sha256': digest, 'physics_revision': truth['physics_revision'], 'geometry_revision': truth['geometry_revision'],
               'public_prior_sha256': prior_sha256(prior), 'tactile_enabled': True, 'tactile_coverage': strategy,
               'navigation_uncertainty': navigation_uncertainty, 'uncertainty_profile': navigation_uncertainty,
               'independent_contacts_fused': 0, 'body_contact_recoveries': navigator.contact_recoveries,
               'tactile_triggered_decisions': navigator.tactile_decisions, 'active_probes_selected': navigator.probe_count,
               'local_map_updates': navigator.sketch.updates, 'last_navigation_phase': action['phase'],
               'non_support_contact_frames': touch_frames, 'whole_body_skin': True,
               'camera_to_controller': False, 'runtime_world_pose_to_navigation': False,
               'odometry': 'Common support/contact Jacobian and IMU; no true root displacement',
               'arms': 'Learned load-bearing crawl arms' if crawl else 'Compact bilateral guard; hands do not shield all leading body surfaces',
               'external_wrenches_applied': bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),
               'runtime_root_state_assignment': False, 'initial_posture': 'prone' if crawl else 'upright',
               'executed_motion': 'Supported crawl with bounded physical torso pitch, environmental tactile steering and limb tuck' if crawl else 'Compact-guard crouched bipedal walk with tactile waist-fold and local steering',
               'task_scope': 'Whole-body prone passage; standing transitions excluded' if crawl else 'Whole-body duck-under exit and feet-only upright recovery',
               'initial_actual_pose_evaluator_only': initial.tolist(),
               'support_classifier': 'common_limb_support_only; broad-body upward contacts remain task skin',
               'actuator_control_units': 'PD position targets in radians' if crawl else 'Requested motor torque in Nm',
               'actuator_force_units': 'Actual generalized actuator force in Nm',
               'wallclock_s': time.perf_counter()-started, **evaluator.summary()}
    if frozen:
        metrics.update(protocol_sha256=hashlib.sha256(Path(protocol).read_bytes()).hexdigest(),
                       protocol_source_hashes=frozen['source_hashes'])
    else:
        metrics['protocol_source_hashes'] = executed_hashes
        metrics['protocol_sha256'] = hashlib.sha256(json.dumps(metrics['protocol_source_hashes'], sort_keys=True).encode()).hexdigest()
    metrics['pairing_protocol_id'] = hashlib.sha256(json.dumps({'source_hashes': executed_hashes,
        'duration_budget_s': duration, 'initial_pose_std': prior['initial_pose_std'],
        'common_support_odometry': True, 'navigation_uncertainty': uncertainty.contract()}, sort_keys=True).encode()).hexdigest()
    save_json(output / 'metrics.json', metrics)
    audit_run(output)
    print(json.dumps({key: metrics[key] for key in ('run_id', 'family_id', 'variant', 'seed', 'strategy', 'success', 'termination_reason', 'duration_s', 'non_support_contact_frames', 'tactile_triggered_decisions', 'xy_pose_rmse_m')}, separators=(',', ':')), flush=True)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--family', choices=['C01', 'C02', 'C03'], default='C01')
    parser.add_argument('--variant', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--duration', type=float, default=45.)
    parser.add_argument('--strategy', choices=['whole_body', 'distal_only'], default='whole_body')
    parser.add_argument('--navigation-uncertainty', choices=['nominal', 'drift'], default='nominal')
    arguments = parser.parse_args()
    execute(arguments.output, family=arguments.family, variant=arguments.variant,
            seed=arguments.seed, duration=arguments.duration, strategy=arguments.strategy, navigation_uncertainty=arguments.navigation_uncertainty)
