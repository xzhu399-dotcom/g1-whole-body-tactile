"""Rough-terrain policy with a PRIOR elevation prediction, never a live scan.

The original model uses 37 joints and privileged velocity/terrain observations.
Here velocity comes from encoder/IMU/contact odometry and terrain elevations
come exclusively from the nominal prior map transformed by estimated pose.
This replacement and the 37-to-29 joint transfer require separate qualification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort

from .duet import ROOT
from .unitree_lab import SDK_NAMES, build_flat_model
from ..sensors import RobotLocalSensors, StanceOdometry, gravity_heading_rotation

ASSETS = ROOT/'study/tactile_navigation_restart/controller_assets/rough_walk'
EXPORTED = ASSETS/'mujoco/policies/g1_rough_rand070_n16384_mb8/exported'
CONFIG = EXPORTED/'deploy.json'
POLICY = EXPORTED/'policy.onnx'


def build_source_model():
    root = ASSETS/'source_model_2024'
    tree = ET.parse(root/'g1.xml').getroot()
    tree.find('compiler').set('meshdir', str(root/'assets'))
    option = tree.find('option')
    if option is None: option = ET.SubElement(tree, 'option')
    option.set('timestep', '.002')
    world = tree.find('worldbody')
    ET.SubElement(world, 'geom', name='world_floor', type='plane', size='15 15 .1', friction='.8 .005 .0001')
    for body in world.iter('body'):
        for i, geom in enumerate(body.findall('geom')):
            geom.set('name', f'robot__{body.get("name")}__{geom.get("mesh",geom.get("type","primitive"))}__{i}')
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    return model, mujoco.MjData(model)


class PriorElevation:
    """Nominal support height under query XY; no MuJoCo scene/data reference."""
    def __init__(self, prior):
        self.ground = float(prior.get('ground_height_m', 0.))
        self.surfaces = [dict(s) for s in prior.get('surfaces', []) if s.get('map_role') == 'support']

    def heights(self, xy):
        xy = np.asarray(xy)
        height = np.full(len(xy), self.ground)
        for surface in self.surfaces:
            if surface['kind'] != 'box': continue
            q = surface.get('quat', [1., 0., 0., 0.])
            # Prior stair support boxes are horizontal; reject an unsupported
            # tilted plane rather than fabricate a vertical ray intersection.
            if abs(q[1])+abs(q[2]) > 1e-6: raise ValueError('Only horizontal prior support boxes are supported')
            angle = 2*np.arctan2(q[3], q[0]); c, s = np.cos(angle), np.sin(angle)
            relative = (xy-np.asarray(surface['pos'][:2]))@np.array([[c, -s], [s, c]])
            inside = np.all(abs(relative) <= np.asarray(surface['size'][:2])+1e-9, axis=1)
            height[inside] = np.maximum(height[inside], surface['pos'][2]+surface['size'][2])
        return height


class RoughPriorController:
    def __init__(self, model, prior, *, transfer=True):
        self.model, self.transfer = model, bool(transfer)
        self.config = json.loads(CONFIG.read_text())
        self.names = self.config['joint_names']
        self.default = np.asarray(self.config['default_joint_pos'])
        self.elevation = PriorElevation(prior)
        self.rays = np.asarray(self.config['height_scan']['ray_starts_body'])[:, :2]
        self.dt = float(model.opt.timestep); self.decimation = round(.02/self.dt)
        if abs(self.dt*self.decimation-.02) > 1e-10: raise ValueError('50 Hz policy needs integer physics decimation')
        aliases = {'torso_joint': 'waist_yaw_joint'}
        for side in ('left', 'right'):
            aliases[side+'_elbow_pitch_joint'] = side+'_elbow_joint'
            aliases[side+'_elbow_roll_joint'] = side+'_wrist_roll_joint'
        actual = {model.joint(i).name: i for i in range(model.njnt)}
        self.valid, self.ids = [], []
        for i, name in enumerate(self.names):
            target = aliases.get(name, name) if transfer else name
            if target in actual:
                self.valid.append(i); self.ids.append(actual[target])
        self.valid = np.asarray(self.valid, dtype=int); self.ids = np.asarray(self.ids, dtype=int)
        if len(self.ids) != (23 if transfer else 37): raise ValueError('Unexpected source/target joint mapping')
        self.qadr = model.jnt_qposadr[self.ids]; self.vadr = model.jnt_dofadr[self.ids]
        self.aid = np.asarray([int(np.flatnonzero(model.actuator_trnid[:, 0] == j)[0]) for j in self.ids])
        self.extra = np.asarray([j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and j not in self.ids], dtype=int)
        self.extra_qadr = model.jnt_qposadr[self.extra]; self.extra_vadr = model.jnt_dofadr[self.extra]
        self.extra_aid = np.asarray([int(np.flatnonzero(model.actuator_trnid[:, 0] == j)[0]) for j in self.extra], dtype=int)
        self.kp = np.asarray([self.config['stiffness'][self.names[i]] for i in self.valid])
        self.kd = np.asarray([self.config['damping'][self.names[i]] for i in self.valid])
        self.limits = np.asarray([20. if 'ankle' in self.names[i] else 300. for i in self.valid])
        if transfer:
            sdk_limits = dict(zip(SDK_NAMES, [88,88,88,139,50,50]*2+[88,50,50]+[25,25,25,25,25,5,5]*2))
            self.limits = np.minimum(self.limits, [sdk_limits[model.joint(int(j)).name] for j in self.ids])
        model.dof_frictionloss[6:] = 0.; model.dof_damping[6:] = 0.
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        for a, kp, kd, limit in zip(self.aid, self.kp, self.kd, self.limits):
            model.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED; model.actuator_gainprm[a] = 0.; model.actuator_gainprm[a, 0] = kp
            model.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE; model.actuator_biasprm[a] = 0.; model.actuator_biasprm[a, :3] = [0., -kp, -kd]
            model.actuator_ctrllimited[a] = 0; model.actuator_forcelimited[a] = 1; model.actuator_forcerange[a] = [-limit, limit]
        for a in self.extra_aid:
            model.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED; model.actuator_gainprm[a] = 0.; model.actuator_gainprm[a, 0] = 80.
            model.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE; model.actuator_biasprm[a] = 0.; model.actuator_biasprm[a, :3] = [0., -80., -3.]
            model.actuator_ctrllimited[a] = 0; model.actuator_forcelimited[a] = 1; model.actuator_forcerange[a] = [-25., 25.]
        options = ort.SessionOptions(); options.intra_op_num_threads = 1; options.inter_op_num_threads = 1
        self.policy = ort.InferenceSession(str(POLICY), options, providers=['CPUExecutionProvider'])
        self.input_name = self.policy.get_inputs()[0].name
        if self.policy.get_inputs()[0].shape[-1] != 310: raise ValueError('Expected 310 policy observations')
        self.command = np.zeros(3, dtype=np.float32); self.action = np.zeros(37, dtype=np.float32)
        self.target = self.default[self.valid].copy(); self.last_observation = np.zeros(310, dtype=np.float32)
        self.counter = 0; self.perception = None; self.sensor_joint_indices = None; self.last_prior_prediction = None

    def reset(self, data, *, base_position=(0., 0., .74), yaw=0.):
        mujoco.mj_resetData(self.model, data); data.qpos[:3] = base_position
        data.qpos[3:7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        data.qpos[self.qadr] = self.default[self.valid]; data.qpos[self.extra_qadr] = 0.
        self.target = self.default[self.valid].copy(); self.command[:] = 0.; self.action[:] = 0.; self.counter = 0
        self.apply_control(data); mujoco.mj_forward(self.model, data)

    def set_command(self, velocity=(0., 0., 0.), **_):
        # The released training used no lateral or reverse commands. Never
        # pretend an unsupported reverse command can retract the learned gait.
        self.command = np.clip(np.asarray(velocity, dtype=np.float32), [0., 0., -1.], [1., 0., 1.])

    def set_perception(self, proprio, odometry, belief, sensors, *, particles=None, weights=None):
        # The shadow is reconstructed solely from permitted encoders/gravity;
        # no native data or absolute robot pose is inspected here.
        if self.sensor_joint_indices is None:
            index = {int(j): k for k, j in enumerate(sensors.joints)}
            self.sensor_joint_indices = np.asarray([index[int(j)] for j in self.ids])
        torso = self.model.body('torso_link').id
        torso_position = sensors.shadow.xpos[torso].copy()
        torso_rotation = sensors.shadow.xmat[torso].reshape(3, 3).copy()
        self.perception = (proprio, odometry, belief, torso_position, torso_rotation)
        self.pose_samples = None
        if particles is not None and weights is not None:
            cumulative = np.cumsum(weights)
            indices = np.searchsorted(cumulative, np.linspace(.03, .97, 17))
            self.pose_samples = np.asarray(particles)[np.minimum(indices, len(particles)-1)].copy()

    def observation(self):
        if self.perception is None: raise RuntimeError('Permitted proprioception and belief must be supplied before control')
        proprio, odometry, belief, torso, torso_rotation = self.perception
        pose = np.asarray(belief['mean_xy_yaw'])
        root_height = odometry['base_height_estimate_m']
        if root_height is None: root_height = .74  # declared initial height prior only
        rotation, _ = gravity_heading_rotation(proprio['imu_gravity_body'])
        dt = odometry['dt_s']
        velocity = np.zeros(3)
        if dt > 0:
            h = -.5*odometry['delta_yaw_rad']; c, s = np.cos(h), np.sin(h)
            velocity[:2] = np.array([[c, -s], [s, c]])@np.asarray(odometry['delta_body_xy_m'])/dt
            velocity[2] = odometry['delta_height_m']/dt
        velocity_body = rotation.T@velocity
        q, qv = self.default.copy(), np.zeros(37)
        q[self.valid] = np.asarray(proprio['joint_positions_rad'])[self.sensor_joint_indices]
        qv[self.valid] = np.asarray(proprio['joint_velocities_rad_s'])[self.sensor_joint_indices]
        c, s = np.cos(pose[2]), np.sin(pose[2]); rp = np.array([[c, -s], [s, c]])
        torso_xy = pose[:2]+rp@torso[:2]
        torso_z = root_height+torso[2]
        torso_heading = pose[2]+np.arctan2(torso_rotation[1, 0], torso_rotation[0, 0])
        c, s = np.cos(torso_heading), np.sin(torso_heading)
        query = self.rays@np.array([[c, s], [-s, c]])+torso_xy
        support_height = self.elevation.heights(query)
        if self.pose_samples is not None:
            hypotheses = []
            for hypothesis in self.pose_samples:
                hc, hs = np.cos(hypothesis[2]), np.sin(hypothesis[2])
                h_origin = hypothesis[:2]+np.array([[hc, -hs], [hs, hc]])@torso[:2]
                h_heading = hypothesis[2]+np.arctan2(torso_rotation[1, 0], torso_rotation[0, 0])
                hc, hs = np.cos(h_heading), np.sin(h_heading)
                h_query = self.rays@np.array([[hc, hs], [-hs, hc]])+h_origin
                hypotheses.append(self.elevation.heights(h_query))
            # A declared conservative prior prediction: an upper quantile of
            # possible support elevations, rather than a sharp mean-pose scan.
            support_height = np.quantile(hypotheses, .85, axis=0, method='higher')
        prediction = np.clip(torso_z-support_height-.5, -1., 1.)
        self.last_prior_prediction = {'estimated_torso_xyz': [*torso_xy, torso_z],
                                      'estimated_torso_heading_rad': float(torso_heading),
                                      'nominal_support_heights_m': support_height.tolist(),
                                      'prediction': prediction.tolist(), 'measured_live_heightmap': False,
                                      'pose_marginalization': '17 weighted pose quantiles;85th support-height percentile' if self.pose_samples is not None else 'single estimated pose'}
        obs = np.concatenate((velocity_body, proprio['imu_angular_velocity_body_rad_s'], proprio['imu_gravity_body'],
                              self.command, q-self.default, qv, self.action, prediction)).astype(np.float32)
        if obs.shape != (310,) or not np.isfinite(obs).all(): raise ValueError('Invalid rough-policy observations')
        return obs

    def apply_control(self, data):
        data.ctrl[self.aid] = self.target
        data.ctrl[self.extra_aid] = 0.

    def step(self, data, before_step=None):
        if self.counter % self.decimation == 0:
            self.last_observation = self.observation()
            self.action = self.policy.run(None, {self.input_name: self.last_observation[None, :]})[0].reshape(-1)
            self.target = self.default[self.valid]+self.config['action']['scale']*self.action[self.valid]
        self.apply_control(data)
        if before_step: mujoco.mj_forward(self.model, data); before_step(self.model, data, self)
        mujoco.mj_step(self.model, data); self.counter += 1

    def audit(self):
        return {'controller': 'g1_guide rough rand070; prior-elevation/odometry adaptation',
                'repository': 'https://github.com/mamashizhu/g1_guide', 'commit': 'f3201d2de040d057430d25898a2fd7acfbacb899',
                'policy_sha256': hashlib.sha256(POLICY.read_bytes()).hexdigest(), 'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'source_joint_count': 37, 'physical_policy_joints': len(self.ids), 'transfer': self.transfer,
                'mapping': {self.names[i]: self.model.joint(int(j)).name for i, j in zip(self.valid, self.ids)},
                'missing_fingers': 'Fixed default encoder value, zero velocity; predicted finger torques dropped.' if self.transfer else None,
                'extra_joints_held_with_pd': [self.model.joint(int(j)).name for j in self.extra],
                'maximum_torques_nm': self.limits.tolist(), 'current_G1_torque_caps_applied': self.transfer,
                'linear_velocity_input': 'Current-contact Jacobian/encoder/IMU estimate, never floating-base velocity.',
                'terrain_input': '187 elevations predicted from nominal prior support geometry and estimated torso pose; no live raycasts or camera.',
                'no_runtime_absolute_pose': True, 'no_live_scan': True, 'no_external_base_wrench': True,
                'training_command_limit': 'No reverse/lateral training; command clipped accordingly.',
                'physics_dt_s': self.dt, 'control_dt_s': .02, 'observation_dim': 310, 'action_dim': 37,
                'limits': ['Model and input substitutions require independent validation.', 'Repository root does not declare a license; use retained local research evidence without claiming redistribution rights.']}


def qualify(output, *, kind='native', duration=20., speed=.5, settle_s=0., flat_support_height_constraint=True):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    model, data = build_source_model() if kind == 'source' else build_flat_model(kind)
    prior = {'ground_height_m': 0., 'surfaces': []}
    controller = RoughPriorController(model, prior, transfer=kind != 'source'); controller.reset(data)
    sensors = RobotLocalSensors(model, seed=1)
    odometry = StanceOdometry(sensors, flat_support_height_constraint=flat_support_height_constraint)
    pose = np.zeros(3)
    source = output/'source_snapshot'; source.mkdir(); shutil.copy2(Path(__file__), source/'rough_prior.py')
    mujoco.mj_saveModel(model, str(output/'model.mjb'), None)
    times, states, obs, actions, estimate = [], [], [], [], []
    reason = None; max_tilt = 0.; min_height = 5.
    with (output/'permitted_inputs.jsonl').open('w', encoding='utf-8') as log:
        for k in range(round(duration/controller.dt)):
            if k % controller.decimation == 0:
                mujoco.mj_forward(model, data)
                packet = sensors.proprioception(data); _, _, local = sensors.read_contacts(data, k)
                increment = odometry.update(data.time, packet, local)
                angle = pose[2]+increment['delta_yaw_rad']/2; c, s = np.cos(angle), np.sin(angle)
                pose[:2] += np.array([[c, -s], [s, c]])@increment['delta_body_xy_m']; pose[2] += increment['delta_yaw_rad']
                controller.set_perception(packet, increment, {'mean_xy_yaw': pose.tolist()}, sensors)
                controller.set_command((speed if data.time >= settle_s else 0., 0., np.clip(-.5*pose[2], -1., 1.)))
                log.write(json.dumps({'time_s': float(data.time), 'proprioception': packet, 'skin': local, 'odometry': increment,
                                      'estimated_xy_yaw': pose.tolist()}, separators=(',', ':'))+'\n')
                times.append(float(data.time)); states.append(data.qpos.copy()); estimate.append(pose.copy())
                obs.append(controller.last_observation.copy()); actions.append(controller.action.copy())
                tilt = float(np.arccos(np.clip(1-2*(data.qpos[4]**2+data.qpos[5]**2), -1., 1.)))
                max_tilt = max(max_tilt, tilt); min_height = min(min_height, float(data.qpos[2]))
                if data.qpos[2] < .40 or tilt > np.pi/3 or not np.isfinite(data.qpos).all(): reason = 'fall'; break
            controller.step(data)
    times.append(float(data.time)); states.append(data.qpos.copy())
    q = np.asarray(states); distance = float(np.linalg.norm(q[-1, :2]-q[0, :2]))
    report = {'status': 'passed' if reason is None and distance > 1 and max_tilt < np.pi/6 else 'failed',
              'kind': kind, 'qualification_only': True, 'measured_task_attempts': 0,
              'duration_s': float(data.time), 'distance_m': distance, 'maximum_tilt_deg': float(np.rad2deg(max_tilt)),
              'settle_s': settle_s, 'forward_command': speed,
              'flat_support_height_constraint': flat_support_height_constraint,
              'minimum_height_m': min_height, 'termination_reason': reason,
              'final_xy_odometry_error_m': float(np.linalg.norm(q[-2, :2]-estimate[-1][:2])), 'audit': controller.audit()}
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(output/'trajectory.npz', time_s=times, qpos=states, observation=obs, action=actions, estimated_xy_yaw=estimate)
    print(json.dumps({k: v for k, v in report.items() if k != 'audit'}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=('source', 'native', 'hybrid'), default='native')
    parser.add_argument('--duration', type=float, default=20.); parser.add_argument('--speed', type=float, default=.5)
    parser.add_argument('--settle-s', type=float, default=0.)
    args = parser.parse_args(); qualify(args.output, kind=args.model, duration=args.duration, speed=args.speed, settle_s=args.settle_s)
