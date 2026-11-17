"""Pinned official Unitree RL Lab 29-action velocity policy, explicit transfer.

History follows the published C++ deployment: terms in YAML order, five frames
per term, oldest first. Joint map entries map policy indices into SDK indices;
stiffness/damping use SDK order. This is not evidence of stair capability.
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
import yaml

from .duet import ROOT, gravity

ASSETS = ROOT/'study/tactile_navigation_restart/controller_assets/unitree_lab'
POLICY = ASSETS/'deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx'
CONFIG = ASSETS/'deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml'
COMMIT = '4960b84732b0c2ec593dccbfe963fda1bcd7b1e3'
SDK_NAMES = ([f'{side}_{part}_joint' for side in ('left', 'right') for part in
              ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
             + ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
             + [f'{side}_{part}_joint' for side in ('left', 'right') for part in
                ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')])


class UnitreeLabController:
    def __init__(self, model):
        self.model = model
        self.config = yaml.safe_load(CONFIG.read_text())
        self.mapping = np.asarray(self.config['joint_ids_map'], dtype=int)
        if sorted(self.mapping.tolist()) != list(range(29)):
            raise ValueError('Expected a bijection of 29 SDK motor indices')
        self.names = [SDK_NAMES[i] for i in self.mapping]
        self.joint_ids = np.asarray([model.joint(name).id for name in self.names])
        self.qpos_ids = model.jnt_qposadr[self.joint_ids]
        self.dof_ids = model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.asarray([self._actuator(j) for j in self.joint_ids])
        self.dt = float(model.opt.timestep)
        self.decimation = round(self.config['step_dt']/self.dt)
        if abs(self.decimation*self.dt-.02) > 1e-10:
            raise ValueError('Policy needs 50 Hz control and an integer physics decimation')
        self.kp = np.asarray(self.config['stiffness'])[self.mapping]
        self.kd = np.asarray(self.config['damping'])[self.mapping]
        self.default = np.asarray(self.config['default_joint_pos'])
        action = self.config['actions']['JointPositionAction']
        self.offset = np.asarray(action['offset'])
        self.scale = np.asarray(action['scale'])
        sdk_limits = np.array([88, 88, 88, 139, 50, 50]*2+[88, 50, 50]+[25, 25, 25, 25, 25, 5, 5]*2)
        self.limits = sdk_limits[self.mapping]
        self.before = {'passive_frictionloss': model.dof_frictionloss[self.dof_ids].tolist(),
                       'passive_damping': model.dof_damping[self.dof_ids].tolist(),
                       'armature': model.dof_armature[self.dof_ids].tolist()}
        # Explicit deployment PD replaces source position servos; avoid counting
        # inherited passive friction/damping as an additional trained actuator.
        model.dof_frictionloss[self.dof_ids] = 0.
        model.dof_damping[self.dof_ids] = 0.
        model.dof_armature[self.dof_ids] = .01
        model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_gainprm[:] = 0.; model.actuator_gainprm[:, 0] = 1.
        model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_biasprm[:] = 0.
        model.actuator_ctrllimited[:] = 0
        model.actuator_forcelimited[self.actuator_ids] = 1
        model.actuator_forcerange[self.actuator_ids] = np.c_[-self.limits, self.limits]
        options = ort.SessionOptions(); options.intra_op_num_threads = 1; options.inter_op_num_threads = 1
        self.policy = ort.InferenceSession(str(POLICY), options, providers=['CPUExecutionProvider'])
        self.input_name = self.policy.get_inputs()[0].name
        if self.policy.get_inputs()[0].shape[-1] != 480 or self.policy.get_outputs()[0].shape[-1] != 29:
            raise ValueError('Expected 480 observations and 29 actions')
        self.term_cfg = self.config['observations']
        self.history = {}
        self.command = np.zeros(3, dtype=np.float32)
        self.action = np.zeros(29, dtype=np.float32)
        self.target = self.default.copy()
        self.last_observation = np.zeros(480, dtype=np.float32)
        self.counter = 0

    def _actuator(self, joint):
        indices = np.flatnonzero(self.model.actuator_trnid[:, 0] == joint)
        if len(indices) != 1: raise ValueError('Expected one motor per named joint')
        return int(indices[0])

    def reset(self, data, *, base_position=(0., 0., .8), yaw=0.):
        mujoco.mj_resetData(self.model, data)
        data.qpos[:3] = base_position
        data.qpos[3:7] = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        data.qpos[self.qpos_ids] = self.default
        self.action[:] = 0.; self.command[:] = 0.; self.target = self.default.copy(); self.counter = 0
        mujoco.mj_forward(self.model, data)
        terms = self.observation_terms(data)
        self.history = {name: np.tile(value, (self.term_cfg[name]['history_length'], 1)) for name, value in terms.items()}
        self.last_observation = self._concatenate_history()

    def set_command(self, velocity=(0., 0., 0.), *, height=None, arm_targets=None):
        if height is not None or arm_targets:
            raise ValueError('This full-body policy has no height or arm override action channel')
        velocity = np.asarray(velocity, dtype=np.float32)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError('Expected finite body-frame forward/lateral/yaw command')
        self.command = np.clip(velocity, [-.5, -.3, -.2], [1., .3, .2]).astype(np.float32)

    def observation_terms(self, data):
        raw = {'base_ang_vel': data.qvel[3:6], 'projected_gravity': gravity(data.qpos[3:7]),
               'velocity_commands': self.command, 'joint_pos_rel': data.qpos[self.qpos_ids]-self.default,
               'joint_vel_rel': data.qvel[self.dof_ids], 'last_action': self.action}
        scaled = {}
        for name, cfg in self.term_cfg.items():
            value = np.asarray(raw[name], dtype=np.float32).copy()
            if cfg['clip'] is not None: value = np.clip(value, *cfg['clip'])
            if cfg['scale'] is not None: value *= np.asarray(cfg['scale'], dtype=np.float32)
            scaled[name] = value
        return scaled

    def _concatenate_history(self):
        return np.concatenate([self.history[name].reshape(-1) for name in self.term_cfg]).astype(np.float32)

    def observation(self, data):
        for name, value in self.observation_terms(data).items():
            self.history[name][:-1] = self.history[name][1:]
            self.history[name][-1] = value
        obs = self._concatenate_history()
        if obs.shape != (480,) or not np.isfinite(obs).all(): raise ValueError('Invalid policy history')
        return obs

    def apply_control(self, data):
        torque = self.kp*(self.target-data.qpos[self.qpos_ids])-self.kd*data.qvel[self.dof_ids]
        data.ctrl[self.actuator_ids] = np.clip(torque, -self.limits, self.limits)

    def step(self, data, before_step=None):
        if self.counter % self.decimation == 0:
            self.last_observation = self.observation(data)
            self.action = self.policy.run(None, {self.input_name: self.last_observation[None, :]})[0].reshape(-1)
            if self.action.shape != (29,) or not np.isfinite(self.action).all(): raise ValueError('Invalid learned action')
            self.target = self.offset+self.scale*self.action
        self.apply_control(data)
        if before_step:
            mujoco.mj_forward(self.model, data); before_step(self.model, data, self)
        mujoco.mj_step(self.model, data)
        self.counter += 1

    def audit(self):
        return {'controller': 'official Unitree RL Lab G1 29-DOF velocity v0', 'upstream_commit': COMMIT,
                'source_url': 'https://github.com/unitreerobotics/unitree_rl_lab', 'license': 'Apache-2.0',
                'policy_sha256': hashlib.sha256(POLICY.read_bytes()).hexdigest(),
                'config_sha256': hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'model_transfer': 'Explicit Menagerie 29 DOF transfer; no source-model equivalence assumed.',
                'joint_names_policy_order': self.names, 'policy_to_sdk_index': self.mapping.tolist(),
                'stiffness_policy_order': self.kp.tolist(), 'damping_policy_order': self.kd.tolist(),
                'joint_default_policy_order': self.default.tolist(), 'torque_limits_policy_order': self.limits.tolist(),
                'observations': 'Term-major five-frame histories, oldest first; gyro/gravity/command/relative joints/joint velocities/previous action.',
                'history_initialization': 'Every frame filled with initial measured value, per upstream reset.',
                'observation_dim': 480, 'action_dim': 29, 'physics_dt_s': self.dt, 'control_dt_s': .02,
                'global_pose_input': False, 'camera_input': False, 'heightmap_input': False,
                'external_base_wrenches': False, 'runtime_qpos_assignment': False,
                'arms': 'Learned full-body policy actions; no independent active hand sweeping.',
                'passive_model_before_transfer': self.before,
                'capability_limit': 'Upstream pinned environment specifies flat terrain. Stair feasibility must be measured.'}


def build_flat_model(kind):
    if kind == 'native':
        from ...sim import build_model
        return build_model(collision_mode='native')
    from ..scenes import build_tree
    tree = build_tree('W03', 1)
    world = tree.find('worldbody')
    for child in list(world.findall('geom')):
        if child.get('name', '').startswith('scene__'): world.remove(child)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    return model, mujoco.MjData(model)


def qualify(output, *, model_kind='native', duration=20., speed=.20):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    model, data = build_flat_model(model_kind)
    controller = UnitreeLabController(model); controller.reset(data)
    mujoco.mj_saveModel(model, str(output/'model.mjb'), None)
    source = output/'source_snapshot'; source.mkdir(); shutil.copy2(Path(__file__), source/'unitree_lab.py')
    times, qpos, qvel, obs, actions, commands, torques = [], [], [], [], [], [], []
    max_tilt = 0.; min_height = 9.; termination = None; external = False
    for k in range(round(duration/controller.dt)):
        t = float(data.time)
        controller.set_command((speed if t >= 3 else 0., 0., 0.))
        controller.step(data)
        tilt = float(np.arccos(np.clip(-gravity(data.qpos[3:7])[2], -1., 1.)))
        max_tilt = max(max_tilt, tilt); min_height = min(min_height, float(data.qpos[2]))
        external |= bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied))
        if k % controller.decimation == 0:
            times.append(float(data.time)); qpos.append(data.qpos.copy()); qvel.append(data.qvel.copy())
            obs.append(controller.last_observation.copy()); actions.append(controller.action.copy())
            commands.append(controller.command.copy()); torques.append(data.ctrl.copy())
        if data.qpos[2] < .4 or tilt > np.pi/3 or not np.isfinite(data.qpos).all():
            termination = 'fall_or_nonfinite'; break
    times.append(float(data.time)); qpos.append(data.qpos.copy()); qvel.append(data.qvel.copy())
    q = np.asarray(qpos); start = int(np.argmin(abs(np.asarray(times)-3.)))
    displacement = float(np.linalg.norm(q[-1, :2]-q[start, :2]))
    passed = termination is None and max_tilt < np.pi/6 and displacement > 1.
    report = {'status': 'passed' if passed else 'failed', 'qualification_only': True, 'measured_task_attempts': 0,
              'model_kind': model_kind, 'executed_duration_s': float(data.time),
              'forward_command_m_s': speed, 'distance_after_3s_m': displacement,
              'minimum_base_height_m': min_height, 'maximum_tilt_deg': float(np.rad2deg(max_tilt)),
              'termination_reason': termination, 'external_wrenches_used': external, 'audit': controller.audit()}
    np.savez_compressed(output/'trajectory.npz', time_s=times, qpos=qpos, qvel=qvel,
                        policy_observation=obs, action=actions, command=commands, torque=torques)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'audit'}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=('native', 'hybrid'), default='native')
    parser.add_argument('--duration', type=float, default=20.)
    parser.add_argument('--speed', type=float, default=.20)
    args = parser.parse_args()
    qualify(args.output, model_kind=args.model, duration=args.duration, speed=args.speed)
