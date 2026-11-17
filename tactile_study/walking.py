"""Audited headless deployment of the official Unitree 12-action G1 policy.

The upstream files are pinned under assets/unitree_rl_gym. Official mode uses
its model, reset state, PD and policy-update order unchanged. Menagerie mode
is an explicit transfer: 12 named leg joints use the same policy; the remaining
17 joints receive independent fixed-pose PD. It applies no base wrench, pose
replay, velocity override or state correction after reset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "assets" / "unitree_rl_gym"
POLICY_PATH = UPSTREAM / "deploy" / "pre_train" / "g1" / "motion.pt"
CONFIG_PATH = UPSTREAM / "deploy" / "deploy_mujoco" / "configs" / "g1.yaml"
OFFICIAL_XML = UPSTREAM / "resources" / "robots" / "g1_description" / "scene.xml"
LEG_JOINT_NAMES = tuple(f"{side}_{joint}_joint" for side in ("left", "right")
                        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
OBSERVATION_SLICES = {
    "base_angular_velocity": [0, 3], "projected_gravity": [3, 6],
    "scaled_command": [6, 9], "leg_position_error": [9, 21],
    "leg_velocity": [21, 33], "previous_action": [33, 45], "gait_phase_sin_cos": [45, 47],
}


def model_fingerprint(model):
    """Hash the model arrays relevant to this rigid-body controller/scene."""
    arrays = (
        "qpos0", "body_parentid", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia",
        "jnt_type", "jnt_pos", "jnt_axis", "jnt_range", "jnt_limited", "jnt_actfrcrange", "jnt_actfrclimited",
        "dof_damping", "dof_frictionloss", "dof_armature", "geom_type", "geom_bodyid", "geom_pos", "geom_quat",
        "geom_size", "geom_contype", "geom_conaffinity", "geom_friction", "geom_priority", "geom_condim",
        "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "exclude_signature", "mesh_vert", "mesh_face",
        "actuator_trnid", "actuator_gear", "actuator_gaintype", "actuator_gainprm", "actuator_biastype",
        "actuator_biasprm", "actuator_forcerange", "actuator_forcelimited", "actuator_ctrllimited", "actuator_ctrlrange",
    )
    digest = hashlib.sha256()
    for name in arrays:
        value = np.asarray(getattr(model, name))
        digest.update(name.encode("ascii"))
        digest.update(str((value.dtype.str, value.shape)).encode("ascii"))
        digest.update(value.tobytes())
    options = {name: float(getattr(model.opt, name)) for name in ("timestep", "integrator", "solver", "iterations", "tolerance", "cone")}
    options["gravity"] = model.opt.gravity.tolist()
    digest.update(json.dumps(options, sort_keys=True).encode("ascii"))
    return {"sha256": digest.hexdigest(), "arrays": list(arrays), "options": options}


def gravity_orientation(quaternion):
    """Upstream wxyz formula, equal to body-frame world-down unit vector."""
    qw, qx, qy, qz = quaternion
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)])


def build_official_model():
    """Load the preserved official scene (ground and lighting included)."""
    model = mujoco.MjModel.from_xml_path(str(OFFICIAL_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class G1WalkingController:
    def __init__(self, model, policy_path=POLICY_PATH, config_path=CONFIG_PATH,
                 mode="official", command=(0.5, 0.0, 0.0), *, upper_pose="zero",
                 upper_kp=80.0, upper_kd=3.0, passive_mode="preserve", path_following=False,
                 path_y=0.0, heading_kp=2.0, lateral_kp=0.8, max_yaw_rate=0.5, max_lateral_speed=0.15):
        if mode not in ("official", "menagerie"):
            raise ValueError("mode must be official or menagerie")
        if upper_pose not in ("zero", "home") or passive_mode not in ("preserve", "upstream_legs"):
            raise ValueError("Invalid upper_pose or passive_mode")
        if mode == "official" and (upper_pose != "zero" or passive_mode != "preserve"):
            raise ValueError("Official reproduction must preserve upstream model and initialization")
        self.model, self.mode = model, mode
        self.policy_path, self.config_path = Path(policy_path), Path(config_path)
        with self.config_path.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)
        config = self.config
        if config["num_actions"] != 12 or config["num_obs"] != 47:
            raise ValueError("This adapter requires the audited 12-action, 47-observation policy")
        self.dt = float(config["simulation_dt"])
        self.decimation = int(config["control_decimation"])
        if self.dt != 0.002 or self.decimation != 10:
            raise ValueError("Audited deployment requires 2 ms physics and 50 Hz policy")
        model.opt.timestep = self.dt
        self.kp = np.asarray(config["kps"], dtype=np.float32)
        self.kd = np.asarray(config["kds"], dtype=np.float32)
        self.default_angles = np.asarray(config["default_angles"], dtype=np.float32)
        self.command = np.asarray(command, dtype=np.float32)
        if self.command.shape != (3,) or not np.isfinite(self.command).all():
            raise ValueError("command must be three finite vx, vy, yaw-rate values")
        self.nominal_command = self.command.copy()
        self.path_following = bool(path_following)
        self.path_y = float(path_y)
        self.heading_kp, self.lateral_kp = float(heading_kp), float(lateral_kp)
        self.max_yaw_rate, self.max_lateral_speed = float(max_yaw_rate), float(max_lateral_speed)
        path_values = [self.path_y, self.heading_kp, self.lateral_kp, self.max_yaw_rate, self.max_lateral_speed]
        if not np.isfinite(path_values).all() or min(path_values[1:]) < 0:
            raise ValueError("Path parameters must be finite with nonnegative gains/limits")
        if self.path_following and (self.command[1] != 0 or self.command[2] != 0):
            raise ValueError("World +X path following expects nominal command=(speed,0,0)")
        if any(array.shape != (12,) for array in (self.kp, self.kd, self.default_angles)):
            raise ValueError("Invalid 12-leg configuration arrays")
        self.leg_joint_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in LEG_JOINT_NAMES])
        if np.any(self.leg_joint_ids < 0):
            raise ValueError("Model is missing a required named leg joint")
        self.leg_qpos = model.jnt_qposadr[self.leg_joint_ids].copy()
        self.leg_dof = model.jnt_dofadr[self.leg_joint_ids].copy()
        self.leg_actuators = np.array([self._actuator_for_joint(joint_id) for joint_id in self.leg_joint_ids])
        self.upper_joint_ids = np.array([joint for joint in range(model.njnt)
                                         if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE and joint not in self.leg_joint_ids], dtype=int)
        if mode == "official" and (model.nu != 12 or len(self.upper_joint_ids)):
            raise ValueError("Official mode requires its 12-joint fixed-upper-body model")
        if mode == "menagerie" and (model.nu != 29 or len(self.upper_joint_ids) != 17):
            raise ValueError("Menagerie transfer requires all 29 actuated joints")
        self.upper_qpos = model.jnt_qposadr[self.upper_joint_ids].copy()
        self.upper_dof = model.jnt_dofadr[self.upper_joint_ids].copy()
        self.upper_actuators = np.array([self._actuator_for_joint(joint_id) for joint_id in self.upper_joint_ids], dtype=int)
        self.upper_pose = upper_pose
        self.upper_target = model.qpos0[self.upper_qpos].copy()
        if upper_pose == "home":
            if model.nkey < 1:
                raise ValueError("home upper pose requested without model keyframe")
            self.upper_target = model.key_qpos[0, self.upper_qpos].copy()
        self.upper_kp, self.upper_kd = float(upper_kp), float(upper_kd)
        if not np.isfinite([self.upper_kp, self.upper_kd]).all() or self.upper_kp <= 0 or self.upper_kd < 0:
            raise ValueError("Upper PD gains must be finite, kp positive and kd nonnegative")
        self.passive_mode = passive_mode
        self.passive_before = self._passive_parameters()
        self.actuator_before = {
            "gain0": model.actuator_gainprm[:, 0].tolist(),
            "bias_first3": model.actuator_biasprm[:, :3].tolist(),
            "ctrlrange": model.actuator_ctrlrange.tolist(),
            "ctrllimited": model.actuator_ctrllimited.astype(int).tolist(),
            "forcerange": model.actuator_forcerange.tolist(),
        }
        if mode == "menagerie":
            # Convert derived in-memory position actuators to unit-gain motors.
            # Keep actual actuator/joint torque limits; remove position ctrl limits.
            model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
            model.actuator_gainprm[:] = 0
            model.actuator_gainprm[:, 0] = 1
            model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
            model.actuator_biasprm[:] = 0
            model.actuator_dyntype[:] = mujoco.mjtDyn.mjDYN_NONE
            model.actuator_dynprm[:] = 0
            model.actuator_ctrllimited[:] = 0
            if passive_mode == "upstream_legs":
                model.dof_damping[self.leg_dof] = 0.001
                model.dof_frictionloss[self.leg_dof] = 0.1
                model.dof_armature[self.leg_dof] = 0.01
        torch.set_num_threads(1)
        self.policy = torch.jit.load(str(self.policy_path), map_location="cpu").eval()
        if "reset_memory" not in self.policy._c._method_names():
            raise ValueError("Audited recurrent policy must expose reset_memory")
        self.counter = 0
        self.action = np.zeros(12, dtype=np.float32)
        self.target_dof_pos = self.default_angles.copy()
        self.last_observation = np.zeros(47, dtype=np.float32)
        self.last_tau = np.zeros(model.nu)

    def _actuator_for_joint(self, joint_id):
        matches = np.flatnonzero((self.model.actuator_trnid[:, 0] == joint_id) & (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(matches) != 1:
            raise ValueError(f"Joint {joint_id} requires exactly one direct joint actuator")
        actuator = int(matches[0])
        if not np.array_equal(self.model.actuator_gear[actuator], [1, 0, 0, 0, 0, 0]):
            raise ValueError("Audited controller requires unit actuator gear")
        return actuator

    def _passive_parameters(self):
        return {name: getattr(self.model, "dof_" + name)[self.leg_dof].tolist()
                for name in ("damping", "frictionloss", "armature")}

    def reset(self, data, *, base_position=None, yaw=0.0):
        """Only initialization changes qpos; all subsequent motion is dynamic."""
        mujoco.mj_resetData(self.model, data)
        data.qpos[self.upper_qpos] = self.upper_target
        if base_position is not None:
            position = np.asarray(base_position, dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("base_position must be three finite coordinates")
            data.qpos[:3] = position
        if not np.isfinite(yaw):
            raise ValueError("yaw must be finite")
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.counter = 0
        self.action[:] = 0
        self.target_dof_pos = self.default_angles.copy()
        self.last_observation[:] = 0
        self.last_tau[:] = 0
        self.command = self.command_for_path(data) if self.path_following else self.nominal_command.copy()
        # The official exported policy is stateful (64-unit LSTM). Clearing
        # action/phase alone would leak the previous episode into a matched run.
        with torch.inference_mode():
            self.policy.reset_memory()
        mujoco.mj_forward(self.model, data)

    def command_for_path(self, data):
        """Declared odometry-only wrapper for a fixed world +X path at path_y.

        Uses base yaw and world y position only, with no scene or contact input.
        World planar velocity is rotated into the body's yaw frame before it
        enters the policy. The path does not shift with initial perturbations.
        """
        qw, qx, qy, qz = data.qpos[3:7]
        yaw = float(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        error = float(np.arctan2(np.sin(-yaw), np.cos(-yaw)))
        lateral_world = float(np.clip(-self.lateral_kp * (data.qpos[1] - self.path_y), -self.max_lateral_speed, self.max_lateral_speed))
        vx_world = float(self.nominal_command[0])
        yaw_rate = float(np.clip(self.heading_kp * error, -self.max_yaw_rate, self.max_yaw_rate))
        return np.array([np.cos(yaw) * vx_world + np.sin(yaw) * lateral_world,
                         -np.sin(yaw) * vx_world + np.cos(yaw) * lateral_world,
                         yaw_rate], dtype=np.float32)

    def observation(self, data):
        obs = np.zeros(47, dtype=np.float32)
        obs[0:3] = data.qvel[3:6] * self.config["ang_vel_scale"]
        obs[3:6] = gravity_orientation(data.qpos[3:7])
        obs[6:9] = self.command * np.asarray(self.config["cmd_scale"], dtype=np.float32)
        obs[9:21] = (data.qpos[self.leg_qpos] - self.default_angles) * self.config["dof_pos_scale"]
        obs[21:33] = data.qvel[self.leg_dof] * self.config["dof_vel_scale"]
        obs[33:45] = self.action
        phase = (self.counter * self.dt) % 0.8 / 0.8
        obs[45:47] = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite policy observation")
        return obs

    def apply_control(self, data):
        """Apply held-target PD at 500 Hz without advancing time or policy phase."""
        tau = np.zeros(self.model.nu)
        tau[self.leg_actuators] = (self.target_dof_pos - data.qpos[self.leg_qpos]) * self.kp - data.qvel[self.leg_dof] * self.kd
        tau[self.upper_actuators] = (self.upper_target - data.qpos[self.upper_qpos]) * self.upper_kp - data.qvel[self.upper_dof] * self.upper_kd
        if not np.isfinite(tau).all():
            raise ValueError("Nonfinite commanded torque")
        data.ctrl[:] = tau
        self.last_tau = tau
        return tau.copy()

    def step(self, data, before_step=None):
        """One physics step; upstream policy update occurs after every tenth step.

        Optional callback is ``before_step(model, data, controller)``. When
        supplied, mj_forward runs after setting ctrl, so the callback sees
        torque-consistent contacts at the current interval start, before the
        subsequent mj_step. Without a callback this follows upstream exactly.
        """
        self.apply_control(data)
        if before_step is not None:
            mujoco.mj_forward(self.model, data)
            before_step(self.model, data, self)
        mujoco.mj_step(self.model, data)
        self.counter += 1
        if self.counter % self.decimation == 0:
            if self.path_following:
                self.command = self.command_for_path(data)
            self.last_observation = self.observation(data)
            with torch.inference_mode():
                action = self.policy(torch.from_numpy(self.last_observation).unsqueeze(0)).numpy().squeeze()
            if action.shape != (12,) or not np.isfinite(action).all():
                raise ValueError("Policy must return 12 finite actions")
            self.action = action.copy()
            self.target_dof_pos = self.action * self.config["action_scale"] + self.default_angles

    def audit(self):
        source = json.loads((UPSTREAM / "SOURCE.json").read_text(encoding="utf-8"))
        return {
            "mode": self.mode, "upstream_commit": source["commit"],
            "policy_sha256": hashlib.sha256(self.policy_path.read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
            "physics_dt_s": self.dt, "policy_decimation": self.decimation, "policy_hz": 1 / (self.dt * self.decimation),
            "period_s": 0.8, "num_obs": 47, "num_actions": 12,
            "policy_architecture": "official PolicyExporterLSTM with persistent hidden and cell state",
            "policy_state_shapes": {name: list(value.shape) for name, value in self.policy.named_buffers()},
            "policy_memory_reset": "reset_memory() zeros hidden and cell state at every episode reset",
            "model_contact_exclusion_signatures": self.model.exclude_signature.astype(int).tolist(),
            "model_contact_excluded_body_pairs": [
                [self.model.body(int(signature) >> 16).name, self.model.body(int(signature) & 65535).name]
                for signature in self.model.exclude_signature],
            "model_fingerprint": model_fingerprint(self.model),
            "walking_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_builder_source_sha256": hashlib.sha256((ROOT / "tactile_study" / "sim.py").read_bytes()).hexdigest() if self.mode == "menagerie" else None,
            "observation_slices": OBSERVATION_SLICES,
            "angular_velocity_source": "MuJoCo free-joint qvel[3:6], unchanged from upstream",
            "quaternion_order": "wxyz", "command_vx_vy_yawrate": self.nominal_command.tolist(),
            "last_policy_command": self.command.tolist(),
            "path_wrapper": {"enabled": self.path_following, "path_world_y_m": self.path_y,
                             "path_world_heading_rad": 0.0, "heading_kp": self.heading_kp,
                             "lateral_kp": self.lateral_kp, "max_yaw_rate_rad_s": self.max_yaw_rate,
                             "max_lateral_speed_m_s": self.max_lateral_speed,
                             "observations": "base world y and quaternion yaw only; no obstacle/contact input",
                             "velocity_convention": "fixed world +X velocity and y-error correction, rotated into body yaw frame"},
            "leg_joint_names": list(LEG_JOINT_NAMES), "leg_qpos_indices": self.leg_qpos.tolist(),
            "leg_dof_indices": self.leg_dof.tolist(), "leg_actuator_indices": self.leg_actuators.tolist(),
            "leg_default_angles_rad": self.default_angles.tolist(), "leg_kp": self.kp.tolist(), "leg_kd": self.kd.tolist(),
            "scales": {key: self.config[key] for key in ("ang_vel_scale", "dof_pos_scale", "dof_vel_scale", "action_scale", "cmd_scale")},
            "upper_pose": self.upper_pose, "upper_kp": self.upper_kp, "upper_kd": self.upper_kd,
            "upper_targets_rad": {self.model.joint(int(joint)).name: float(target) for joint, target in zip(self.upper_joint_ids, self.upper_target)},
            "passive_mode": self.passive_mode, "leg_passive_before": self.passive_before, "leg_passive_after": self._passive_parameters(),
            "actuator_before": self.actuator_before, "actuator_mode": "native_motors" if self.mode == "official" else "derived_unit_gain_motors_with_source_force_limits",
            "integrator": mujoco.mjtIntegrator(int(self.model.opt.integrator)).name,
            "model_mass_kg": float(self.model.body_mass.sum()), "nq": self.model.nq, "nv": self.model.nv, "nu": self.model.nu,
            "external_base_wrenches": False, "state_overrides_after_reset": False,
            "initial_leg_pose": "model qpos0 (zero), as official runner; default_angles are initial PD targets",
        }


def qualify(output: Path, *, mode="official", collision_mode="native", duration=12.0,
            command=(0.5, 0.0, 0.0), upper_pose="zero", passive_mode="preserve",
            upper_kp=80.0, upper_kd=3.0, with_contact_callback=False,
            path_following=False, heading_kp=2.0, lateral_kp=0.8):
    """Execute a flat-ground qualification, retaining every tested configuration."""
    if output.exists():
        raise FileExistsError(f"Refusing existing qualification output: {output}")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Qualification duration must be finite and positive")
    if mode == "official":
        model, data = build_official_model()
    else:
        from .sim import build_model
        model, data = build_model(collision_mode=collision_mode)
    controller = G1WalkingController(model, mode=mode, command=command, upper_pose=upper_pose,
                                     passive_mode=passive_mode, upper_kp=upper_kp, upper_kd=upper_kd,
                                     path_following=path_following, heading_kp=heading_kp, lateral_kp=lateral_kp)
    controller.reset(data)
    initial = data.qpos.copy()
    times, qposes, qvels, observations, actions, torques, commands = [], [], [], [], [], [], []
    reason = None
    steps = int(round(duration / controller.dt))
    minimum_height, maximum_tilt = float(initial[2]), 0.0
    for _ in range(steps):
        times.append(float(data.time)); qposes.append(data.qpos.copy()); qvels.append(data.qvel.copy())
        observations.append(controller.last_observation.copy()); actions.append(controller.action.copy())
        commands.append(controller.command.copy())
        controller.step(data, before_step=(lambda model, data, controller: None) if with_contact_callback else None)
        torques.append(controller.last_tau.copy())
        tilt = float(np.arccos(np.clip(-gravity_orientation(data.qpos[3:7])[2], -1, 1)))
        minimum_height = min(minimum_height, float(data.qpos[2]))
        maximum_tilt = max(maximum_tilt, tilt)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            reason = "nonfinite_state"; break
        if data.qpos[2] < 0.45 or tilt > np.deg2rad(60):
            reason = "fall_height_or_tilt"; break
    # Final state is included, so the recorded time range matches executed time.
    times.append(float(data.time)); qposes.append(data.qpos.copy()); qvels.append(data.qvel.copy())
    displacement = data.qpos[:3] - initial[:3]
    forward = float(displacement[0])
    passed = reason is None and data.time >= 8 - 1e-8 and forward >= 2.0
    qposes_array = np.asarray(qposes)
    settled = np.asarray(times) >= 2.0
    quaternions = qposes_array[settled, 3:7]
    settled_yaws = np.arctan2(2 * (quaternions[:, 0] * quaternions[:, 3] + quaternions[:, 1] * quaternions[:, 2]),
                            1 - 2 * (quaternions[:, 2] ** 2 + quaternions[:, 3] ** 2))
    lateral_error = float(np.max(np.abs(qposes_array[settled, 1]))) if settled.any() else None
    yaw_error = float(np.rad2deg(np.max(np.abs(settled_yaws)))) if len(settled_yaws) else None
    path_passed = passed and lateral_error <= 0.1 and yaw_error <= 10 if path_following and lateral_error is not None else None
    if path_following:
        passed = bool(path_passed)
    report = {
        "status": "passed" if passed else "failed", "qualification_only": True, "doorway_trials": 0,
        "mode": mode, "collision_mode": "official" if mode == "official" else collision_mode,
        "requested_duration_s": duration, "executed_duration_s": float(data.time),
        "requested_physics_steps": steps, "executed_physics_steps": controller.counter,
        "forward_displacement_m": forward, "lateral_displacement_m": float(displacement[1]),
        "minimum_base_height_m": minimum_height, "maximum_tilt_deg": float(np.rad2deg(maximum_tilt)),
        "termination_reason": reason, "with_contact_callback": with_contact_callback,
        "path_following": path_following, "path_passed": path_passed,
        "max_abs_lateral_after_2s_m": lateral_error, "max_abs_yaw_after_2s_deg": yaw_error,
        "pass_rule": "At least 8 simulated seconds, >=2 m forward displacement, no base height below 0.45 m or tilt above 60 degrees.",
        "path_pass_rule": "If path following is enabled: after 2 s settling, all |world y| <=0.1 m and all |yaw| <=10 degrees." if path_following else None,
        "audit": controller.audit(),
        "initial_qpos": initial.tolist(), "final_qpos": data.qpos.tolist(),
        "state_override_count_after_reset": 0, "base_external_wrench_nonzero": bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied[:6])),
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "trajectory.npz", time_s=np.asarray(times), qpos=np.asarray(qposes),
                        qvel=np.asarray(qvels), policy_observation=np.asarray(observations),
                        action=np.asarray(actions), commanded_torque=np.asarray(torques), command=np.asarray(commands))
    (output / "qualification_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("official", "menagerie"), default="official")
    parser.add_argument("--collision-mode", choices=("native", "shell_proxy"), default="native")
    parser.add_argument("--duration", type=float, default=12)
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--upper-pose", choices=("zero", "home"), default="zero")
    parser.add_argument("--passive-mode", choices=("preserve", "upstream_legs"), default="preserve")
    parser.add_argument("--upper-kp", type=float, default=80)
    parser.add_argument("--upper-kd", type=float, default=3)
    parser.add_argument("--with-contact-callback", action="store_true")
    parser.add_argument("--path-following", action="store_true")
    parser.add_argument("--heading-kp", type=float, default=2.0)
    parser.add_argument("--lateral-kp", type=float, default=0.8)
    args = parser.parse_args()
    report = qualify(args.output, mode=args.mode, collision_mode=args.collision_mode, duration=args.duration,
                     command=(args.speed, 0, 0), upper_pose=args.upper_pose, passive_mode=args.passive_mode,
                     upper_kp=args.upper_kp, upper_kd=args.upper_kd, with_contact_callback=args.with_contact_callback,
                     path_following=args.path_following, heading_kp=args.heading_kp, lateral_kp=args.lateral_kp)
    print(json.dumps({key: value for key, value in report.items() if key not in ("audit", "initial_qpos", "final_qpos")}, indent=2))


if __name__ == "__main__":
    main()
