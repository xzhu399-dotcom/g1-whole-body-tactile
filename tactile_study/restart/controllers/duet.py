"""Pinned DUET v8 ONNX adapter, with explicit source-to-study model transfer.

The policy observes IMU angular velocity/gravity, joint encoders, command, phase,
and previous action. It never observes global translation, map, camera or goal.
Only reset writes qpos. Runtime motion is produced by bounded joint torques.
DUET's published walking-height floor is retained: 0.60 m while moving.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "study/tactile_navigation_restart/controller_assets/duet"
CONTRACT = ASSETS / "exported/arm_robust_v8_21000/deploy_contract.json"
POLICY = ASSETS / "exported/arm_robust_v8_21000/policy.onnx"
SOURCE_XML = ASSETS / "src/assets/robots/unitree_g1/xmls/g1_23dof.xml"


def gravity(q):
    w, x, y, z = q
    return np.array([2 * (w*y-z*x), -2 * (z*y+w*x), 1-2*(w*w+z*z)])


def build_duet_source_model(*, physics_dt=0.002):
    """Reproduce the published 23-DOF geometry and training actuator constants.

    Mesh assets are unmodified. Ground, actuators and solver settings are the
    additions that mjlab normally supplies to the upstream robot-only XML.
    """
    contract = json.loads(CONTRACT.read_text())
    root = ET.parse(SOURCE_XML).getroot()
    root.find("compiler").set("meshdir", str(SOURCE_XML.parent / "assets"))
    ET.SubElement(root, "option", timestep=str(physics_dt), integrator="implicitfast",
                  cone="pyramidal", iterations="10", tolerance="1e-8")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="12 12 .1",
                  rgba=".75 .75 .72 1", friction=".6 .005 .0001", condim="3")
    ET.SubElement(world, "light", pos="0 0 5", dir="0 0 -1", directional="true")
    actuator = ET.SubElement(root, "actuator")
    for name in contract["joint_names"]:
        ET.SubElement(actuator, "motor", name=name.removesuffix("_joint"), joint=name,
                      gear="1", forcelimited="true", forcerange="-139 139")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Upstream FULL_COLLISION: feet frictional; other primitive contacts normal-only.
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.endswith("_collision"):
            model.geom_condim[i] = 3 if "_foot" in name else 1
            if "_foot" in name:
                model.geom_friction[i, 0] = .6
    return model


class DuetController:
    """Named-joint adapter supporting source 23 DOF or explicit 29 DOF transfer."""
    def __init__(self, model, *, transfer=False):
        self.model = model
        self.contract = json.loads(CONTRACT.read_text())
        self.names = self.contract["joint_names"]
        self.joint_ids = np.array([model.joint(name).id for name in self.names])
        self.qpos_ids = model.jnt_qposadr[self.joint_ids]
        self.dof_ids = model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([self._actuator(j) for j in self.joint_ids])
        self.extra_joint_ids = np.array([j for j in range(model.njnt)
                                         if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
                                         and j not in self.joint_ids], dtype=int)
        if len(self.extra_joint_ids) and not transfer:
            raise ValueError("Extra joints require explicit transfer=True qualification")
        self.extra_qpos = model.jnt_qposadr[self.extra_joint_ids]
        self.extra_dof = model.jnt_dofadr[self.extra_joint_ids]
        self.extra_actuators = np.array([self._actuator(j) for j in self.extra_joint_ids], dtype=int)
        self.transfer = transfer
        self.dt = float(model.opt.timestep)
        self.decimation = round(self.contract["step_dt"] / self.dt)
        if abs(self.decimation*self.dt - .02) > 1e-10:
            raise ValueError("Physics timestep must divide 0.02 s exactly")
        self.default = np.array(self.contract["default_joint_pos"])
        self.kp = np.array(self.contract["joint_stiffness"])
        self.kd = np.array(self.contract["joint_damping"])
        self.scale = np.array(self.contract["action_scale"])
        self.offset = np.array(self.contract["action_offset"])
        self.limits = np.array([88,139,88,139,50,50,88,139,88,139,50,50,88] + [25]*10)
        self.model_before = {"damping":model.dof_damping[self.dof_ids].tolist(),
                             "armature":model.dof_armature[self.dof_ids].tolist(),
                             "mass_kg":float(model.body_mass.sum())}
        # mjlab BuiltinPositionActuatorCfg: motor inertia, no passive damping/friction.
        model.dof_armature[self.dof_ids] = self.kp / (20*np.pi)**2
        model.dof_damping[self.dof_ids] = 0
        model.dof_frictionloss[self.dof_ids] = 0
        model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_gainprm[:] = 0
        model.actuator_gainprm[:,0] = 1
        model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_biasprm[:] = 0
        model.actuator_dyntype[:] = mujoco.mjtDyn.mjDYN_NONE
        model.actuator_dynprm[:] = 0
        model.actuator_ctrllimited[:] = 0
        model.actuator_forcelimited[self.actuator_ids] = 1
        model.actuator_forcerange[self.actuator_ids] = np.c_[-self.limits,self.limits]
        options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
        self.policy=ort.InferenceSession(str(POLICY), options, providers=["CPUExecutionProvider"])
        self.input_name=self.policy.get_inputs()[0].name
        if self.policy.get_inputs()[0].shape[-1] != 71:
            raise ValueError("Unexpected DUET observation dimension")
        self.command=np.zeros(3,dtype=np.float32)
        self.requested_height=.73
        self.height=.73
        self.target=self.default.copy()
        self.arm_target=self.default[13:].copy()
        self.action=np.zeros(13,dtype=np.float32)
        self.last_observation=np.zeros(71,dtype=np.float32)
        self.counter=0

    def _actuator(self,j):
        found=np.flatnonzero(self.model.actuator_trnid[:,0] == j)
        if len(found)!=1:
            raise ValueError(f"Exactly one actuator required for {self.model.joint(j).name}")
        return int(found[0])

    def reset(self,data,*,base_position=(0,0,.8),yaw=0):
        mujoco.mj_resetData(self.model,data)
        data.qpos[:3]=base_position
        data.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        data.qpos[self.qpos_ids]=self.default
        data.qpos[self.extra_qpos]=0
        self.action[:]=0; self.target=self.default.copy(); self.arm_target=self.default[13:].copy()
        self.height=.73; self.requested_height=.73; self.command[:]=0; self.counter=0
        mujoco.mj_forward(self.model,data)

    def set_command(self,velocity=(0,0,0),*,height=.73,arm_targets=None):
        velocity=np.asarray(velocity,dtype=np.float32)
        if velocity.shape!=(3,) or not np.isfinite(velocity).all():
            raise ValueError("Expected three finite body-frame velocity commands")
        self.command=np.clip(velocity,[-1,-.5,-1],[1,.5,1]).astype(np.float32)
        self.requested_height=float(np.clip(height,.24,.73))
        if arm_targets:
            for name,value in arm_targets.items():
                k=self.names.index(name)
                if k<13: raise ValueError("Arms API cannot override learned leg/waist actions")
                bounds=self.model.jnt_range[self.joint_ids[k]]
                self.arm_target[k-13]=np.clip(float(value),*bounds)

    def observation(self,data):
        phase=2*np.pi*((self.counter*self.dt)%.6)/.6
        phases=[np.sin(phase),np.cos(phase)] if np.linalg.norm(self.command)>=.1 else [0,0]
        obs=np.concatenate((data.qvel[3:6],gravity(data.qpos[3:7]),self.command,phases,
                            data.qpos[self.qpos_ids]-self.default,data.qvel[self.dof_ids],
                            self.action,[self.height])).astype(np.float32)
        if obs.shape!=(71,) or not np.isfinite(obs).all(): raise ValueError("Invalid DUET observation")
        return obs

    def apply_control(self,data):
        self.target[13:]=self.arm_target
        tau=np.clip(self.kp*(self.target-data.qpos[self.qpos_ids])-self.kd*data.qvel[self.dof_ids],-self.limits,self.limits)
        data.ctrl[self.actuator_ids]=tau
        if len(self.extra_joint_ids):
            # Explicit 29->23 transfer only: lock waist roll/pitch and four wrist
            # pitch/yaw positions with joint PD, never qpos assignment at runtime.
            data.ctrl[self.extra_actuators]=np.clip(-80*data.qpos[self.extra_qpos]-3*data.qvel[self.extra_dof],-25,25)

    def step(self,data,before_step=None):
        if self.counter%self.decimation==0:
            goal=max(self.requested_height,.6) if np.any(np.abs(self.command)>.05) else self.requested_height
            self.height += float(np.clip(goal-self.height,-.008,.008))
            self.last_observation=self.observation(data)
            self.action=self.policy.run(None,{self.input_name:self.last_observation[None,:]})[0].reshape(-1)
            if self.action.shape!=(13,) or not np.isfinite(self.action).all(): raise ValueError("Invalid DUET action")
            self.target[:13]=self.offset+self.scale*self.action
        self.apply_control(data)
        if before_step:
            mujoco.mj_forward(self.model,data)
            before_step(self.model,data,self)
        mujoco.mj_step(self.model,data)
        self.counter+=1

    def audit(self):
        return {"controller":"DUET arm_robust_v8_21000", "upstream_commit":"439c21bd2817feedd519475e8301195b95cb6fcb",
                "policy_sha256":hashlib.sha256(POLICY.read_bytes()).hexdigest(),
                "contract_sha256":hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
                "adapter_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "joint_names":self.names,"qpos_indices":self.qpos_ids.tolist(),
                "action_names":self.names[:13],"joint_kp":self.kp.tolist(),"joint_kd":self.kd.tolist(),
                "joint_torque_limits_nm":self.limits.tolist(),"default_joint_pos":self.default.tolist(),
                "extra_joints_fixed_with_pd":[self.model.joint(int(j)).name for j in self.extra_joint_ids],
                "source_to_29dof_transfer":self.transfer,"physics_dt_s":self.dt,"control_dt_s":.02,
                "observations":self.contract["observation_names"],"observation_dim":71,"action_dim":13,
                "gait_period_s":.6,"walking_height_floor_m":.6,"stationary_height_range_m":[.24,.73],
                "world_pose_to_controller":False,"vision_to_controller":False,
                "external_wrenches":False,"runtime_qpos_assignment":False,
                "model_before_actuator_conversion":self.model_before}
