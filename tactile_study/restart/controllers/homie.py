"""HOMIE's public 76x6-history, 12-action CPU checkpoint adapter.

Explicit transfer to Menagerie 29 DOF: the policy observes 27 joints; waist
roll/pitch are held with joint PD. Upstream CC BY-NC-SA 4.0 license is preserved
under controller_assets/homie. This adapter alone does not establish capability.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort
from .duet import ROOT, gravity

ASSETS=ROOT/'study/tactile_navigation_restart/controller_assets/homie'
POLICY=ASSETS/'HomieDeploy/deploy.onnx'
NAMES=[f'{s}_{part}_joint' for s in ('left','right') for part in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]+['waist_yaw_joint']+[f'{s}_{part}_joint' for s in ('left','right') for part in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]

class HomieController:
    def __init__(self,model):
        self.model=model;self.dt=float(model.opt.timestep);self.decimation=round(.02/self.dt)
        if abs(self.dt*self.decimation-.02)>1e-8:raise ValueError('Physics timestep must divide .02')
        self.names=NAMES;self.joint_ids=np.array([model.joint(n).id for n in NAMES]);self.qpos_ids=model.jnt_qposadr[self.joint_ids];self.dof_ids=model.jnt_dofadr[self.joint_ids]
        self.actuators=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j)[0]) for j in self.joint_ids])
        self.extra=np.array([model.joint(n).id for n in ('waist_roll_joint','waist_pitch_joint')]);self.extra_qpos=model.jnt_qposadr[self.extra];self.extra_dof=model.jnt_dofadr[self.extra];self.extra_actuators=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j)[0]) for j in self.extra])
        self.default=np.array([-.1,0,0,.3,-.2,0]*2+[0]*15,dtype=float)
        self.kp=np.array([150,150,150,300,40,40]*2+[300]+[200,200,200,100,20,20,20]*2,dtype=float)
        self.kd=np.array([2,2,2,4,4,4]*2+[5]+[4,4,4,1,.5,.5,.5]*2,dtype=float)
        self.limits=np.array([88,88,88,139,50,50]*2+[88]+[25,25,25,25,25,5,5]*2,dtype=float)
        model.actuator_gaintype[:]=mujoco.mjtGain.mjGAIN_FIXED;model.actuator_gainprm[:]=0;model.actuator_gainprm[:,0]=1;model.actuator_biastype[:]=mujoco.mjtBias.mjBIAS_NONE;model.actuator_biasprm[:]=0;model.actuator_ctrllimited[:]=0
        model.actuator_forcelimited[self.actuators]=1;model.actuator_forcerange[self.actuators]=np.c_[-self.limits,self.limits]
        options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
        self.policy=ort.InferenceSession(str(POLICY),options,providers=['CPUExecutionProvider']);self.input_name=self.policy.get_inputs()[0].name
        if self.policy.get_inputs()[0].shape[-1]!=456:raise ValueError('HOMIE requires 456 observations')
        self.command=np.zeros(3,dtype=np.float32);self.height=.74;self.requested_height=.74;self.action=np.zeros(12,dtype=np.float32);self.target=self.default.copy();self.history=np.zeros((6,76),dtype=np.float32);self.last_observation=np.zeros(456,dtype=np.float32);self.counter=0
    def reset(self,data,*,base_position=(0,0,.8),yaw=0):
        mujoco.mj_resetData(self.model,data);data.qpos[:3]=base_position;data.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];data.qpos[self.qpos_ids]=self.default;data.qpos[self.extra_qpos]=0;mujoco.mj_forward(self.model,data)
        self.counter=0;self.history[:]=0;self.action[:]=0;self.target=self.default.copy();self.height=.74;self.requested_height=.74;self.command[:]=0
    def set_command(self,velocity=(0,0,0),*,height=.74,arm_targets=None):
        self.command=np.asarray(velocity,dtype=np.float32);self.requested_height=float(np.clip(height,.2,.74))
        if arm_targets:
            for name,value in arm_targets.items():
                i=self.names.index(name)
                if i<13:raise ValueError('Upper body only')
                self.target[i]=np.clip(value,*self.model.jnt_range[self.joint_ids[i]])
    def observation(self,data):
        return np.concatenate((np.r_[self.command,[self.height]]*np.array([2,2,.25,1]),.5*data.qvel[3:6],gravity(data.qpos[3:7]),data.qpos[self.qpos_ids]-self.default,.05*data.qvel[self.dof_ids],self.action)).astype(np.float32)
    def apply_control(self,data):
        data.ctrl[self.actuators]=np.clip(self.kp*(self.target-data.qpos[self.qpos_ids])-self.kd*data.qvel[self.dof_ids],-self.limits,self.limits)
        data.ctrl[self.extra_actuators]=np.clip(-200*data.qpos[self.extra_qpos]-4*data.qvel[self.extra_dof],-50,50)
    def step(self,data,before_step=None):
        if self.counter%self.decimation==0:
            self.height+=float(np.clip(self.requested_height-self.height,-.004,.004));self.history[:-1]=self.history[1:];self.history[-1]=self.observation(data);self.last_observation=self.history.ravel().copy()
            self.action=np.clip(self.policy.run(None,{self.input_name:self.last_observation[None,:]})[0].reshape(-1),-100,100);self.target[:12]=self.default[:12]+.25*self.action
        self.apply_control(data)
        if before_step:mujoco.mj_forward(self.model,data);before_step(self.model,data,self)
        mujoco.mj_step(self.model,data);self.counter+=1
    def audit(self):
        return {'controller':'HOMIE public deploy.onnx','source_url':'https://github.com/InternRobotics/Homie','upstream_commit':'03323bce3f3df269c71ce0cbddfb9abc1d4d9a48','policy_sha256':hashlib.sha256(POLICY.read_bytes()).hexdigest(),'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model_transfer':'27-observed-joint policy on Menagerie 29 DOF; waist roll/pitch joint PD held zero; Dex3 hand mass mismatch remains','joint_names':self.names,'joint_kp':self.kp.tolist(),'joint_kd':self.kd.tolist(),'observations':'6 frames x76: 4 scaled commands, 3 gyro, 3 gravity, 27 relative joints, 27 scaled velocities, 12 previous actions','physics_dt_s':self.dt,'control_dt_s':.02,'external_wrenches':False,'runtime_qpos_assignment':False,'vision_to_controller':False,'global_translation_to_controller':False}
