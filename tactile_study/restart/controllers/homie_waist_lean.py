"""Experimental physical waist-fold residual on HOMIE; qualification is separate.

The released policy does not observe waist pitch. This residual therefore needs
explicit transfer qualification; it is never enabled in a frozen old campaign.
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
from .homie import HomieController
from .qualification import arms_for_time
from .low_tasks import surface_top
from ..scenes import build_tree
from ..sensors import RobotLocalSensors


class HomieWaistLean(HomieController):
    def __init__(self,model,*,lean_rate_rad_s=.15):
        super().__init__(model)
        self.lean_rate=float(lean_rate_rad_s);self.lean=0.;self.requested_lean=0.
        self.waist_pitch_index=int(np.flatnonzero(self.extra==model.joint('waist_pitch_joint').id)[0])
        model.actuator_forcelimited[self.extra_actuators]=1
        model.actuator_forcerange[self.extra_actuators]=[-50.,50.]
    def reset(self,data,**kwargs):
        super().reset(data,**kwargs);self.lean=0.;self.requested_lean=0.
    def set_command(self,velocity=(0,0,0),*,height=.74,arm_targets=None,waist_lean_rad=0.):
        super().set_command(velocity,height=height,arm_targets=arm_targets)
        joint=int(self.extra[self.waist_pitch_index])
        self.requested_lean=float(np.clip(waist_lean_rad,max(0.,self.model.jnt_range[joint,0]),min(.5,self.model.jnt_range[joint,1])))
    def apply_control(self,data):
        super().apply_control(data)
        i=self.waist_pitch_index
        data.ctrl[self.extra_actuators[i]]=np.clip(200*(self.lean-data.qpos[self.extra_qpos[i]])-4*data.qvel[self.extra_dof[i]],-50,50)
    def step(self,data,before_step=None):
        self.lean+=float(np.clip(self.requested_lean-self.lean,-self.lean_rate*self.dt,self.lean_rate*self.dt))
        super().step(data,before_step=before_step)
    def audit(self):
        return {**super().audit(),'controller':'HOMIE experimental waist-pitch PD residual',
                'model_transfer':'27-observed-joint checkpoint on Menagerie29; waist roll PDzero, waist pitch smooth commanded physical PD fold; not observed by original policy',
                'residual_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'waist_pitch_rate_rad_s':self.lean_rate,'waist_pitch_torque_limit_nm':50.,
                'waist_pitch_policy_observation':'Excluded by original27-joint checkpoint; transfer limitation',
                'residual_inputs':'Commanded target plus local joint encoder/velocity only',
                'qualified_for_overhead_passage':False}


def qualify(output,*,lean=.2,duration=20.,speed=.4,height=.45):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    tree=build_tree('C02',10)
    for parent in tree.iter():
        for child in list(parent):
            if child.tag=='geom' and child.get('name','').startswith('scene__'):parent.remove(child)
    model=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'));data=mujoco.MjData(model)
    controller=HomieWaistLean(model);controller.reset(data)
    sensors=RobotLocalSensors(model,seed=3000)
    mujoco.mj_saveModel(model,str(output/'model.mjb'),None)
    snapshots=output/'source_snapshot';snapshots.mkdir()
    for path in (Path(__file__),Path(__file__).with_name('homie.py'),Path(__file__).with_name('qualification.py')):shutil.copy2(path,snapshots/path.name)
    rows=[];ts=[];qs=[];vs=[];forces=[];controls=[];obs=[];top=[];nonfoot=[];reason=None
    max_roll=max_pitch=0.;minimum_height=10.
    for step in range(round(duration/controller.dt)):
        t=float(data.time)
        controller.set_command((speed if t>=5 else 0.,0.,0.),height=height if t>=5.5 else .73,
                               arm_targets=arms_for_time(t,'forward'),waist_lean_rad=lean if t>=7 else 0.)
        if step%controller.decimation==0:
            mujoco.mj_forward(model,data)
            _,_,skin=sensors.read_contacts(data,step)
            q=data.qpos[3:7]
            roll=float(np.arctan2(2*(q[0]*q[1]+q[2]*q[3]),1-2*(q[1]**2+q[2]**2)))
            pitch=float(np.arcsin(np.clip(2*(q[0]*q[2]-q[3]*q[1]),-1,1)))
            max_roll=max(max_roll,abs(roll));max_pitch=max(max_pitch,abs(pitch));minimum_height=min(minimum_height,float(data.qpos[2]))
            bad=[r for r in skin if r['body_part'] not in ('foot','ankle') and r['force_n']>20.]
            if bad:nonfoot.append({'time_s':t,'parts':sorted({r['body_part'] for r in bad}),'maximum_force_n':max(r['force_n'] for r in bad)})
            top.append(surface_top(model,data));ts.append(t);qs.append(data.qpos.copy());vs.append(data.qvel.copy());forces.append(data.actuator_force.copy());controls.append(data.ctrl.copy());obs.append(controller.last_observation.copy())
            rows.append({'time_s':t,'whole_collision_aabb_top_m':top[-1],'pelvis_height_m':float(data.qpos[2]),'requested_waist_rad':controller.requested_lean,'smoothed_waist_target_rad':controller.lean,'actual_waist_pitch_rad':float(data.qpos[controller.extra_qpos[controller.waist_pitch_index]]),'roll_rad':roll,'pitch_rad':pitch,'local_skin':skin})
            if data.qpos[2]<.25 or abs(roll)>np.deg2rad(60) or abs(pitch)>np.deg2rad(60):reason='fall';break
        controller.step(data)
    ts=np.asarray(ts);qs=np.asarray(qs);top=np.asarray(top);late=ts>=12
    start=int(np.argmin(abs(ts-5)));distance=float(np.linalg.norm(qs[-1,:2]-qs[start,:2]))
    passed=reason is None and distance>=1. and max_roll<np.deg2rad(20) and max_pitch<np.deg2rad(45) and minimum_height>=.35 and not nonfoot
    report={'scope':'Development flat-floor waist-fold qualification only; no measured task trials','status':'passed' if passed else 'failed',
            'lean_command_rad':lean,'height_command_m':height,'speed_m_s':speed,'duration_s':float(data.time),'termination_reason':reason,
            'displacement_after5s_m':distance,'maximum_root_roll_deg':float(np.rad2deg(max_roll)),'maximum_root_pitch_deg':float(np.rad2deg(max_pitch)),
            'minimum_pelvis_height_m':minimum_height,'nonfoot_floor_contact_samples_over20n':len(nonfoot),
            'steady_window_s':[12,duration], 'steady_collision_aabb_top_range_m':[float(top[late].min()),float(top[late].max())] if np.any(late) else None,
            'steady_actual_waist_pitch_range_rad':[min(r['actual_waist_pitch_rad'] for r in rows if r['time_s']>=12),max(r['actual_waist_pitch_rad'] for r in rows if r['time_s']>=12)] if np.any(late) else None,
            'maximum_actual_waist_torque_nm':float(abs(np.asarray(forces)[:,controller.extra_actuators[controller.waist_pitch_index]]).max()),
            'actual_runtime_pose_or_vision_to_control':False,'external_base_forces':False,'runtime_qpos_override':False,
            'pass_criteria':'Complete20s,move>=1m,rootroll<20deg,pitch<45deg,pelvis>=.35m,no nonfoot-floor contact>20N; clearance envelope reported separately',
            'controller':controller.audit()}
    np.savez_compressed(output/'trajectory.npz',time_s=ts,qpos=qs,qvel=vs,actuator_force=forces,actuator_control=controls,policy_observation=obs)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (output/'evaluation.json').write_text(json.dumps(rows,separators=(',',':')),encoding='utf-8')
    (output/'nonfoot_floor_contacts.json').write_text(json.dumps(nonfoot,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='controller'}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--lean',type=float,default=.2);a=p.parse_args();qualify(a.output,lean=a.lean)
