"""MIT G1-crawl policy adapter; source reproduction and transfer remain separate.

The original model has printed forearms, 21 movable joints, and inactive shin /
thigh collision shapes. Such a source reproduction cannot supply whole-body
contact measurements. The Menagerie transfer restores the study robot's native
whole-body collision model and is independently qualified.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import torch
from .duet import ROOT,gravity

ASSETS=ROOT/'study/tactile_navigation_restart/controller_assets/g1_crawl/sim2sim_mj'
UPSTREAM=ASSETS/'run_sim2sim.py'

def constants():
    """Extract only literal configuration data; do not import upstream GUI code."""
    wanted={'PYTORCH_JOINT_ORDER','TRAINING_DEFAULT_ANGLES','STAND_DEFAULT_ANGLES','JOINT_LIMITS'}
    out={}
    for node in ast.parse(UPSTREAM.read_text(encoding='utf-8')).body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in wanted:out[target.id]=ast.literal_eval(node.value)
    return out

def build_crawl_source_model(*,physics_dt=.002):
    tree=ET.parse(ASSETS/'scene.xml');root=tree.getroot();root.find('compiler').set('meshdir',str(ASSETS/'meshes'))
    # Published scene is robot-only despite its filename. Explicit fixture addition.
    ET.SubElement(root.find('worldbody'),'geom',name='floor',type='plane',size='10 10 .1',rgba='.75 .75 .72 1',friction='.6 .005 .0001')
    ET.SubElement(root,'option',timestep=str(physics_dt))
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

class CrawlController:
    def __init__(self,model,*,policy='crawl',transfer=False,control_dt=.008,gain_multiplier=1.4):
        self.model=model;self.transfer=transfer;self.dt=float(model.opt.timestep);self.decimation=round(control_dt/self.dt);self.control_dt=self.decimation*self.dt
        self.c=constants();self.names=self.c['PYTORCH_JOINT_ORDER']
        self.policy_paths={name:ASSETS/f'policies/policy_{name}.pt' for name in ('crawl','crawl_start','shamble')}
        self.actual_names=[model.joint(i).name for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
        self.actual_joints=np.array([model.joint(n).id for n in self.actual_names]);self.qpos_ids=model.jnt_qposadr[self.actual_joints];self.dof_ids=model.jnt_dofadr[self.actual_joints]
        self.actuators=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j)[0]) for j in self.actual_joints])
        # The released source robot omits wrist-roll motors; its policy always
        # receives zeros there. Preserve that contract when adding physical wrists.
        self.map=np.array([self.actual_names.index(n) if n in self.actual_names and not n.endswith('wrist_roll_joint') else -1 for n in self.names]);self.valid=self.map>=0
        self.bounds=model.jnt_range[self.actual_joints].copy();self.gain_multiplier=gain_multiplier
        if transfer:
            # Source actuator gains and armatures, mapped by name; additional joints joint-PD held zero.
            src=build_crawl_source_model()
            for name,jid,aid,dof in zip(self.actual_names,self.actual_joints,self.actuators,self.dof_ids):
                if name in [src.joint(j).name for j in range(src.njnt)]:
                    sj=src.joint(name).id;sa=int(np.flatnonzero(src.actuator_trnid[:,0]==sj)[0]);kp=src.actuator_gainprm[sa,0];kd=-src.actuator_biasprm[sa,2];model.dof_armature[dof]=src.dof_armature[src.jnt_dofadr[sj]]
                else:kp=300. if name in ('waist_roll_joint','waist_pitch_joint') else 40.;kd=12. if name in ('waist_roll_joint','waist_pitch_joint') else 2.
                model.actuator_gainprm[aid,0]=kp;model.actuator_biasprm[aid]=0;model.actuator_biasprm[aid,1]=-kp;model.actuator_biasprm[aid,2]=-kd;model.actuator_biastype[aid]=mujoco.mjtBias.mjBIAS_AFFINE
                model.dof_damping[dof]=0;model.dof_frictionloss[dof]=0
        model.actuator_gainprm[self.actuators,0]*=gain_multiplier
        model.actuator_biasprm[self.actuators,1:3]*=gain_multiplier
        torch.set_num_threads(1);self.policies={n:torch.jit.load(str(p),map_location='cpu').eval() for n,p in self.policy_paths.items()}
        self.action=np.zeros(23,dtype=np.float32);self.command=np.zeros(3,dtype=np.float32);self.last_observation=np.zeros(75,dtype=np.float32);self.counter=0;self.requested_tuck=0.;self.tuck=0.
        self.switch_policy(policy)
    def switch_policy(self,name):
        self.policy_name=name;self.policy=self.policies[name]
        self.defaults=self.c['TRAINING_DEFAULT_ANGLES' if name=='crawl' else 'STAND_DEFAULT_ANGLES']
        self.default=np.array([self.defaults.get(n,0.) for n in self.actual_names]);self.default_policy=np.array([self.defaults.get(n,0.) for n in self.names]);self.action[:]=0;self.target=self.default.copy()
    def reset(self,data,*,pose='crawl',base_position=None,yaw=0.):
        mujoco.mj_resetData(self.model,data);p=json.loads((ASSETS/f'poses/{"crawl" if pose=="crawl" else "default"}-pose.json').read_text())['poses'][0]
        data.qpos[:3]=p['base_pos'] if base_position is None else base_position
        pitch=p['base_rpy'][1];data.qpos[3:7]=[np.cos(yaw/2)*np.cos(pitch/2),-np.sin(yaw/2)*np.sin(pitch/2),np.cos(yaw/2)*np.sin(pitch/2),np.sin(yaw/2)*np.cos(pitch/2)]
        data.qpos[self.qpos_ids]=[p['joints'].get(n,0.) for n in self.actual_names];self.counter=0;self.action[:]=0;self.requested_tuck=0.;self.tuck=0.;mujoco.mj_forward(self.model,data)
    def set_posture(self,*,tuck=0.):
        self.requested_tuck=float(np.clip(tuck,0,1))
    def set_command(self,velocity=(0,0,0),**_):
        # Crawl policy's local forward corresponds to robot body-z while prone;
        # semantic command remains forward/lateral/yaw in the navigation plane.
        self.command=np.asarray(velocity,dtype=np.float32)
        if abs(float(self.command[1]))>1e-8:
            raise ValueError('Released crawl task trained lin_vel_y=(0,0); steer with forward/reverse and yaw, not unqualified lateral commands')
    def observation(self,data):
        q=np.zeros(23);v=np.zeros(23);q[self.valid]=data.qpos[self.qpos_ids][self.map[self.valid]];v[self.valid]=data.qvel[self.dof_ids][self.map[self.valid]]
        return np.concatenate((gravity(data.qpos[3:7]),self.command,q-self.default_policy,v,self.action)).astype(np.float32)
    def apply_control(self,data):
        data.ctrl[self.actuators]=self.target
    def step(self,data,before_step=None):
        if self.counter%self.decimation==0:
            self.last_observation=self.observation(data)
            with torch.inference_mode():self.action=self.policy(torch.from_numpy(self.last_observation)).numpy().reshape(-1)
            delta=np.zeros(len(self.actual_names));delta[self.map[self.valid]]=self.action[self.valid]
            self.tuck+=float(np.clip(self.requested_tuck-self.tuck,-self.control_dt,self.control_dt))
            residual=np.zeros(len(self.actual_names))
            for side,sign in (('left',1),('right',-1)):
                for part,offset in (('hip_roll',-.30*sign),('shoulder_roll',-.20*sign),('shoulder_yaw',-.12*sign),('elbow',.15)):
                    residual[self.actual_names.index(f'{side}_{part}_joint')]=offset*self.tuck
            self.target=np.clip(self.default+.5*delta+residual,self.bounds[:,0],self.bounds[:,1])
        self.apply_control(data)
        if before_step:mujoco.mj_forward(self.model,data);before_step(self.model,data,self)
        mujoco.mj_step(self.model,data);self.counter+=1
    def audit(self):
        return {'controller':'jloganolson/g1_crawl','upstream_commit':'935e8b9c857bd494b952603c0453800a0cf5c9d2','upstream_license':'MIT','source_model':'21-DOF G1 with custom light forearms and inactive thigh/shin collisions','transfer_to_menagerie':self.transfer,'policy_name':self.policy_name,'policy_sha256':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in self.policy_paths.items()},'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'obs_dim':75,'action_dim':23,'observed_joint_names':self.names,'model_joint_names':self.actual_names,'control_dt_s':self.control_dt,'physics_dt_s':self.dt,'action_scale':.5,'gain_multiplier':self.gain_multiplier,'obs':'gravity, commanded forward/lateral/yaw, relative joint encoder positions, velocities, previous actions','global_pose_input':False,'vision_input':False,'external_base_wrenches':False,'runtime_qpos_assignment':False,'provenance_limitation':'Author states final exact training rewards are not recoverable from repository.'}

def qualify(output,*,kind='source',mode='crawl',control_dt=.008,speed=.2,duration=20.,tuck=0.):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if kind=='source':model=build_crawl_source_model();data=mujoco.MjData(model)
    else:
        from tactile_study.sim import build_model
        model,data=build_model(collision_mode='native')
    # MuJoCo's mj_saveLastXML refers to the last parsed XML globally. Export
    # before the adapter parses its reference-gains robot so shapes match qpos.
    mujoco.mj_saveLastXML(str(output/'model.xml'),model)
    ctl=CrawlController(model,policy='crawl' if mode=='crawl' else 'shamble',transfer=kind!='source',control_dt=control_dt)
    ctl.reset(data,pose='crawl' if mode=='crawl' else 'stand')
    (output/'protocol.json').write_text(json.dumps({'cohort':'development_only','model_kind':kind,'initial_pose':'prone' if mode=='crawl' else 'upright','transition_sequence':'shamble for 3s; crawl_start 3-9s; crawl 9s onwards' if mode=='transition' else None,'duration_s':duration,'speed_command_m_s':speed,'pass_rule':'displacement>=.5m; pelvis stays .12-.65m after settling; final gravity_x>.7 (prone), support contacts on feet and upper limbs; no external wrenches','source_floor_added':True,'source_control_dt_bug':'published XML has no timestep: default .002 x4=.008s despite code comment 50Hz; both rates independently qualified'},indent=2))
    source=output/'source_snapshot';source.mkdir();shutil.copy2(Path(__file__),source/'crawl.py')
    times=[];poses=[];vels=[];obs=[];actions=[];commands=[];contacts=[];minz=3.;maxz=0.;reason=None;parts=set();maxforce=0.
    for k in range(round(duration/ctl.dt)):
        t=float(data.time)
        if mode=='transition':
            if t>=3 and ctl.policy_name=='shamble':ctl.switch_policy('crawl_start')
            if t>=9 and ctl.policy_name=='crawl_start':ctl.switch_policy('crawl')
        ctl.set_command((speed if t>2 else 0,0,0));ctl.set_posture(tuck=tuck if t>8 else 0);ctl.step(data)
        if t>10:minz=min(minz,float(data.qpos[2]));maxz=max(maxz,float(data.qpos[2]))
        if k%10==0:
            times.append(float(data.time));poses.append(data.qpos.copy());vels.append(data.qvel.copy());obs.append(ctl.last_observation.copy());actions.append(ctl.action.copy());commands.append(ctl.command.copy())
            for j in range(data.ncon):
                c=data.contact[j];f=np.zeros(6);mujoco.mj_contactForce(model,data,j,f);force=float(np.linalg.norm(f[:3]));maxforce=max(maxforce,force)
                if force>1:
                    g1=model.geom(c.geom1).name;g2=model.geom(c.geom2).name;parts.update((g1,g2));contacts.append({'time_s':float(data.time),'geom1':g1,'geom2':g2,'position_world_m':c.pos.tolist(),'force_n':force})
        if data.qpos[2]<.04 or not np.isfinite(data.qpos).all():reason='nonfinite_or_pelvis_below_4cm';break
    times.append(float(data.time));poses.append(data.qpos.copy());vels.append(data.qvel.copy());q=np.asarray(poses);disp=float(np.linalg.norm(q[-1,:2]-q[0,:2]));g=gravity(data.qpos[3:7]);upper=any(any(p in n for p in ['hand','wrist','elbow','forearm']) for n in parts);feet=any('foot' in n or 'ankle_roll' in n for n in parts)
    passed=reason is None and disp>=.5 and minz>=.12 and maxz<=.65 and g[0]>.7 and upper and feet
    report={'status':'passed' if passed else 'failed','qualification_only':True,'measured_task_attempts':0,'model_kind':kind,'mode':mode,'commanded_tuck_after_8s':tuck,'executed_duration_s':float(data.time),'xy_displacement_m':disp,'final_position_m':data.qpos[:3].tolist(),'pelvis_height_range_after_10s_m':[minz,maxz] if maxz else None,'final_gravity_body':g.tolist(),'upper_limb_support_seen':upper,'foot_support_seen':feet,'sampled_contact_geoms':sorted(parts),'maximum_sampled_contact_force_n':maxforce,'termination_reason':reason,'audit':ctl.audit()}
    np.savez_compressed(output/'trajectory.npz',time_s=times,qpos=q,qvel=vels,policy_observation=obs,action=actions,command=commands)
    (output/'contacts.json').write_text(json.dumps(contacts,separators=(',',':')));(output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='audit'}),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--model',choices=['source','menagerie'],default='source');p.add_argument('--mode',choices=['crawl','transition'],default='crawl');p.add_argument('--control-dt',type=float,default=.008);p.add_argument('--speed',type=float,default=.2);p.add_argument('--duration',type=float,default=20.);p.add_argument('--tuck',type=float,default=0.);a=p.parse_args();qualify(a.output,kind=a.model,mode=a.mode,control_dt=a.control_dt,speed=a.speed,duration=a.duration,tuck=a.tuck)
