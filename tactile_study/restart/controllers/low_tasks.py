"""Native-physics low-posture task attempts with tactile feedback and prior maps.

C01 begins prone: stand/crawl transitions are explicitly not part of this executed
subtask. C03 can execute its crawl section but cannot receive full-task credit
without its required crouch transition. C02 uses physical HOMIE crouched walking;
clearances below its achieved envelope may fail. Every outcome is retained.
"""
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
from .crawl import CrawlController
from .homie import HomieController
from .qualification import arms_for_time
from .duet import gravity
from ..scenes import build_scene,prior_map
from ..sensors import RobotLocalSensors,StanceOdometry
from ..localization import TactilePoseFilter
from ..navigation import wrap,rotate
from ..run import save_json,line,audit_run,DEFAULT_STUDY


class LowPostureNavigator:
    """No simulator access: contact-triggered reverse/lateral recovery and posture."""
    def __init__(self,prior,family):
        self.prior=prior;self.family=family;self.crawl=family in ('C01','C03')
        self.route=[np.array(p,dtype=float) for p in prior['topology_hint']][1:]
        self.index=0;self.events=[];self.contact_recoveries=0;self.probe_count=0
        self.recovery_until=-1.;self.reaction=np.zeros(2);self.last_touch=-10.;self.extension=1.
        self.clearance_height=.45;self.requested_transition=False;self.tuck=0.
    def update(self,t,belief,contacts,**_):
        pose=np.array(belief['mean_xy_yaw']);cmd=np.zeros(3);height=.73;phase='settle_prone' if self.crawl else 'settle_raise_hands'
        active=[c for c in contacts if not c['is_support'] and c['force_n']>=2]
        if active:
            self.last_touch=t;force=sum(c['force_n'] for c in active)
            strongest=max(active,key=lambda c:c['force_n']);normal=np.asarray(strongest['normal_base'])
            if self.crawl and abs(normal[1])>.4:self.tuck=min(1.,self.tuck+.02)
            if not self.crawl and normal[2]<-.3:
                self.clearance_height=max(.43,self.clearance_height-.002)
            if force>65 and t>self.recovery_until+.25:
                n=normal[:2];norm=np.linalg.norm(n)
                self.reaction=n/norm if norm>.1 else np.array([-1.,0.]);self.recovery_until=t+.50
                self.contact_recoveries+=1;self.extension=.5
                self.events.append({'time_s':float(t),'kind':'contact_clearance_recovery','parts':sorted({c['body_part'] for c in active}),'force_n':float(force),'normal_navigation_frame':normal.tolist()})
        else:
            self.extension=min(1.,self.extension+.01)
            if self.family=='C01' and t-self.last_touch>2:self.tuck=max(0.,self.tuck-.003)
        start=2. if self.crawl else 5.
        if t>=start:
            while self.index<len(self.route)-1:
                to_next=self.route[self.index+1]-self.route[self.index]
                passed_plane=float((pose[:2]-self.route[self.index])@to_next)>0
                if np.linalg.norm(pose[:2]-self.route[self.index])<.25 or passed_plane:self.index+=1
                else:break
            target=self.route[self.index];direction=target-pose[:2];distance=np.linalg.norm(direction)
            heading=math.atan2(direction[1],direction[0]) if distance>.15 else pose[2]
            error=wrap(heading-pose[2]);cmd[2]=np.clip(1.3*error,-.35,.35)
            cmd[0]=(.5 if self.crawl else .4) if abs(error)<(1.2 if self.crawl else .65) and distance>.12 else 0.
            lateral=rotate(direction,-pose[2])[1]
            cmd[1]=np.clip(.25*lateral,-.12,.12)
            phase='supported_crawl_contact_navigation' if self.crawl else 'crouched_bipedal_contact_navigation'
            if self.crawl:
                # Public training configuration has lateral command range(0,0).
                # Probe by bounded heading variation, within its yaw command band.
                cmd[1]=0.
                if t-self.last_touch>1.:cmd[2]+= .06*math.sin(2*np.pi*t/6)
            else:
                # HOMIE starts gait upright, then continuously lowers; its
                # released checkpoint stalls if starting deep crouch at rest.
                height=self.clearance_height if t>=5.5 else .73
                end=max(r['x_interval_m'][1] for r in self.prior['motion_regions'])
                if pose[0]>end+.40:height=.73;phase='rise_after_estimated_far_edge'
            if t<self.recovery_until:
                if self.crawl:cmd[:]=[-.5,0.,.35*np.sign(self.reaction[1])]
                else:cmd[:2]=self.reaction*.4;cmd[2]=0.
                phase='tactile_reverse_and_steer_recovery' if self.crawl else 'tactile_reverse_or_lateral_recovery'
            if self.family=='C03' and pose[0]>2.15:
                self.tuck=1.;phase='tactile_narrow_support_crawl'
            if self.index==len(self.route)-1 and distance<(.20 if self.crawl else .60):
                cmd[:]=0.;phase='estimated_goal_hold'
                if not self.crawl:height=.73
        return {'time_s':float(t),'command_body_velocity':cmd.tolist(),'height_m':height,
                'arm_targets':{} if self.crawl else arms_for_time(t,'forward',self.extension),
                'phase':phase,'route_index':self.index,'contact_recoveries':self.contact_recoveries,
                'posture_tuck':self.tuck,
                'probe_count':self.probe_count,'strategy':'active_touch','runtime_world_pose_input':False,'camera_input':False,
                'executed_posture':'supported_prone_crawl' if self.crawl else 'crouched_bipedal_walk'}


def horizontal_heading(data,crawl):
    matrix=np.empty(9);mujoco.mju_quat2Mat(matrix,data.qpos[3:7]);axis=matrix.reshape(3,3)[:,2 if crawl else 0]
    return math.atan2(axis[1],axis[0])


def surface_top(model,data):
    ids=np.array([i for i in range(model.ngeom) if model.geom_bodyid[i]>0 and (model.geom_contype[i] or model.geom_conaffinity[i])])
    rotations=data.geom_xmat[ids].reshape(-1,3,3);aabb=model.geom_aabb[ids]
    centers=data.geom_xpos[ids]+np.einsum('nij,nj->ni',rotations,aabb[:,:3])
    extent=np.einsum('nij,nj->ni',abs(rotations),aabb[:,3:])
    return float(np.max(centers[:,2]+extent[:,2]))


class LowEvaluator:
    def __init__(self,model,truth,family):
        self.model=model;self.truth=truth;self.family=family;self.crawl=family in ('C01','C03');self.checkpoints=set();self.errors=[];self.previous=None;self.path_length=0.;self.max_force=0.;self.last_top=None;self.posture_violations=0;self.initial_hip_spread=None;self.minimum_hip_spread=None
    def observe(self,data,belief,surfaces):
        pose=np.r_[data.qpos[:2],horizontal_heading(data,self.crawl)];error=pose-np.array(belief['mean_xy_yaw']);error[2]=wrap(error[2]);self.errors.append(error)
        if self.previous is not None:self.path_length+=float(np.linalg.norm(pose[:2]-self.previous))
        self.previous=pose[:2].copy();g=gravity(data.qpos[3:7]);top=surface_top(self.model,data);self.last_top=top
        if surfaces:self.max_force=max(self.max_force,max(s['normal_force_n'] for s in surfaces))
        spread=float(np.mean([abs(data.qpos[self.model.jnt_qposadr[self.model.joint(f'{side}_hip_roll_joint').id]]) for side in ('left','right')]))
        if self.family=='C03':
            if 4<data.time<6:self.initial_hip_spread=spread
            if data.time>8:self.minimum_hip_spread=spread if self.minimum_hip_spread is None else min(self.minimum_hip_spread,spread)
        if data.time>2:
            if self.crawl and (data.qpos[2]<.10 or g[0]<.5):return 'crawl_collapse_or_loss_of_prone_support',False,pose.tolist()
            if not self.crawl and (data.qpos[2]<.25 or -g[2]<.45):return 'crouch_fall',False,pose.tolist()
        for cp in self.truth['checkpoints']:
            inside_y=cp['y_interval_m'][0]<=pose[1]<=cp['y_interval_m'][1]
            near_plane=abs(pose[0]-cp['plane_x_m'])<=.10
            posture_ok=(self.crawl and cp['required_posture']=='supported_crawl') or (not self.crawl and cp['required_posture'] in ('crouch','crouch_no_kneeling'))
            if self.family=='C03' and cp['name']=='higher_bar_section':posture_ok=self.initial_hip_spread is not None and spread<self.initial_hip_spread-.10
            if inside_y and near_plane and top<=cp['maximum_robot_surface_z_m'] and posture_ok:self.checkpoints.add(cp['name'])
        if not self.crawl:
            nonfoot_support=[s for s in surfaces if s['body_part'] not in ('foot','ankle') and s['normal_force_n']>25 and s['reaction_normal_world'][2]>.7 and s['point_world_m'][2]<.05]
            self.posture_violations += bool(nonfoot_support)
            if self.posture_violations>=5:return 'non_bipedal_floor_support',False,pose.tolist()
        goal=self.truth['goal'];reached=np.linalg.norm(pose[:2]-goal['center_xy'])<=goal['radius_m']
        passed=len(self.checkpoints)==len(self.truth['checkpoints'])
        if self.family=='C02':passed &= data.qpos[2]>.65
        # C01's executed task starts and ends prone; stand-up recovery is a
        # separate unqualified action, never silently counted as demonstrated.
        if reached and passed:return 'prone_passage_completed' if self.crawl else 'duck_passage_completed',True,pose.tolist()
        return None,False,pose.tolist()
    def summary(self):
        e=np.asarray(self.errors)
        return {'path_length_m':self.path_length,'xy_pose_rmse_m':float(np.sqrt(np.mean(np.sum(e[:,:2]**2,axis=1)))),'yaw_pose_rmse_deg':float(np.rad2deg(np.sqrt(np.mean(e[:,2]**2)))),'final_pose_error_xy_yaw':e[-1].tolist(),'maximum_sampled_normal_force_n':self.max_force,'required_checkpoints_verified':sorted(self.checkpoints),'final_robot_surface_top_m':self.last_top,'non_bipedal_floor_support_samples':self.posture_violations,'standing_transition_demonstrated':False if self.crawl else None,'hip_spread_reduction_rad':None if self.initial_hip_spread is None or self.minimum_hip_spread is None else self.initial_hip_spread-self.minimum_hip_spread}


def execute(output,*,family='C01',variant=1,seed=1,duration=35.,cohort='development',study_root=None,protocol=None):
    if family not in ('C01','C02','C03'):raise ValueError('Low-posture families only')
    if cohort!='development':
        if protocol is None:raise ValueError('Measured execution requires frozen campaign protocol')
        frozen=json.loads(Path(protocol).read_text())
        for name,digest in frozen['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed source after freeze: {name}')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);study_root=Path(study_root or DEFAULT_STUDY).resolve();started=time.perf_counter()
    model,data,truth=build_scene(family,variant);prior=prior_map(family,variant);crawl=family in ('C01','C03')
    ctl=CrawlController(model,transfer=True,control_dt=.008) if crawl else HomieController(model)
    rng=np.random.default_rng(seed);initial=np.array(prior['prior_start_pose_xy_yaw'])+rng.normal(0,prior['initial_pose_std'])
    if crawl:ctl.reset(data,pose='crawl',base_position=(*initial[:2],.25),yaw=initial[2])
    else:ctl.reset(data,base_position=(*initial[:2],.8),yaw=initial[2])
    sensors=RobotLocalSensors(model,seed=1000+seed,navigation_axis='body_z' if crawl else 'body_x');odom=StanceOdometry(sensors,initial_ground_height=0.,flat_support_height_constraint=True)
    pose_filter=TactilePoseFilter(prior,prior['prior_start_pose_xy_yaw'],prior['initial_pose_std'],seed=2000+seed);nav=LowPostureNavigator(prior,family);evaluator=LowEvaluator(model,truth,family)
    save_json(output/'prior_map.json',prior);save_json(output/'evaluator_truth.json',truth);save_json(output/'controller.json',ctl.audit())
    save_json(output/'executed_scope.json',{'source_scene_preserved':True,'initial_posture':'prone' if crawl else 'upright','final_required_posture':'prone' if crawl else 'upright','C01':'Crawl entirely under the vehicle from known initial prone posture and exit prone; standing transition is outside this executed scope.','C03':'Supported crawl changes to narrower limb-tuck pose around offset bars; second checkpoint requires measured bilateral hip-roll spread reduction >.10rad, not a claimed crawl-to-bipedal-crouch transition.','upright_transition_demonstrated':False if crawl else None})
    save_json(output/'sensor_contract.json',{'sensor':asdict(sensors.config),'navigation_axis':'body_z' if crawl else 'body_x','allowed_inputs':'prior map, uncertain initial own pose, local skin, IMU gravity/gyro, encoders','prohibited_inputs':'camera, depth, exact runtime root pose, collision counterpart identity','sampling_hz':50,'physics_hz':1/ctl.dt,'controller_hz':1/(ctl.dt*ctl.decimation),'support_classifier':'all_upward_reaction' if crawl else 'feet_upward_reaction','support_policy':'All upward support retained; crawling includes hand/forearm support, stair adapter not used','known_flat_floor':True,'height_constraint':'Upward support presumed on prior flat floor z=0. This task-specific assumption is invalid for elevated support; no stair reuse.'})
    snapshot=output/'source_snapshot';snapshot.mkdir()
    for src in Path(__file__).parents[1].rglob('*.py'):
        dst=snapshot/src.relative_to(Path(__file__).parents[1]);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    mujoco.mj_saveModel(model,str(output/'model.mjb'),None);digest=hashlib.sha256((output/'model.mjb').read_bytes()).hexdigest()
    cache=study_root/'compiled_models';cache.mkdir(parents=True,exist_ok=True);cached=cache/(digest+'.mjb')
    if cached.exists():(output/'model.mjb').unlink()
    else:(output/'model.mjb').replace(cached)
    os.link(cached,output/'model.mjb')
    times=[];poses=[];velocities=[];steps=[];controls=[];beliefs=[];commands=[];observations=[];result=None;success=False;action=None
    with gzip.open(output/'native_contacts.jsonl.gz','wt',encoding='utf-8') as native_log,gzip.open(output/'sensor_surface_contacts.jsonl.gz','wt',encoding='utf-8') as skin_log,gzip.open(output/'permitted_inputs.jsonl.gz','wt',encoding='utf-8') as inputs_log,gzip.open(output/'navigation.jsonl.gz','wt',encoding='utf-8') as nav_log,gzip.open(output/'evaluator.jsonl.gz','wt',encoding='utf-8') as eval_log:
        for k in range(round(duration/ctl.dt)):
            if k%round(.02/ctl.dt)==0:
                ctl.apply_control(data);mujoco.mj_forward(model,data)
                proprio=sensors.proprioception(data);native,surface,local=sensors.read_contacts(data,k);inc=odom.update(data.time,proprio,local)
                if inc['dt_s']>0:pose_filter.predict(inc['delta_body_xy_m'],inc['delta_yaw_rad'],inc['dt_s'],translation_std_m=inc['translation_std_m'],yaw_std_rad=inc['yaw_std_rad'])
                pose_filter.update_contacts(data.time,sensors.public_contacts(local),base_height_m=inc['base_height_estimate_m'],height_std_m=inc['height_std_m']);belief=pose_filter.estimate();action=nav.update(data.time,belief,local)
                ctl.set_command(action['command_body_velocity'],height=action['height_m'],arm_targets=action['arm_targets'])
                if crawl:ctl.set_posture(tuck=action['posture_tuck'])
                result,success,actual=evaluator.observe(data,belief,surface)
                if nav.requested_transition:result='required_crouch_transition_unqualified'
                line(native_log,{'step':k,'time_s':float(data.time),'contacts':native})
                for row in surface:
                    c=native[row['contact_index']];other=c[2] if c[1]==row['geom_id'] else c[1];row['counterpart_geom_name']=model.geom(other).name;row['counterpart_role']='support' if model.geom(other).name.startswith('scene__support__') else 'flat_ground' if model.geom(other).type==mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle';line(skin_log,row)
                line(inputs_log,{'time_s':float(data.time),'step':k,'proprioception':proprio,'local_skin':local,'derived_odometry':inc});line(nav_log,{'time_s':float(data.time),'step':k,'belief':belief,'action':action,'independent_contacts_fused':pose_filter.used_contacts});line(eval_log,{'time_s':float(data.time),'step':k,'actual_pose_xy_yaw':actual,'task_result':result})
                times.append(float(data.time));poses.append(data.qpos.copy());velocities.append(data.qvel.copy());steps.append(k);controls.append(data.ctrl.copy());beliefs.append(belief['mean_xy_yaw']);commands.append(action['command_body_velocity']);observations.append(ctl.last_observation.copy())
                if result is not None:break
            ctl.step(data)
        if times and data.time<=times[-1]:ctl.step(data)
        times.append(float(data.time));poses.append(data.qpos.copy());velocities.append(data.qvel.copy());steps.append(ctl.counter)
    np.savez_compressed(output/'trajectory.npz',time_s=times,qpos=poses,qvel=velocities,physics_step=steps,torque=controls,belief_mean_xy_yaw=beliefs,command_body_velocity=commands,policy_observation=observations)
    save_json(output/'final_belief.json',pose_filter.snapshot());save_json(output/'navigation_events.json',nav.events)
    metrics={'schema':'restart_prior_map_tactile_trial_v1','run_id':output.name,'family_id':family,'group_id':family,'variant':variant,'trial_id':seed,'seed':seed,'cohort':cohort,'strategy':'active_touch','success':success,'completed':success,'termination_reason':result or 'time_limit','simulated_duration_s':float(data.time),'duration_s':float(data.time),'sampled_frames':len(times)-1,'physics_dt_s':ctl.dt,'control_dt_s':ctl.dt*ctl.decimation,'contact_sampling_dt_s':.02,'model_sha256':digest,'tactile_enabled':True,'independent_contacts_fused':pose_filter.used_contacts,'body_contact_recoveries':nav.contact_recoveries,'active_probes_selected':nav.probe_count,'last_navigation_phase':action['phase'],'whole_body_skin':True,'camera_to_controller':False,'runtime_world_pose_to_navigation':False,'odometry':'imperfect stance/contact FK and gyro; no true root delta','arms':'policy-controlled load-bearing crawl arms' if crawl else 'raised active guarded hands, independent arm joint PD','external_wrenches_applied':bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),'runtime_root_state_assignment':False,'initial_posture':'prone' if crawl else 'upright','executed_motion':'four-limb-supported crawl with tactile limb-tuck adaptation' if family=='C03' else 'four-limb-supported crawl' if crawl else 'crouched bipedal walking','initial_actual_pose_evaluator_only':initial.tolist(),'task_scope':'prone-to-prone under-vehicle passage; standing transitions pending' if family=='C01' else 'prone crawl with physical limb-tuck pose change; full crouch/standing transitions not claimed' if family=='C03' else 'duck under obstruction without nonfoot floor support','wallclock_s':time.perf_counter()-started,**evaluator.summary()}
    if protocol:
        metrics['protocol_sha256']=hashlib.sha256(Path(protocol).read_bytes()).hexdigest()
        metrics['protocol_source_hashes']=frozen['source_hashes']
    metrics['support_classifier']='all_upward_reaction' if crawl else 'feet_upward_reaction'
    save_json(output/'metrics.json',metrics);audit_run(output);print(json.dumps(metrics,separators=(',',':')),flush=True);return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--family',choices=['C01','C02','C03'],default='C01');p.add_argument('--variant',type=int,default=1);p.add_argument('--seed',type=int,default=1);p.add_argument('--duration',type=float,default=35.);a=p.parse_args();execute(a.output,family=a.family,variant=a.variant,seed=a.seed,duration=a.duration)
