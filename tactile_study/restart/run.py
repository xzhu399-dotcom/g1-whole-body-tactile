"""Execute a new prior-map tactile trial and preserve permitted inputs and truth.

The evaluator alone receives simulator root pose. Native contacts and all robot
surface contacts are sampled at 50 Hz, including empty frames; the physics and
torque loop runs at 500 Hz. Rates therefore mean sampled robot-time occupancy,
not a claim to detect every impact shorter than 20 milliseconds.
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
from .scenes import build_scene,prior_map
from .sensors import RobotLocalSensors,StanceOdometry
from .localization import TactilePoseFilter,PoseFilterConfig
from .navigation import TactileNavigator,wrap
from .controllers import DuetController

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_STUDY=ROOT/'study/tactile_navigation_restart'


def save_json(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def line(handle,value):handle.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
def yaw(q):return math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))


class Evaluator:
    """Ground-truth scoring is never passed back into the running navigator."""
    def __init__(self,model,truth):
        self.model=model;self.truth=truth;self.last_xy=None;self.path_length=0.;self.checkpoints=set()
        self.pose_errors=[];self.max_tilt=0.;self.max_force=0.;self.has_non_support_touch=False

    def observe(self,data,belief,surfaces):
        pose=np.r_[data.qpos[:2],yaw(data.qpos[3:7])]
        if self.last_xy is not None:self.path_length+=float(np.linalg.norm(pose[:2]-self.last_xy))
        self.last_xy=pose[:2].copy()
        mean=np.array(belief['mean_xy_yaw']);error=pose-mean;error[2]=wrap(error[2]);self.pose_errors.append(error)
        up=1-2*(data.qpos[4]**2+data.qpos[5]**2);tilt=float(math.acos(np.clip(up,-1,1)));self.max_tilt=max(self.max_tilt,tilt)
        if surfaces:self.max_force=max(self.max_force,max(r['normal_force_n'] for r in surfaces))
        if any(not r['is_support'] and r['normal_force_n']>=1 for r in surfaces):self.has_non_support_touch=True
        if data.qpos[2]<.36 or tilt>1.05:return 'fall',False,pose.tolist()
        goal=self.truth['goal'];distance=np.linalg.norm(pose[:2]-goal['center_xy'])
        reached=distance<=goal['radius_m']
        if goal['kind']=='pose_region':reached &= abs(wrap(pose[2]-goal['heading_rad']))<=goal['heading_tolerance_rad']
        if goal['kind']=='exterior_exit':
            # Entire robot body bounding spheres beyond the exit plane. Camera
            # cover/visual decorations are excluded from completion geometry.
            n=np.array(goal['outward_normal_xy']);p=np.array(goal['plane_point_xy'])
            geom_ids=[i for i in range(self.model.ngeom) if self.model.geom_bodyid[i]>0 and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])]
            front=min(float((data.geom_xpos[i,:2]-p)@n-self.model.geom_rbound[i]) for i in geom_ids)
            reached &= front>goal.get('whole_body_clearance_m',.02)
        if self.truth['checkpoints']:
            # A walking controller cannot receive credit for unimplemented stair
            # support, crawl clearance or posture-transition evaluators.
            reached=False
        return ('goal_reached' if reached else None),bool(reached),pose.tolist()

    def summary(self):
        errors=np.array(self.pose_errors)
        return {'path_length_m':self.path_length,'xy_pose_rmse_m':float(np.sqrt(np.mean(np.sum(errors[:,:2]**2,axis=1)))),
                'yaw_pose_rmse_deg':float(np.rad2deg(np.sqrt(np.mean(errors[:,2]**2)))),
                'final_pose_error_xy_yaw':errors[-1].tolist(),'maximum_tilt_deg':float(np.rad2deg(self.max_tilt)),
                'maximum_sampled_normal_force_n':self.max_force,'non_support_contact_observed':self.has_non_support_touch,
                'required_checkpoints_verified':sorted(self.checkpoints)}


def audit_run(directory):
    """Check recorded native force association and independently restore local FK."""
    directory=Path(directory)
    model=mujoco.MjModel.from_binary_path(str(directory/'model.mjb'));data=mujoco.MjData(model)
    with np.load(directory/'trajectory.npz',allow_pickle=False) as archive:
        ts=archive['time_s'];qpos=archive['qpos'];qvel=archive['qvel'];steps=archive['physics_step']
    with gzip.open(directory/'native_contacts.jsonl.gz','rt') as stream:frames=[json.loads(s) for s in stream]
    if len(frames)!=len(ts)-1:raise ValueError('Every sampled state and terminal state must be accounted for')
    by_step={int(frame['step']):frame for frame in frames}
    index={int(s):i for i,s in enumerate(steps[:-1])};max_local_error=0.;count=0
    with gzip.open(directory/'sensor_surface_contacts.jsonl.gz','rt') as stream:
        last_step=None
        for text in stream:
            row=json.loads(text);frame=by_step[row['step']];contact=frame['contacts'][row['contact_index']]
            if row['geom_id'] not in contact[1:3]:raise ValueError('Surface/native geometry mismatch')
            if abs(row['normal_force_n']-contact[7][0])>1e-8:raise ValueError('Surface/native force mismatch')
            if row['step']!=last_step:
                i=index[row['step']];data.qpos[:]=qpos[i];data.qvel[:]=qvel[i];mujoco.mj_kinematics(model,data);last_step=row['step']
            bid=model.body(row['body_name']).id
            reconstructed=data.xpos[bid]+data.xmat[bid].reshape(3,3)@np.array(row['point_body_local_m'])
            error=float(np.linalg.norm(reconstructed-row['point_world_m']));max_local_error=max(max_local_error,error)
            if error>1e-7:raise ValueError('Contact body-local reconstruction failed')
            count+=1
    result={'status':'passed','sampled_frames_including_empty':len(frames),'surface_rows_checked':count,
            'maximum_body_to_world_reconstruction_error_m':max_local_error,
            'native_force_matches':True,'sample_rate_hz':50,'continuous_500hz_contact_claim':False,
            'limits':'Recorded force/coordinate integrity, not a hardware calibration or guarantee of sub-frame impact detection.'}
    save_json(directory/'audit.json',result);return result


def execute(output,*,family='W01',variant=1,seed=1,duration=60.,cohort='development',strategy='active_touch',study_root=None):
    if family not in ('W01','W02','W04'):
        raise ValueError('Only raised-hand walking families are qualified by this runner; stairs/crawl need their own controllers/evaluator.')
    output=Path(output).resolve();study_root=Path(study_root or DEFAULT_STUDY).resolve()
    if output.exists():raise FileExistsError(f'Preserve existing execution: {output}')
    output.mkdir(parents=True);started=time.perf_counter()
    model,data,truth=build_scene(family,variant);prior=prior_map(family,variant)
    ctl=DuetController(model,transfer=True)
    rng=np.random.default_rng(seed)
    actual_initial=np.array(prior['prior_start_pose_xy_yaw'])+rng.normal(0,prior['initial_pose_std'])
    ctl.reset(data,base_position=(*actual_initial[:2],.8),yaw=actual_initial[2])
    sensors=RobotLocalSensors(model,seed=seed+1000);odom=StanceOdometry(sensors,initial_ground_height=prior['ground_height_m'])
    pose_filter=TactilePoseFilter(prior,prior['prior_start_pose_xy_yaw'],prior['initial_pose_std'],seed=seed+2000)
    navigator=TactileNavigator(prior,family_id=family,strategy=strategy);evaluator=Evaluator(model,truth)
    save_json(output/'prior_map.json',prior);save_json(output/'evaluator_truth.json',truth)
    save_json(output/'sensor_contract.json',{'sensor':asdict(sensors.config),'pose_filter':asdict(pose_filter.config),
        'allowed_inputs':'public prior, uncertain initial pose distribution, body-local skin, IMU gravity/gyro, joint encoders',
        'prohibited_inputs':'runtime root position/yaw, camera images/depth, opponent geometry identity, true root displacement',
        'contact_sampling_hz':50.,'physics_hz':1/ctl.dt,'initial_actual_pose_visible_to_navigator':False})
    save_json(output/'controller.json',ctl.audit())
    protocol_files=['run.py','navigation.py','scenes.py','sensors.py','localization.py','controllers/duet.py','controllers/qualification.py']
    protocol_hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in protocol_files}
    protocol_hashes['policy']=ctl.audit()['policy_sha256']
    protocol_digest=hashlib.sha256(json.dumps(protocol_hashes,sort_keys=True).encode()).hexdigest()
    save_json(output/'protocol_source_hashes.json',protocol_hashes)
    snapshot=output/'source_snapshot';snapshot.mkdir()
    for source in Path(__file__).parent.rglob('*.py'):
        dest=snapshot/source.relative_to(Path(__file__).parent);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    # Share identical immutable binary models across attempts, with hashes.
    model_cache=study_root/'compiled_models';model_cache.mkdir(exist_ok=True,parents=True)
    temporary=output/'model.mjb';mujoco.mj_saveModel(model,str(temporary),None)
    digest=hashlib.sha256(temporary.read_bytes()).hexdigest();cached=model_cache/(digest+'.mjb')
    if cached.exists():temporary.unlink()
    else:temporary.replace(cached)
    os.link(cached,temporary)
    times=[];poses=[];velocities=[];controls=[];steps=[];beliefs=[];commands=[];policy_observations=[]
    result=None;success=False;last_command=None
    native_path=output/'native_contacts.jsonl.gz';surface_path=output/'sensor_surface_contacts.jsonl.gz'
    with gzip.open(native_path,'wt',encoding='utf-8') as native_log,gzip.open(surface_path,'wt',encoding='utf-8') as skin_log,gzip.open(output/'permitted_inputs.jsonl.gz','wt',encoding='utf-8') as inputs_log,gzip.open(output/'navigation.jsonl.gz','wt',encoding='utf-8') as nav_log,gzip.open(output/'evaluator.jsonl.gz','wt',encoding='utf-8') as eval_log:
        for k in range(round(duration/ctl.dt)):
            if k%ctl.decimation==0:
                ctl.apply_control(data);mujoco.mj_forward(model,data)
                proprio=sensors.proprioception(data);native,surface,local=sensors.read_contacts(data,k)
                increment=odom.update(float(data.time),proprio,local)
                if increment['dt_s']>0:
                    pose_filter.predict(increment['delta_body_xy_m'],increment['delta_yaw_rad'],increment['dt_s'],
                        translation_std_m=increment['translation_std_m'],yaw_std_rad=increment['yaw_std_rad'])
                if strategy=='active_touch':
                    pose_filter.update_contacts(float(data.time),sensors.public_contacts(local),base_height_m=increment['base_height_estimate_m'],height_std_m=increment['height_std_m'])
                belief=pose_filter.estimate()
                action=navigator.update(data.time,belief,local,fused_contact_count=pose_filter.used_contacts)
                ctl.set_command(action['command_body_velocity'],height=action['height_m'],arm_targets=action['arm_targets'])
                result,success,actual=evaluator.observe(data,belief,surface)
                line(native_log,{'step':k,'time_s':float(data.time),'contacts':native})
                for row in surface:
                    c=native[row['contact_index']];other=c[2] if c[1]==row['geom_id'] else c[1]
                    row['counterpart_geom_name']=model.geom(other).name
                    row['counterpart_role']='support' if model.geom(other).name.startswith('scene__support__') else 'flat_ground' if model.geom(other).type==mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle'
                    line(skin_log,row)
                line(inputs_log,{'time_s':float(data.time),'step':k,'proprioception':proprio,'local_skin':local,'derived_odometry':increment})
                line(nav_log,{'time_s':float(data.time),'step':k,'belief':belief,'action':action,'independent_contacts_fused':pose_filter.used_contacts})
                line(eval_log,{'time_s':float(data.time),'step':k,'actual_pose_xy_yaw':actual,'task_result':result})
                times.append(float(data.time));poses.append(data.qpos.copy());velocities.append(data.qvel.copy());steps.append(k)
                controls.append(data.ctrl.copy());beliefs.append(belief['mean_xy_yaw']);commands.append(action['command_body_velocity']);policy_observations.append(ctl.last_observation.copy())
                last_command=action
                if result is not None:break
            ctl.step(data)
        # Terminal is explicit and distinct even if evaluator stopped on a sample.
        if times and float(data.time)<=times[-1]:ctl.step(data)
        times.append(float(data.time));poses.append(data.qpos.copy());velocities.append(data.qvel.copy());steps.append(ctl.counter)
    np.savez_compressed(output/'trajectory.npz',time_s=times,qpos=poses,qvel=velocities,physics_step=steps,torque=controls,
                        belief_mean_xy_yaw=beliefs,command_body_velocity=commands,policy_observation=policy_observations)
    save_json(output/'final_belief.json',pose_filter.snapshot());save_json(output/'navigation_events.json',navigator.events)
    metrics={'schema':'restart_prior_map_tactile_trial_v1','run_id':output.name,'family_id':family,'group_id':family,
        'variant':variant,'trial_id':seed,'seed':seed,'cohort':cohort,'strategy':strategy,'success':success,'completed':success,
        'termination_reason':result or 'time_limit','simulated_duration_s':float(data.time),'duration_s':float(data.time),
        'sampled_frames':len(times)-1,'physics_dt_s':ctl.dt,'control_dt_s':.02,'contact_sampling_dt_s':.02,
        'start_prior':prior['prior_start_pose_xy_yaw'],'actual_initial_pose_evaluator_only':actual_initial.tolist(),
        'model_sha256':digest,'protocol_sha256':protocol_digest,'tactile_enabled':True,
        'tactile_localization_enabled':strategy=='active_touch','reactive_tactile_control_enabled':True,
        'control_comparison':'proprio_route removes touch localization and deliberate probe selection; local collision recovery remains active',
        'independent_contacts_fused':pose_filter.used_contacts,
        'body_contact_recoveries':navigator.contact_recoveries,'active_probes_selected':navigator.probe_count,
        'last_navigation_phase':last_command['phase'],'whole_body_skin':True,'camera_to_controller':False,
        'runtime_world_pose_to_navigation':False,'odometry':'imperfect stance FK + gyro; never simulator root delta',
        'arms':'raised two-arm joint-space sweep with tactile extension reduction and body withdrawal',
        'external_wrenches_applied':bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),
        'runtime_root_state_assignment':False,'wallclock_s':time.perf_counter()-started,**evaluator.summary()}
    save_json(output/'metrics.json',metrics)
    audit_run(output)
    print(json.dumps(metrics,separators=(',',':')),flush=True)
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--family',choices=['W01','W02','W04'],default='W01');parser.add_argument('--variant',type=int,default=1)
    parser.add_argument('--seed',type=int,default=1);parser.add_argument('--duration',type=float,default=60.)
    parser.add_argument('--cohort',choices=['development','measured','control'],default='development')
    parser.add_argument('--strategy',choices=['active_touch','proprio_route'],default='active_touch')
    args=parser.parse_args();execute(args.output,family=args.family,variant=args.variant,seed=args.seed,duration=args.duration,cohort=args.cohort,strategy=args.strategy)


if __name__=='__main__':main()
