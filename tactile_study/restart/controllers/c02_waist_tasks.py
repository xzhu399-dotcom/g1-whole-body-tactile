"""Fresh C02 waist-fold/contact recovery protocol with structural exit scoring."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np
from .homie_waist_lean import HomieWaistLean
from .low_tasks import LowPostureNavigator,LowEvaluator,horizontal_heading
from .qualification import arms_for_time
from .collision_extents import RobotCollisionExtents
from ..scenes import build_scene,prior_map
from ..sensors import RobotLocalSensors,StanceOdometry
from ..localization import TactilePoseFilter
from ..run import save_json,line,audit_run,DEFAULT_STUDY


def robot_projection_bounds(model,data,axis):
    """Conservative internal-model FK bounds; caller controls pose provenance."""
    ids=np.flatnonzero((model.geom_bodyid>0)&((model.geom_contype!=0)|(model.geom_conaffinity!=0)))
    r=data.geom_xmat[ids].reshape(-1,3,3);aabb=model.geom_aabb[ids]
    center=data.geom_xpos[ids]+np.einsum('nij,nj->ni',r,aabb[:,:3])
    local_axes=np.einsum('j,njk->nk',axis,r)
    extent=np.sum(abs(local_axes)*aabb[:,3:],axis=1)
    return float(np.min(center@axis-extent)),float(np.max(center@axis+extent))


class WaistDuckNavigator(LowPostureNavigator):
    def __init__(self,prior):
        super().__init__(prior,'C02');self.lean_goal=.20;self.overhead_recoveries=[]
        self.previous_recoveries=0;self.requested_stop_reason=None
        self.far=max(region['x_interval_m'][1] for region in prior['motion_regions'])
    def update(self,t,belief,contacts,*,body_rear_offset_x_m):
        action=super().update(t,belief,contacts)
        overhead=[hit for hit in contacts if not hit['is_support'] and hit['force_n']>=2 and hit['normal_base'][2]<-.25]
        if overhead:
            self.lean_goal=min(.35,self.lean_goal+.01)
            if self.contact_recoveries>self.previous_recoveries:
                self.overhead_recoveries.append({'time_s':float(t),'estimated_x_m':float(belief['mean_xy_yaw'][0]),'lean_target_rad':self.lean_goal})
                self.events.append({'time_s':float(t),'kind':'overhead_touch_increases_waist_fold','target_rad':self.lean_goal,'parts':sorted({hit['body_part'] for hit in overhead})})
        self.previous_recoveries=self.contact_recoveries
        estimated_rear=float(belief['mean_xy_yaw'][0]+body_rear_offset_x_m)
        uncertainty=float(np.sqrt(max(0.,belief['covariance_se2'][0][0])))
        rear_clear=estimated_rear-self.far>.12+min(.20,uncertainty)
        if t>=5.5:
            if rear_clear:
                action['height_m']=.73;action['waist_lean_rad']=0.;action['phase']='rise_after_estimated_whole_body_clearance'
                if t>=self.recovery_until:action['command_body_velocity']=[.25,0.,float(np.clip(-belief['mean_xy_yaw'][2],-.2,.2))]
            else:
                action['height_m']=.45;action['waist_lean_rad']=self.lean_goal
                if action['phase'] in ('estimated_goal_hold','rise_after_estimated_far_edge'):
                    action['command_body_velocity']=[.25,0.,float(np.clip(-belief['mean_xy_yaw'][2],-.2,.2))]
                if t>=self.recovery_until:action['phase']='waist_fold_and_tactile_clearance_navigation'
        else:action['waist_lean_rad']=0.
        if len(self.overhead_recoveries)>=3 and self.lean_goal>=.35:
            recent=self.overhead_recoveries[-3:];progress=max(r['estimated_x_m'] for r in recent)-min(r['estimated_x_m'] for r in recent)
            if progress<.15 and t>recent[-1]['time_s']+.60:
                self.requested_stop_reason='clearance_unresolved_at_qualified_posture'
                action['command_body_velocity']=[0.,0.,0.];action['phase']=self.requested_stop_reason
        action.update({'estimated_body_rear_x_m':estimated_rear,'nominal_obstruction_far_plane_x_m':self.far,
                       'estimated_body_rear_clear':rear_clear,'overhead_recovery_episode_count':len(self.overhead_recoveries),
                       'body_rear_source':'internal-model FK from local joint encoders/gravity, rotated by estimated yaw',
                       'requested_stop_reason':self.requested_stop_reason})
        return action


class StructuralDuckEvaluator(LowEvaluator):
    def __init__(self,model,truth):
        super().__init__(model,truth,'C02')
        duct=next(o for o in truth['obstacles'] if o['name']=='overhead_duct')
        self.far=float(duct['pos'][0]+duct['size'][0]);self.support_history=[];self.structural_hold_start=None
        self.minimum_rear_x=None;self.verified_exit=False
        self.extents=RobotCollisionExtents(model)
    def observe(self,data,belief,surfaces):
        reason,_,pose=super().observe(data,belief,surfaces)
        if reason in ('crouch_fall','non_bipedal_floor_support'):return reason,False,pose
        _,top=self.extents.bounds(data,np.array([0.,0.,1.]))
        self.last_top=top
        for checkpoint in self.truth['checkpoints']:
            if (checkpoint['y_interval_m'][0]<=pose[1]<=checkpoint['y_interval_m'][1]
                    and abs(pose[0]-checkpoint['plane_x_m'])<=.10 and top<=checkpoint['maximum_robot_surface_z_m']):
                self.checkpoints.add(checkpoint['name'])
        rear,_=self.extents.bounds(data,np.array([1.,0.,0.]))
        self.minimum_rear_x=rear
        feet={s['side'] for s in surfaces if s['body_part'] in ('foot','ankle') and s['normal_force_n']>=20 and s['reaction_normal_world'][2]>.7 and s['point_world_m'][2]<.05}
        self.support_history=[row for row in self.support_history if data.time-row[0]<=.22]
        self.support_history.append((float(data.time),feet))
        q=data.qpos[3:7];tilt=float(np.arccos(np.clip(1-2*(q[1]**2+q[2]**2),-1,1)))
        inside=bool(self.truth['checkpoints'][0]['y_interval_m'][0]<=data.qpos[1]<=self.truth['checkpoints'][0]['y_interval_m'][1])
        condition=bool(len(self.checkpoints)==len(self.truth['checkpoints']) and rear>=self.far+.02 and data.qpos[2]>.65 and tilt<np.deg2rad(25) and feet and inside and self.posture_violations==0)
        if condition:
            if self.structural_hold_start is None:self.structural_hold_start=float(data.time)
        else:self.structural_hold_start=None
        both=set().union(*(row[1] for row in self.support_history))=={'left','right'}
        if self.structural_hold_start is not None and data.time-self.structural_hold_start>=.20 and both:
            self.verified_exit=True;return 'duck_whole_body_exit_and_upright_recovery',True,pose
        return None,False,pose
    def summary(self):
        return {**super().summary(),'structural_whole_body_exit_verified':self.verified_exit,
                'terminal_collision_rear_x_m':self.minimum_rear_x,'actual_overhead_far_plane_x_m':self.far,
                'structural_clearance_m':None if self.minimum_rear_x is None else self.minimum_rear_x-self.far,
                'completion_criterion':'Low checkpoint using exact compiled collision geometry extrema; every collision surface beyond overhead far plane+2cm; pelvis>.65m,tilt<25deg,foot-only support continuously>=.20s, both feet loaded during window; within exit corridor. No exact XY goal-center condition.',
                'surface_extent_method':'Exact primitive support and convex-hull vertex extrema of compiled collision meshes; no rotated-AABB height overestimate.'}


def execute(output,*,variant=1,seed=1,duration=40.,cohort='development',protocol=None,study_root=None):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    frozen=None
    if cohort!='development':
        if protocol is None:raise ValueError('Measured trials require frozen protocol')
        frozen=json.loads(Path(protocol).read_text())
        for name,digest in frozen['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed frozen source: {name}')
    model,data,truth=build_scene('C02',variant);prior=prior_map('C02',variant)
    controller=HomieWaistLean(model);rng=np.random.default_rng(seed)
    initial=np.asarray(prior['prior_start_pose_xy_yaw'])+rng.normal(0.,prior['initial_pose_std'])
    controller.reset(data,base_position=(*initial[:2],.8),yaw=initial[2])
    sensors=RobotLocalSensors(model,seed=1000+seed);odom=StanceOdometry(sensors,initial_ground_height=0.,flat_support_height_constraint=True)
    pose_filter=TactilePoseFilter(prior,prior['prior_start_pose_xy_yaw'],prior['initial_pose_std'],seed=2000+seed)
    nav=WaistDuckNavigator(prior);evaluator=StructuralDuckEvaluator(model,truth)
    save_json(output/'prior_map.json',prior);save_json(output/'evaluator_truth.json',truth);save_json(output/'controller.json',controller.audit())
    save_json(output/'executed_scope.json',{'initial_posture':'upright','final_required_posture':'upright','actual_motion':'Warm-start walking, pelvis-height lowering, physical waist-pitch fold .20rad; overhead touch may increase to qualified .35rad maximum; contact withdrawal/reapproach, full-body clearance estimate, upright recovery.',
              'completion':'Under-duct low checkpoint, whole body beyond far plane and stable foot-only upright recovery; exact XY goal-center is not required.',
              'revision_reason':'Both physical posture controller and completion criterion changed; original low_motion_campaign_v01 C02 remains separate. No causal improvement claim from differing success criteria.'})
    save_json(output/'sensor_contract.json',{'sensor':asdict(sensors.config),'navigation_axis':'body_x','allowed_inputs':'prior map, uncertain own pose, local skin, IMU/encoders, internal robot FK',
              'prohibited_inputs':'camera, exact runtime root pose, counterpart identity, live scene query','support_classifier':'feet_upward_reaction','known_flat_floor':True,'sampling_hz':50})
    snapshot=output/'source_snapshot';snapshot.mkdir()
    for src in Path(__file__).parents[1].rglob('*.py'):
        dst=snapshot/src.relative_to(Path(__file__).parents[1]);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    mujoco.mj_saveModel(model,str(output/'model.mjb'),None);model_hash=hashlib.sha256((output/'model.mjb').read_bytes()).hexdigest()
    cache=Path(study_root or DEFAULT_STUDY)/'compiled_models';cache.mkdir(parents=True,exist_ok=True);cached=cache/(model_hash+'.mjb')
    if cached.exists():(output/'model.mjb').unlink()
    else:(output/'model.mjb').replace(cached)
    os.link(cached,output/'model.mjb')
    times=[];qpos=[];qvel=[];steps=[];controls=[];forces=[];beliefs=[];commands=[];observations=[];action=None;reason=None;success=False
    with gzip.open(output/'native_contacts.jsonl.gz','wt',encoding='utf-8') as native_log,gzip.open(output/'sensor_surface_contacts.jsonl.gz','wt',encoding='utf-8') as surface_log,gzip.open(output/'permitted_inputs.jsonl.gz','wt',encoding='utf-8') as input_log,gzip.open(output/'navigation.jsonl.gz','wt',encoding='utf-8') as nav_log,gzip.open(output/'evaluator.jsonl.gz','wt',encoding='utf-8') as eval_log:
        for step in range(round(duration/controller.dt)):
            if step%round(.02/controller.dt)==0:
                controller.apply_control(data);mujoco.mj_forward(model,data)
                proprio=sensors.proprioception(data);native,surfaces,local=sensors.read_contacts(data,step);inc=odom.update(data.time,proprio,local)
                if inc['dt_s']>0:pose_filter.predict(inc['delta_body_xy_m'],inc['delta_yaw_rad'],inc['dt_s'],translation_std_m=inc['translation_std_m'],yaw_std_rad=inc['yaw_std_rad'])
                pose_filter.update_contacts(data.time,sensors.public_contacts(local),base_height_m=inc['base_height_estimate_m'],height_std_m=inc['height_std_m']);belief=pose_filter.estimate()
                angle=belief['mean_xy_yaw'][2]
                offset,_=robot_projection_bounds(model,sensors.shadow,np.array([np.cos(angle),-np.sin(angle),0.]))
                action=nav.update(data.time,belief,local,body_rear_offset_x_m=offset)
                controller.set_command(action['command_body_velocity'],height=action['height_m'],arm_targets=action['arm_targets'],waist_lean_rad=action['waist_lean_rad'])
                reason,success,actual=evaluator.observe(data,belief,surfaces)
                if reason is None and nav.requested_stop_reason:reason=nav.requested_stop_reason
                line(native_log,{'step':step,'time_s':float(data.time),'contacts':native})
                for row in surfaces:
                    contact=native[row['contact_index']];other=contact[2] if contact[1]==row['geom_id'] else contact[1]
                    row['counterpart_geom_name']=model.geom(other).name;row['counterpart_role']='flat_ground' if model.geom(other).type==mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle';line(surface_log,row)
                line(input_log,{'time_s':float(data.time),'step':step,'proprioception':proprio,'local_skin':local,'derived_odometry':inc,'derived_body_rear_offset_x_m':offset})
                line(nav_log,{'time_s':float(data.time),'step':step,'belief':belief,'action':action,'independent_contacts_fused':pose_filter.used_contacts})
                line(eval_log,{'time_s':float(data.time),'step':step,'actual_pose_xy_yaw':actual,'task_result':reason,'whole_body_rear_x_m':evaluator.minimum_rear_x})
                times.append(float(data.time));qpos.append(data.qpos.copy());qvel.append(data.qvel.copy());steps.append(step);controls.append(data.ctrl.copy());forces.append(data.actuator_force.copy());beliefs.append(belief['mean_xy_yaw']);commands.append(action['command_body_velocity']);observations.append(controller.last_observation.copy())
                if reason is not None:break
            controller.step(data)
        if times and data.time<=times[-1]:controller.step(data)
        times.append(float(data.time));qpos.append(data.qpos.copy());qvel.append(data.qvel.copy());steps.append(controller.counter)
    np.savez_compressed(output/'trajectory.npz',time_s=times,qpos=qpos,qvel=qvel,physics_step=steps,actuator_control=controls,actuator_force=forces,belief_mean_xy_yaw=beliefs,command_body_velocity=commands,policy_observation=observations)
    save_json(output/'final_belief.json',pose_filter.snapshot());save_json(output/'navigation_events.json',nav.events)
    metrics={'schema':'restart_prior_map_tactile_trial_v1','run_id':output.name,'family_id':'C02','group_id':'C02','variant':variant,'trial_id':seed,'seed':seed,'cohort':cohort,'strategy':'active_touch','completed':success,'success':success,'termination_reason':reason or 'time_limit','duration_s':float(data.time),'simulated_duration_s':float(data.time),'sampled_frames':len(times)-1,'physics_dt_s':controller.dt,'control_dt_s':.02,'contact_sampling_dt_s':.02,'model_sha256':model_hash,'tactile_enabled':True,'independent_contacts_fused':pose_filter.used_contacts,'body_contact_recoveries':nav.contact_recoveries,'active_probes_selected':0,'last_navigation_phase':action['phase'],'whole_body_skin':True,'camera_to_controller':False,'runtime_world_pose_to_navigation':False,'odometry':'imperfect stance/contact FK and gyro, no true root delta','arms':'raised active guarded hands, independent arm PD','external_wrenches_applied':bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),'runtime_root_state_assignment':False,'initial_posture':'upright','executed_motion':'crouched bipedal walking with tactile-adapted waist fold','task_scope':'Duck through obstruction, clear it with entire body, recover upright on feet; exact goal center not required','initial_actual_pose_evaluator_only':initial.tolist(),'support_classifier':'feet_upward_reaction','wallclock_s':time.perf_counter()-started,**evaluator.summary()}
    if frozen:metrics.update({'protocol_sha256':hashlib.sha256(Path(protocol).read_bytes()).hexdigest(),'protocol_source_hashes':frozen['source_hashes']})
    save_json(output/'metrics.json',metrics);audit_run(output)
    print(json.dumps(metrics,separators=(',',':')),flush=True);return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--variant',type=int,default=1);p.add_argument('--seed',type=int,default=1);p.add_argument('--duration',type=float,default=40.);a=p.parse_args();execute(a.output,variant=a.variant,seed=a.seed,duration=a.duration)
