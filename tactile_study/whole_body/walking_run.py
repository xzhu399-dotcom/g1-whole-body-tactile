"""Physical paired walking trials under a shared coarse scene prior."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip,hashlib,json,os,shutil,time
from pathlib import Path
import mujoco
import numpy as np
from ..restart.run import save_json,line,audit_run,Evaluator
from ..restart.sensors import RobotLocalSensors,StanceOdometry
from ..restart.controllers import DuetController
from .walking_prior import public_prior,prior_sha256
from .common import prepare_skin, support_skin, filter_skin, NavigationUncertainty, STRATEGIES
from .walking_scenes import build_walking_scene
from .walking import WalkingNavigator
from ..uncertain_map.walking_belief import WalkingBelief
DEFAULT_STUDY=Path(__file__).resolve().parents[2]/'study/tactile_navigation_whole_body'

SOURCE_FILES=['whole_body/walking_run.py','whole_body/walking.py','whole_body/walking_scenes.py','whole_body/walking_prior.py','whole_body/common.py',
    'uncertain_map/coarse_prior.py','uncertain_map/low_prior.py','uncertain_map/walking.py','uncertain_map/walking_belief.py','uncertain_map/walking_scenes.py',
    'restart/run.py','restart/scenes.py','restart/sensors.py','restart/localization.py','restart/navigation.py','restart/controllers/duet.py','restart/controllers/qualification.py','sim.py']

class WalkingEvaluator(Evaluator):
    def observe(self,data,belief,surfaces):
        reason,success,actual=super().observe(data,belief,surfaces)
        if reason=='fall' or self.truth['family_id']!='W02':
            return reason,success,actual
        goal=self.truth['goal'];normal=np.asarray(goal['outward_normal_xy']);plane=np.asarray(goal['plane_point_xy'])
        ids=[i for i in range(self.model.ngeom) if self.model.geom_bodyid[i]>0 and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])]
        clear=min(float((data.geom_xpos[i,:2]-plane)@normal-self.model.geom_rbound[i]) for i in ids)>.02
        return ('whole_body_room_exit' if clear else None),bool(clear),actual

def execute(output,*,family='W01',variant=1,seed=1,duration=60.,cohort='development',strategy='whole_body',study_root=None,uncertainty_profile='nominal'):
    if strategy not in STRATEGIES:
        raise ValueError('Unknown strategy')
    if family not in ('W01','W02','W04'):
        raise ValueError('Only compact-arm walking families are qualified by this runner; stairs/crawl need their own controllers/evaluator.')
    output=Path(output).resolve();study_root=Path(study_root or DEFAULT_STUDY).resolve()
    if output.exists():raise FileExistsError(f'Preserve existing execution: {output}')
    output.mkdir(parents=True);started=time.perf_counter()
    model,data,truth=build_walking_scene(family,variant);prior=public_prior(family)
    ctl=DuetController(model,transfer=True)
    rng=np.random.default_rng(seed)
    actual_initial=np.array(prior['prior_start_pose_xy_yaw'])+rng.normal(0,prior['initial_pose_std'])
    ctl.reset(data,base_position=(*actual_initial[:2],.8),yaw=actual_initial[2])
    sensors=RobotLocalSensors(model,seed=seed+1000);odom=StanceOdometry(sensors,initial_ground_height=prior['ground_height_m'])
    pose_filter=WalkingBelief(prior,seed=seed+2000)
    navigator=WalkingNavigator(prior,family);evaluator=WalkingEvaluator(model,truth)
    uncertainty=NavigationUncertainty(seed+3000,profile=uncertainty_profile)
    save_json(output/'prior_map.json',prior);save_json(output/'evaluator_truth.json',truth)
    save_json(output/'sensor_contract.json',{'sensor':asdict(sensors.config),'pose_filter':asdict(pose_filter.filter.config),
        'allowed_inputs':'public prior, uncertain initial pose distribution, body-local skin, IMU gravity/gyro, joint encoders',
        'prohibited_inputs':'runtime root position/yaw, camera images/depth, opponent geometry identity, true root displacement',
        'navigation_uncertainty':uncertainty.contract(),'skin_strategy':strategy, 'control_scope':'Distal control keeps hand/wrist/foot/ankle environment skin; common eligible stance odometry and low-level IMU remain',
        'contact_sampling_hz':50.,'physics_hz':1/ctl.dt,'initial_actual_pose_visible_to_navigator':False})
    save_json(output/'controller.json',ctl.audit())
    protocol_files=SOURCE_FILES
    source_root=Path(__file__).parents[1]
    protocol_hashes={name:hashlib.sha256((source_root/name).read_bytes()).hexdigest() for name in protocol_files}
    protocol_hashes['policy']=ctl.audit()['policy_sha256']
    protocol_digest=hashlib.sha256(json.dumps({'sources':protocol_hashes,'uncertainty_profile':uncertainty_profile},sort_keys=True).encode()).hexdigest()
    save_json(output/'protocol_source_hashes.json',protocol_hashes)
    snapshot=output/'source_snapshot';snapshot.mkdir()
    for name in protocol_files:
        source=source_root/name;dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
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
                local=prepare_skin(local,sensors=sensors)
                increment=odom.update(float(data.time),proprio,support_skin(local))
                increment=uncertainty.apply_increment(float(data.time),increment)
                if increment['dt_s']>0:
                    pose_filter.predict(increment['delta_body_xy_m'],increment['delta_yaw_rad'],increment['dt_s'],
                        translation_std_m=increment['translation_std_m'],yaw_std_rad=increment['yaw_std_rad'])
                navigation_skin=filter_skin(local,strategy)
                pose_filter.update_contacts(float(data.time),sensors.public_contacts(navigation_skin),base_height_m=increment['base_height_estimate_m'],height_std_m=increment['height_std_m'])
                belief=pose_filter.estimate()
                action=navigator.update(data.time,belief,navigation_skin,fused_contact_count=pose_filter.used_contacts)
                ctl.set_command(action['command_body_velocity'],height=action['height_m'],arm_targets=action['arm_targets'])
                result,success,actual=evaluator.observe(data,belief,surface)
                line(native_log,{'step':k,'time_s':float(data.time),'contacts':native})
                for row in surface:
                    c=native[row['contact_index']];other=c[2] if c[1]==row['geom_id'] else c[1]
                    row['counterpart_geom_name']=model.geom(other).name
                    row['counterpart_role']='support' if model.geom(other).name.startswith('scene__support__') else 'flat_ground' if model.geom(other).type==mujoco.mjtGeom.mjGEOM_PLANE else 'obstacle'
                    line(skin_log,row)
                line(inputs_log,{'time_s':float(data.time),'step':k,'proprioception':proprio,'local_skin':navigation_skin,'derived_odometry':increment,'environment_skin_available':True,'skin_strategy':strategy,'uncertainty_profile':uncertainty_profile,'navigation_uncertainty_profile':uncertainty_profile,'support_odometry_skin_only':support_skin(local),'support_odometry_shared_between_conditions':True})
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
    save_json(output/'learned_local_geometry.json',navigator.map.snapshot())
    metrics={'schema':'restart_prior_map_tactile_trial_v1','run_id':output.name,'family_id':family,'group_id':family,
        'variant':variant,'trial_id':seed,'seed':seed,'cohort':cohort,'strategy':strategy,'uncertainty_profile':uncertainty_profile,'navigation_uncertainty_profile':uncertainty_profile,'geometry_revision':truth['geometry_revision'],'success':success,'completed':success,
        'termination_reason':result or 'time_limit','simulated_duration_s':float(data.time),'duration_s':float(data.time),
        'sampled_frames':len(times)-1,'physics_dt_s':ctl.dt,'control_dt_s':.02,'contact_sampling_dt_s':.02,
        'start_prior':prior['prior_start_pose_xy_yaw'],'actual_initial_pose_evaluator_only':actual_initial.tolist(),
        'model_sha256':digest,'protocol_sha256':protocol_digest,'protocol_source_hashes':protocol_hashes,'tactile_enabled':True,
        'tactile_localization_enabled':True,'reactive_tactile_control_enabled':True,
        'control_comparison':'Distal-only masks broader body environment skin before pose, local geometry, route and recovery. Both retain common eligible stance odometry and the same gait/probe logic.',
        'independent_contacts_fused':pose_filter.used_contacts,
        'body_contact_recoveries':navigator.contact_recoveries,'active_probes_selected':navigator.probe_count,'body_probes_started':navigator.body_probe_count,'body_probe_contact_terminations':navigator.body_probe_contacts,
        'last_navigation_phase':last_command['phase'],'whole_body_skin':True,'camera_to_controller':False,
        'runtime_world_pose_to_navigation':False,'odometry':'imperfect stance FK + gyro; never simulator root delta',
        'arms':'Same compact arms in both masks; bounded body side/yaw probes terminate on available contact cues',
        'public_prior_sha256':prior_sha256(prior),'pairing_protocol_id':protocol_digest,'duration_budget_s':duration,
        'information_budget':'shared family-level coarse map, no hidden variant or metric route',
        'support_classifier':'Common odometry: upward hand/wrist/forearm/foot/ankle reactions; navigation brace eligibility uses local part and relative height. Raw native support tags retained separately.',
        'executed_motion':'compact-arm walking with bounded whole-body side/yaw probes and contact-conditioned route/release',
        'task_scope':'Same physical goals for both masks; varied-height bumper/panel/shelf fixtures; all failed and zero-contact attempts retained',
        'tactile_triggered_decisions':sum(bool(event.get('tactile_triggered')) for event in navigator.events),
        'learned_boundary_cells':len(navigator.map.cells),
        'external_wrenches_applied':bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),
        'runtime_root_state_assignment':False,'wallclock_s':time.perf_counter()-started,**evaluator.summary()}
    save_json(output/'metrics.json',metrics)
    audit_run(output)
    print(json.dumps(metrics,separators=(',',':')),flush=True)
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--family',choices=['W01','W02','W04'],default='W01');p.add_argument('--variant',type=int,default=1)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--duration',type=float,default=90.)
    p.add_argument('--cohort',default='development',choices=['development','measured','control'])
    p.add_argument('--strategy',default='whole_body',choices=list(STRATEGIES));p.add_argument('--uncertainty-profile',default='nominal',choices=['nominal','drift'])
    a=p.parse_args();execute(a.output,family=a.family,variant=a.variant,seed=a.seed,duration=a.duration,cohort=a.cohort,strategy=a.strategy,uncertainty_profile=a.uncertainty_profile)
