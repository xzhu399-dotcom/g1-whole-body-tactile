"""Frozen development qualification protocol; these runs are not study trials."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import mujoco
from .duet import DuetController, build_duet_source_model, gravity

PROTOCOL={"revision":"restart_controller_qualification_v3_task_posture",
          "duration_s":20.,"settle_s":2.,"arms_ramp_s":3.,
          "fall_rule":"pelvis < 0.20m or tilt > 60deg; walking pelvis must remain >0.45m",
          "straight_pass":"complete; displacement >=1.0m after settle; max tilt <30deg",
          "turn_pass":"complete; signed yaw change 65 to 115deg; max tilt <30deg",
          "squat_pass":"complete; final pelvis 0.25 to 0.45m; max tilt <30deg",
          "low_walk_pass":"complete; displacement >=1m; |roll|<20deg, |pitch|<45deg; pelvis>=.35m; no hand/knee/head/torso floor support >20N. Forward lean is an intended crouch posture.",
          "low_walk_warmup_s":.5,
          "source":"23-DOF upstream robot; named-joint transfer explicitly separate",
          "inputs":"joint encoders, body IMU, clock, prescribed body velocity/height/arm targets",
          "no_inputs":"global position, camera, map, simulator obstacle state",
          "cohort":"controller_development_not_measured_task_data"}


def arms_for_time(t, mode="forward", extension=1.):
    """Smooth active guard sweep in joint space, not a fixed-arm walking label."""
    a=float(np.clip((t-2)/3,0,1))*extension
    targets={}
    for side,sign in (("left",1),("right",-1)):
        lateral = mode == side
        sweep=np.sin(2*np.pi*(t-5)/4) if t>5 else 0
        goal={"shoulder_pitch":-.65+.12*sweep,
              "shoulder_roll":sign*(.90 if lateral else .28),
              "shoulder_yaw":sign*.12*sweep,"elbow":.65,"wrist_roll":0.}
        defaults={"shoulder_pitch":.35,"shoulder_roll":sign*.18,"shoulder_yaw":0,"elbow":.87,"wrist_roll":0}
        for part,value in goal.items(): targets[f"{side}_{part}_joint"]=defaults[part]+a*(value-defaults[part])
    return targets


def qualify(output:Path, *,model_kind="source",case="straight",controller_kind="duet",duration=20.,speed=.16,low_height=.45,warm_walk=False):
    if output.exists(): raise FileExistsError(f"Fresh qualification directory required: {output}")
    output.mkdir(parents=True)
    if model_kind=="source":
        model=build_duet_source_model();data=mujoco.MjData(model)
    else:
        from tactile_study.sim import build_model
        model,data=build_model(collision_mode="native")
    if controller_kind=="duet":
        ctl=DuetController(model,transfer=model_kind!="source")
    elif controller_kind=="homie":
        from .homie import HomieController
        ctl=HomieController(model)
    else: raise ValueError(controller_kind)
    ctl.reset(data)
    (output/'protocol.json').write_text(json.dumps({**PROTOCOL,'commanded_speed_m_s':speed,'low_height_m':low_height,'warm_walk_before_lowering':warm_walk},indent=2))
    source_dir=output/'source_snapshot';source_dir.mkdir()
    for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,source_dir/f.name)
    mujoco.mj_saveLastXML(str(output/'model.xml'),model)
    times=[];poses=[];vels=[];obs=[];actions=[];commands=[];taus=[];touches=[]
    reason=None;min_h=2.;max_tilt=0.;max_force=0.;z_after=[];integrated_yaw=0.
    for k in range(round(duration/ctl.dt)):
        t=float(data.time)
        command=np.zeros(3);height=.73
        if case=='low_walk' and controller_kind=='homie' and t>=2 and not warm_walk:height=low_height
        if t>=5:
            if case in ('straight','raised_left','raised_right'): command[0]=speed
            elif case=='low_walk':command[0]=speed if controller_kind=='duet' or warm_walk or t>=7 else 0;height=.60 if controller_kind=='duet' else (low_height if not warm_walk or t>=5.5 else .73)
            elif case=='turn_left' and integrated_yaw<np.pi/2:command[2]=.35
            elif case=='turn_right' and integrated_yaw>-np.pi/2:command[2]=-.35
            elif case=='squat':height=.32
        mode=case.removeprefix('raised_') if case.startswith('raised_') else 'forward'
        ctl.set_command(command,height=height,arm_targets=arms_for_time(t,mode))
        # Relative heading estimate from gyro only; evaluator alone reads yaw.
        if t>=5: integrated_yaw+=float(data.qvel[5])*ctl.dt
        ctl.step(data)
        tilt=float(np.arccos(np.clip(-gravity(data.qpos[3:7])[2],-1,1)))
        min_h=min(min_h,float(data.qpos[2]));max_tilt=max(max_tilt,tilt)
        if k%ctl.decimation==0:
            times.append(float(data.time));poses.append(data.qpos.copy());vels.append(data.qvel.copy())
            obs.append(ctl.last_observation.copy());actions.append(ctl.action.copy());commands.append(ctl.command.copy());taus.append(data.ctrl.copy())
            for j in range(data.ncon):
                c=data.contact[j];f=np.zeros(6);mujoco.mj_contactForce(model,data,j,f)
                force=float(np.linalg.norm(f[:3]));max_force=max(max_force,force)
                if force>1:
                    touches.append({'time_s':float(data.time),'geom1':model.geom(c.geom1).name,'geom2':model.geom(c.geom2).name,'position_world_m':c.pos.tolist(),'force_n':force})
            if t>duration-2:z_after.append(float(data.qpos[2]))
        if data.qpos[2]<.2 or tilt>np.pi/3 or (case not in ('squat','low_walk') and data.qpos[2]<.45):
            reason='fall_height_or_tilt';break
        if not np.isfinite(data.qpos).all():reason='nonfinite_state';break
    times.append(float(data.time));poses.append(data.qpos.copy());vels.append(data.qvel.copy())
    q=np.asarray(poses);ts=np.asarray(times);yaw=np.unwrap(np.arctan2(2*(q[:,3]*q[:,6]+q[:,4]*q[:,5]),1-2*(q[:,5]**2+q[:,6]**2)))
    i=int(np.argmin(abs(ts-5)));distance=float(np.linalg.norm(q[-1,:2]-q[i,:2]));dyaw=float(np.rad2deg(yaw[-1]-yaw[i]));zfinal=float(np.mean(z_after)) if z_after else float(q[-1,2])
    roll=np.arctan2(2*(q[:,3]*q[:,4]+q[:,5]*q[:,6]),1-2*(q[:,4]**2+q[:,5]**2))
    pitch=np.arcsin(np.clip(2*(q[:,3]*q[:,5]-q[:,6]*q[:,4]),-1,1))
    max_roll=float(np.rad2deg(np.max(np.abs(roll))));max_pitch=float(np.rad2deg(np.max(np.abs(pitch))))
    nonfoot_floor=[r for r in touches if r['force_n']>20 and any('floor' in r[k] for k in ('geom1','geom2')) and any(any(part in r[k] for part in ('hand','wrist','elbow','knee','head','torso')) for k in ('geom1','geom2'))]
    passed=reason is None and max_tilt<np.pi/6
    if case=='low_walk':passed=reason is None and max_roll<20 and max_pitch<45 and min_h>=.35 and not nonfoot_floor
    if case.startswith('turn'): passed=passed and 65<=dyaw*(1 if case=='turn_left' else -1)<=115
    elif case=='squat':passed=passed and .25<=zfinal<=.45
    else:passed=passed and distance>=1
    report={'status':'passed' if passed else 'failed','model_kind':model_kind,'case':case,'controller_kind':controller_kind,'qualification_only':True,'measured_task_attempts':0,'executed_duration_s':float(data.time),'termination_reason':reason,'distance_after_5s_m':distance,'yaw_change_after_5s_deg':dyaw,'minimum_pelvis_height_m':min_h,'final_pelvis_height_m':zfinal,'maximum_tilt_deg':float(np.rad2deg(max_tilt)),'maximum_roll_deg':max_roll,'maximum_pitch_deg':max_pitch,'nonfoot_floor_support_samples':len(nonfoot_floor),'maximum_sampled_contact_force_n':max_force,'contacts_sampling_hz':50,'native_contacts_including_floor':len(touches),'external_wrenches_nonzero':bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),'qpos_override_after_reset':False,'audit':ctl.audit()}
    np.savez_compressed(output/'trajectory.npz',time_s=ts,qpos=q,qvel=np.asarray(vels),policy_observation=np.asarray(obs),action=np.asarray(actions),command=np.asarray(commands),torque=np.asarray(taus))
    (output/'contacts.json').write_text(json.dumps(touches,separators=(',',':')))
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='audit'}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--model',choices=['source','menagerie'],default='source');p.add_argument('--case',choices=['straight','raised_left','raised_right','low_walk','turn_left','turn_right','squat'],default='straight');p.add_argument('--controller',choices=['duet','homie'],default='duet');p.add_argument('--duration',type=float,default=20.);p.add_argument('--speed',type=float,default=.16);p.add_argument('--low-height',type=float,default=.45);p.add_argument('--warm-walk',action='store_true')
    a=p.parse_args();qualify(a.output,model_kind=a.model,case=a.case,controller_kind=a.controller,duration=a.duration,speed=a.speed,low_height=a.low_height,warm_walk=a.warm_walk)

if __name__=='__main__':main()
