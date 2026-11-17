"""Floor-only qualification for the compact-arm and bounded body-probe motor primitive."""
from pathlib import Path
import argparse,hashlib,json,math,shutil
import mujoco,numpy as np
from .walking_scenes import build_walking_scene
from .walking import compact_arms
from ..restart.controllers.duet import DuetController,gravity
from ..restart.run import save_json


def qualify(output,case='straight',duration=20.):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    snap=output/'source_snapshot';snap.mkdir()
    for name in ['walking_qualification.py','walking.py']:shutil.copy2(Path(__file__).with_name(name),snap/name)
    model,data,_=build_walking_scene('W01',1)
    for i in range(model.ngeom):
        if model.geom(i).name.startswith('scene__'):
            model.geom_contype[i]=model.geom_conaffinity[i]=0
    ctl=DuetController(model,transfer=True);ctl.reset(data)
    mujoco.mj_saveModel(model,str(output/'model.mjb'),None)
    times=[];poses=[];commands=[];maximum_tilt=0.;reason=None;start=None
    for k in range(round(duration/ctl.dt)):
        t=float(data.time);cmd=np.zeros(3)
        if t>=5.:
            if start is None:start=data.qpos[:2].copy()
            if case=='straight':cmd[0]=.13
            elif case=='body_probe':
                phase=(t-5.)%4.
                cmd=np.array([.055,.09,.10*math.sin(math.pi*phase/1.6)]) if phase<1.6 else np.array([.10,-.04,0.]) if phase<1.95 else np.array([.13,0.,0.])
            elif case=='turn':cmd[2]=.35 if t<11.5 else 0.
            else:raise ValueError(case)
        ctl.set_command(cmd,height=.73,arm_targets=compact_arms(t));ctl.step(data)
        tilt=float(np.arccos(np.clip(-gravity(data.qpos[3:7])[2],-1,1)))
        maximum_tilt=max(maximum_tilt,tilt)
        if k%ctl.decimation==0:
            times.append(float(data.time));poses.append(data.qpos.copy());commands.append(cmd)
        if data.qpos[2]<.45 or tilt>math.pi/3:
            reason='fall';break
    times.append(float(data.time));poses.append(data.qpos.copy())
    distance=float(np.linalg.norm(data.qpos[:2]-start)) if start is not None else 0.
    yaw=math.degrees(math.atan2(2*(data.qpos[3]*data.qpos[6]+data.qpos[4]*data.qpos[5]),1-2*(data.qpos[5]**2+data.qpos[6]**2)))
    completed_motion=(65<=yaw<=115) if case=='turn' else distance>1.
    result={'status':'passed' if reason is None and maximum_tilt<math.pi/6 and completed_motion else'failed','final_yaw_deg':yaw,
        'case':case,'duration_s':float(data.time),'reason':reason,'distance_after_settle_m':distance,
        'maximum_tilt_deg':math.degrees(maximum_tilt),'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('walking.py')]},
        'scope':'Floor-only motor qualification. All scene collision masks disabled before reset; no task or sensor-utility result.',
        'runtime_root_override':False,'external_wrenches':False,'controller':ctl.audit()}
    save_json(output/'report.json',result)
    np.savez_compressed(output/'trajectory.npz',time_s=times,qpos=poses,command_body_velocity=commands)
    print(json.dumps({k:v for k,v in result.items() if k!='controller'}),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--case',default='straight');a=p.parse_args();qualify(a.output,a.case)
