"""Privileged lane-following motor checks, excluded from tactile study results.

This deliberately reads actual pose. It cannot establish navigation efficacy;
it only asks whether the fixed motor skill can traverse a supplied clear lane.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import mujoco
import numpy as np
from .low_scenes import build_low_scene
from .low_run import CrawlPassageEvaluator, source_hashes
from .low_controllers import BodyAwareCrawlController
from tactile_study.restart.controllers.low_tasks import horizontal_heading
from tactile_study.restart.navigation import wrap
from tactile_study.restart.sensors import RobotLocalSensors
from tactile_study.restart.run import save_json


def qualify(args):
    root, family, variant, lane_y = args
    output = Path(root)/f'{family}-V{variant:02d}-lane{lane_y:+.2f}'
    output.mkdir(parents=True, exist_ok=False)
    model, data, truth = build_low_scene(family, variant)
    ctl = BodyAwareCrawlController(model, transfer=True, control_dt=.008)
    initial = np.random.default_rng(1002).normal(0., [.1, .1, .1])
    ctl.reset(data, pose='crawl', base_position=(*initial[:2], .25), yaw=initial[2])
    sensors = RobotLocalSensors(model, seed=2002, navigation_axis='body_z')
    evaluator = CrawlPassageEvaluator(model, truth, family)
    times, qs, vs, commands, contacts = [], [], [], [], []
    reason, success = None, False
    for step in range(round(45./ctl.dt)):
        t = float(data.time)
        actual = [*data.qpos[:2], horizontal_heading(data, True)]
        # The lane target is privileged and used only by this qualification.
        target = [data.qpos[0]+.5, lane_y]
        angle = np.arctan2(target[1]-actual[1], .5)
        error = wrap(angle-actual[2])
        command = [(.42 if abs(error)<.65 else 0.) if t>=2. else 0., 0.,
                   float(np.clip(1.5*error, -.35, .35)) if t>=2. else 0.]
        ctl.set_command(command)
        ctl.set_posture(tuck=1. if t>=2. else 0.)
        ctl.set_torso_pitch(-.12 if t>=2. else 0.)
        if step % 10 == 0:
            ctl.apply_control(data); mujoco.mj_forward(model, data)
            sensors.proprioception(data)
            _, rows, _ = sensors.read_contacts(data, step)
            reason, success, _ = evaluator.observe(data, {'mean_xy_yaw':actual}, rows)
            times.append(t); qs.append(data.qpos.copy()); vs.append(data.qvel.copy())
            commands.append(command); contacts.extend(rows)
            if reason:
                break
        ctl.step(data)
    mujoco.mj_saveModel(model, str(output/'model.mjb'), None)
    np.savez_compressed(output/'trajectory.npz', time_s=times, qpos=qs, qvel=vs,
                        command_body_velocity=commands)
    save_json(output/'sampled_contacts.json', contacts)
    save_json(output/'evaluator_truth.json', truth)
    report = {'status':'passed' if success else 'failed', 'family':family,
              'variant':variant, 'known_lane_y_m':lane_y, 'seed':1002,
              'scope':'Privileged motor feasibility only, never tactile-navigation performance',
              'runtime_world_pose_to_qualification_supervisor':True,
              'duration_s':float(data.time), 'termination_reason':reason or 'time_limit',
              'actual_final_xy':data.qpos[:2].tolist(), 'source_hashes':source_hashes(),
              'geometry_revision':truth['geometry_revision'], 'controller':ctl.audit(),
              **evaluator.summary()}
    save_json(output/'report.json', report)
    print(json.dumps({k:report[k] for k in ('family','variant','known_lane_y_m','status','duration_s','termination_reason')}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',required=True)
    args=p.parse_args()
    tasks=[(args.output,family,variant,lane) for family in ('C01','C03')
           for variant in (1,5,9) for lane in (-.45,.45)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(qualify,tasks))
    save_json(Path(args.output)/'summary.json', {'scope':'Oracle motor checks; excluded from study',
              'reports':rows, 'each_scene_has_verified_lane':all(any(r['status']=='passed' for r in rows
                if r['family']==family and r['variant']==variant) for family in ('C01','C03') for variant in (1,5,9))})
