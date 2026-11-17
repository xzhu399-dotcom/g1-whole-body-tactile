"""Empty-floor motor qualification of the added physical posture commands.

This fixture has no obstacles and no navigation success claim. Complete physical
trajectories and measured waist response are retained, including failures.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

from .low_scenes import build_low_tree
from .low_controllers import BodyAwareCrawlController, body_guard_targets
from tactile_study.restart.controllers.homie_waist_lean import HomieWaistLean
from tactile_study.restart.controllers.duet import gravity
from tactile_study.restart.sensors import RobotLocalSensors
from tactile_study.restart.run import save_json


def qualify(output, family='C01', duration=22., guard='compact_b'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tree = build_low_tree(family, 1)
    world = tree.find('worldbody')
    for geom in list(world.findall('geom')):
        if geom.get('name', '').startswith('scene__'):
            world.remove(geom)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    data = mujoco.MjData(model)
    crawl = family != 'C02'
    ctl = BodyAwareCrawlController(model, transfer=True, control_dt=.008) if crawl else HomieWaistLean(model)
    if crawl:
        ctl.reset(data, pose='crawl', base_position=(0., 0., .25))
    else:
        ctl.reset(data, base_position=(0., 0., .8))
    sensor = RobotLocalSensors(model, navigation_axis='body_z' if crawl else 'body_x')
    waist = model.jnt_qposadr[model.joint('waist_pitch_joint').id]
    rows, times, qs, vs = [], [], [], []
    reason = None
    for k in range(round(duration/ctl.dt)):
        t = float(data.time)
        if crawl:
            desired = 0. if t < 3. else -.12 if t < 9. else .08 if t < 15. else -.04
            ctl.set_command((.42 if t >= 2. else 0., 0., 0.))
            ctl.set_posture(tuck=1. if t >= 5. else 0.)
            ctl.set_torso_pitch(desired)
        else:
            desired = .20 if 7. <= t < 11. else .35 if 11. <= t < 17. else 0.
            ctl.set_command((.32 if t >= 5. else 0., 0., 0.),
                            height=.45 if 5.5 <= t < 17. else .73,
                            waist_lean_rad=desired, arm_targets=body_guard_targets(t, guard))
        if k % 10 == 0:
            ctl.apply_control(data)
            mujoco.mj_forward(model, data)
            sensor.proprioception(data)
            _, surfaces, _ = sensor.read_contacts(data, k)
            q = data.qpos[3:7]
            tilt = float(np.arccos(np.clip(1.-2.*(q[1]**2+q[2]**2), -1., 1.)))
            rows.append({'time_s': t, 'waist_target_rad': desired, 'waist_actual_rad': float(data.qpos[waist]),
                         'pelvis_z_m': float(data.qpos[2]), 'prone_gravity_x': float(gravity(q)[0]),
                         'upright_tilt_rad': tilt, 'contacts': surfaces})
            times.append(t); qs.append(data.qpos.copy()); vs.append(data.qvel.copy())
            if t >= 3. and (not np.isfinite(data.qpos).all() or data.qpos[2] < (.10 if crawl else .25)
                           or (gravity(q)[0] < .5 if crawl else tilt > np.deg2rad(60.))):
                reason = 'motor_qualification_fall_or_collapse'
                break
        ctl.step(data)
    mujoco.mj_saveModel(model, str(output/'model.mjb'), None)
    np.savez_compressed(output/'trajectory.npz', time_s=times, qpos=qs, qvel=vs)
    save_json(output/'sampled_motor_response.json', rows)
    source = output/'source_snapshot'; source.mkdir()
    for name in ('low_controllers.py', 'low_qualify.py'):
        shutil.copy2(Path(__file__).with_name(name), source/name)
    observed = {}
    for label, start, stop in (('lift' if crawl else 'moderate_fold', 7., 9.),
                               ('lower' if crawl else 'deeper_fold', 13., 15.),
                               ('recovery', 20., 22.)):
        window = [r for r in rows if start <= r['time_s'] < stop]
        observed[label] = {'samples': len(window),
                           'mean_actual_waist_rad': float(np.mean([r['waist_actual_rad'] for r in window])) if window else None,
                           'mean_pelvis_height_m': float(np.mean([r['pelvis_z_m'] for r in window])) if window else None}
    displacement = float(np.asarray(qs)[-1, 0]-np.asarray(qs)[0, 0])
    posture = bool(gravity(data.qpos[3:7])[0] > .7) if crawl else bool(data.qpos[2] > .65)
    passed = reason is None and displacement > 1. and posture
    report = {'status': 'passed' if passed else 'failed', 'scope': 'Empty-floor motor qualification only; not a tactile-navigation trial',
              'family': family, 'guard_profile': guard, 'duration_s': float(data.time), 'forward_displacement_m': displacement,
              'termination_reason': reason, 'measured_posture_response': observed,
              'external_base_wrenches_applied': bool(np.any(data.xfrc_applied) or np.any(data.qfrc_applied)),
              'runtime_root_state_assignment': False, 'controller': ctl.audit()}
    save_json(output/'report.json', report)
    print(json.dumps({key:value for key,value in report.items() if key != 'controller'}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--family', choices=['C01', 'C02'], default='C01')
    parser.add_argument('--duration', type=float, default=22.)
    parser.add_argument('--guard', default='compact_b')
    args = parser.parse_args()
    qualify(args.output, args.family, args.duration, args.guard)
