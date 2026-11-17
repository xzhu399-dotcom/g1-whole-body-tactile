"""Offline physical motion check for commanded probes, using recorded trajectories.

This observer never feeds exact states back to navigation. It distinguishes a
requested side sweep from its measured displacement, and retains inconclusive
and interrupted probes.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ..restart.navigation import rotate, wrap
from ..restart.run import save_json


def audit(run):
    run=Path(run)
    events=json.loads((run/'navigation_events.json').read_text())
    metrics=json.loads((run/'metrics.json').read_text())
    with np.load(run/'trajectory.npz',allow_pickle=False) as f:
        times=f['time_s'].copy(); qpos=f['qpos'].copy()
    def state(t):
        i=int(np.argmin(abs(times-t)));q=qpos[i];w,x,y,z=q[3:7]
        return q[:2],float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    records=[]; start=None
    for event in events:
        if event['kind']=='bounded_body_side_probe_started':start=event
        elif start is not None and event['kind'] in ('bounded_body_probe_contact_termination','bounded_body_probe_budget_termination'):
            origin,heading=state(start['time_s']);position,yaw=state(event['time_s'])
            delta=rotate(position-origin,-heading)
            records.append({'start_s':start['time_s'],'end_s':event['time_s'],'termination':event['kind'],
                'actual_forward_m':float(delta[0]),'actual_lateral_m':float(delta[1]),'actual_yaw_change_rad':wrap(yaw-heading),
                'estimated_lateral_m':event.get('estimated_lateral_travel_m'),'navigation_claimed_completed_sweep':event.get('measured_sweep_completed'),
                'body_part':event.get('body_part'),'anatomical_region':event.get('anatomical_region')})
            start=None
    result={'schema':'whole_body_probe_physical_motion_audit_v1','run':run.name,'status':'completed',
        'scope':'Offline measured movement, not navigation input; no requirement for contact or probe completion to establish physical task success',
        'strategy':metrics['strategy'],'uncertainty_profile':metrics['uncertainty_profile'],
        'completed_or_contact_terminated_probes':len(records),'unfinished_probe_at_trial_end':start is not None,
        'probes':records,'physical_task_success':metrics['success']}
    save_json(run/'physical_probe_motion_audit.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);a=p.parse_args()
    rows=[audit(p.parent) for p in sorted(a.campaign.glob('*/metrics.json'))]
    save_json(a.campaign/'physical_probe_motion_audit.json',{'status':'completed','runs':rows})
    print(json.dumps({'runs':len(rows),'probes':sum(r['completed_or_contact_terminated_probes'] for r in rows)}))
