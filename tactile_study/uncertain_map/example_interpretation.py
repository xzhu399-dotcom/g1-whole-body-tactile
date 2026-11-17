"""Keep recorded controller commands distinct from observed example motion."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def interpret_example(run, family):
    run = Path(run)
    names = ['navigation.jsonl.gz', 'trajectory.npz', 'navigation_events.json']
    result = {'source_run': str(run), 'family_id': family, 'analysis_source_sha256': _SOURCE_SHA256,
              'source_sha256': {name: hashlib.sha256((run/name).read_bytes()).hexdigest()
                                for name in names if (run/name).is_file()},
              'evaluator_only_motion_check': True,
              'used_as_controller_input_or_learned_map': False,
              'notes': ['Recorded phase labels describe controller states and commands; they do not by themselves establish the corresponding physical movement.']}
    if family != 'C02': return result
    with gzip.open(run/'navigation.jsonl.gz', 'rt', encoding='utf-8') as stream:
        navigation = [json.loads(line) for line in stream]
    actions = [row['action'] for row in navigation]
    targets = [action['estimated_local_route_target_y_m'] for action in actions]
    target_range = [float(min(targets)), float(max(targets))]
    result['candidate_lateral_target_range_m'] = target_range
    events = json.loads((run/'navigation_events.json').read_text(encoding='utf-8'))
    result['fold_target_changes'] = []
    for event in events:
        if event.get('kind') != 'overhead_touch_increases_waist_fold': continue
        index = int(np.searchsorted([row['time_s'] for row in navigation], event['time_s']))
        before = actions[max(index-1, 0)]['waist_lean_rad']
        after = event['requested_waist_fold_rad']
        result['fold_target_changes'].append({'time_s': event['time_s'], 'before_rad': before, 'after_rad': after})
        result['notes'].append(f"At {event['time_s']:.2f} s, overhead touch increases the waist-fold target from {before:.2f} to {after:.2f} rad.")
    if abs(target_range[1]-target_range[0]) < 1e-9:
        demonstration = ('a touch-conditioned posture response' if result['fold_target_changes'] else 'a fixed-target passage')
        result['notes'].append(f'This selected example keeps one lateral target throughout; it illustrates {demonstration}, not a demonstrated route-choice decision.')
    with np.load(run/'trajectory.npz', allow_pickle=False) as trajectory:
        times, qpos = trajectory['time_s'], trajectory['qpos']
        if len(times) != len(navigation)+1 or not np.allclose(times[:-1], [row['time_s'] for row in navigation], atol=1e-8, rtol=0):
            raise ValueError('Example commands and physical trajectory do not align')
        negative = [i for i, action in enumerate(actions) if action['command_body_velocity'][0] < 0]
        blocks = []
        for index in negative:
            if not blocks or index > blocks[-1][-1]+1: blocks.append([index])
            else: blocks[-1].append(index)
        intervals = []
        for block in blocks:
            start, stop = block[0], block[-1]+1
            w, x, y, z = qpos[start, 3:7]
            yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            delta = qpos[stop, :2]-qpos[start, :2]
            intervals.append({'start_s': float(times[start]), 'end_s': float(times[stop]),
                              'command_interval_duration_s': float(times[stop]-times[start]),
                              'world_root_delta_xy_m': delta.tolist(),
                              'net_displacement_along_initial_body_forward_m': float(delta@np.array([np.cos(yaw), np.sin(yaw)])),
                              'phase_names': sorted({actions[i]['phase'] for i in block})})
        result['negative_forward_command_intervals'] = intervals
        result['backward_displacement_tolerance_m'] = .001
    if intervals:
        for interval in intervals[:3]:
            result['notes'].append(f"During a {interval['command_interval_duration_s']:.2f} s negative-command interval, the observed net root displacement along its initial body-forward direction is {interval['net_displacement_along_initial_body_forward_m']:+.3f} m (positive is continued advance).")
        retreats = sum(row['net_displacement_along_initial_body_forward_m'] < -.001 for row in intervals)
        if not retreats:
            result['notes'].append('Negative forward commands occur, but none of those intervals shows more than 1 mm net backward root displacement. This example does not demonstrate physical withdrawal.')
        else:
            result['notes'].append(f'{retreats} of {len(intervals)} negative-command intervals shows net backward displacement along the body heading at its start; command labels alone do not establish retreat.')
    return result
