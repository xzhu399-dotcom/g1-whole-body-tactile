"""Show controller-side learned information without loading evaluator geometry."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import textwrap

import numpy as np


_RENDERER_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_learning(run, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    run, folder = Path(run), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # This allowlist intentionally excludes model, trajectory, native contact,
    # evaluator truth, metrics, and the final world-coordinate task score.
    names = ['prior_map.json', 'final_belief.json', 'navigation.jsonl.gz']
    names += [name for name in ('learned_local_geometry.json', 'observed_local_map.json') if (run/name).is_file()]
    sources = {name: _sha(run/name) for name in names}
    fingerprint = {'source_sha256': sources, 'renderer_sha256': _RENDERER_SOURCE_SHA256,
                   'renderer_revision': 2}
    manifest, destination = folder/'learned_information.json', folder/'learned_information.png'
    if manifest.is_file() and destination.is_file():
        old = _read(manifest)
        if old.get('fingerprint') == fingerprint and old.get('image_sha256') == _sha(destination): return old
    prior, belief = _read(run/'prior_map.json'), _read(run/'final_belief.json')
    family = prior['family_id']
    record = {'fingerprint': fingerprint, 'source_run': str(run), 'family': family,
              'true_pose_or_scene_geometry_loaded': False,
              'interpretation': 'Controller estimate from permitted inputs, not a reconstruction accuracy or calibrated confidence claim'}
    if family == 'W03':
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        parameters = [('first_riser', 'first_riser_x_range_m', 'First stair-front coordinate (m)'),
                      ('rise', 'rise_range_m', 'Step rise (m)'),
                      ('tread', 'tread_range_m', 'Tread depth (m)')]
        public = prior['staircase_uncertainty']; learned = belief['geometry']
        for axis, (key, source, label) in zip(axes.flat, parameters):
            lower, upper = public[source]; posterior = learned[key]
            axis.plot([lower, upper], [1, 1], color='#aebec9', linewidth=14, solid_capstyle='butt', label='Shared prior range')
            axis.errorbar(posterior['mean'], 0, xerr=posterior['std'], fmt='o', color='#258d9b', capsize=7,
                          linewidth=3, label='Final mean +/- internal 1 SD')
            span = upper-lower
            axis.set_xlim(lower-span*.12, upper+span*.12)
            axis.set_ylim(-.55, 1.55); axis.set_yticks([0, 1], ['Final belief', 'Prior range'])
            axis.set_xlabel(label); axis.grid(axis='x', alpha=.18)
        axis = axes[1, 1]
        counts = public['step_count_values']; x = np.arange(len(counts))
        probabilities = learned['step_count_probabilities']
        axis.bar(x-.18, [1/len(counts)]*len(counts), .36, color='#aebec9', label='Public possibilities, equal prior mass')
        axis.bar(x+.18, [probabilities.get(str(n), 0.) for n in counts], .36, color='#258d9b', label='Final internal belief')
        axis.set_xticks(x, counts); axis.set_xlabel('Step count'); axis.set_ylabel('Internal probability'); axis.set_ylim(0, 1.05)
        axis.legend(fontsize=8)
        footer = ('Prior versus final approximate stair geometry belief; teal bars show mean +/- internal 1 SD. Foot support geometry and front-face touch condition this estimate. '
                  'Narrow internal spread can still be wrong: uncertainty is not calibrated, and pose/map registration remains ambiguous. '
                  'No actual stair dimensions or true pose are used in this picture. See the separate evaluator comparison for accuracy.')
        record['geometry'] = learned
    else:
        name = 'learned_local_geometry.json' if (run/'learned_local_geometry.json').is_file() else 'observed_local_map.json'
        memory = _read(run/name); cells = memory.get('cells', memory.get('occupied_cells', []))
        points = np.array([cell.get('point_xy_m', cell.get('estimated_xy_m')) for cell in cells], dtype=float).reshape(-1, 2)
        path = []
        with gzip.open(run/'navigation.jsonl.gz', 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line); path.append(row['belief']['mean_xy_yaw'][:2])
        path = np.asarray(path, dtype=float).reshape(-1, 2)
        fig, axis = plt.subplots(figsize=(11.5, 8))
        axis.set_facecolor('#e9edf0')
        if len(path):
            axis.plot(path[:, 0], path[:, 1], color='#6b94ac', linewidth=1.5, label='Estimated navigation path')
            axis.scatter(path[0, 0], path[0, 1], marker='o', color='#237b9a', s=65, label='Start estimate')
            axis.scatter(path[-1, 0], path[-1, 1], marker='x', color='#237b9a', s=85, label='Final estimate')
        if len(points):
            # A limited subset of ellipses avoids hiding the observed patches.
            for i in np.linspace(0, len(cells)-1, min(18, len(cells))).astype(int):
                cell = cells[i]
                covariance = np.asarray(cell.get('pose_covariance_xy', np.eye(2)*cell.get('pose_uncertainty_m', .25)**2))
                values, vectors = np.linalg.eigh(covariance)
                angle = np.rad2deg(np.arctan2(vectors[1, 1], vectors[0, 1]))
                axis.add_patch(Ellipse(points[i], 2*np.sqrt(max(values[1], 0)), 2*np.sqrt(max(values[0], 0)),
                                       angle=angle, fill=False, color='#b7a56c', alpha=.35, linewidth=1))
            axis.scatter(points[:, 0], points[:, 1], c='#dba72d', s=20, edgecolors='#926b14', linewidths=.3,
                         label='Retained touch-derived occupied patch')
        else:
            axis.text(.5, .65, 'No environmental patches retained in this trial', transform=axis.transAxes,
                      ha='center', color='#79652c', fontsize=14)
        data = np.vstack([path, points])
        if len(data):
            lower, upper = data.min(axis=0), data.max(axis=0)
            padding = max(.5, float(np.max(upper-lower))*.12)
            axis.set_xlim(lower[0]-padding, upper[0]+padding); axis.set_ylim(lower[1]-padding, upper[1]+padding)
        axis.set_aspect('equal'); axis.set_xlabel('Estimated x (m)'); axis.set_ylabel('Estimated y (m)')
        axis.grid(alpha=.16); axis.legend(loc='best', fontsize=10)
        memory_note = ('Walking memory expires old cells. ' if family.startswith('W') else
                       'This low-posture contact sketch retains accumulated local patches. ')
        footer = ('Gray background is unknown, not confirmed free space. Yellow points are only retained local contact patches, '
                  'not complete walls or a recovered room. Outline ellipses show selected internal pose-uncertainty estimates (not calibrated bounds). '
                  + memory_note + 'Neither actual scene geometry nor true trajectory is loaded.')
        record.update(retained_contact_cells=len(cells), estimated_path_samples=len(path),
                      memory_source=name, unknown_space_is_not_free=True)
    fig.suptitle(f'{family} | what the robot inferred from its permitted inputs\n{run.name}', fontsize=15)
    fig.text(.5, .025, textwrap.fill(footer, 135), ha='center', va='bottom', fontsize=10)
    fig.tight_layout(rect=(.02, .15, .98, .91)); fig.savefig(destination, dpi=140); plt.close(fig)
    record['image_sha256'] = _sha(destination)
    manifest.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record
