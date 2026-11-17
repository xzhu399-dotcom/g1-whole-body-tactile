"""Export recorded contact coordinates without changing the published study.

Run with: python -m tactile_study.whole_body.export_coordinates --workers 3
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.json as pajson

from .coordinate_export_fields import contact_table, CONTACT_SCHEMA

FAMILIES = ('W01', 'W02', 'W04', 'C01', 'C02', 'C03')
NAMES = {
    'W01': 'Walk along a wall and discover its corner',
    'W02': 'Find a room opening and exit',
    'W04': 'Walk around hidden room obstacles',
    'C01': 'Crawl under a car-shaped structure',
    'C02': 'Crouch through a low opening',
    'C03': 'Crawl through tight bars and offsets',
}
GROUP_KEYS = ['body_name', 'geom_name', 'body_part', 'anatomical_region', 'side',
              'counterpart_geom_name', 'counterpart_role', 'analysis_contact_role']
FIRST_AGG = [
    ('source_row', 'min'), ('source_row', 'count'), ('meets_1n_threshold', 'sum'),
    ('time_s', 'min'), ('time_s', 'max'), ('normal_force_n', 'max'),
]
FIRST_EXTRA = {
    'source_row_count': 'matching_point_records',
    'meets_1n_threshold_sum': 'matching_records_ge_1n',
    'time_s_min': 'first_recorded_time_s',
    'time_s_max': 'last_recorded_time_s',
    'normal_force_n_max': 'peak_normal_force_n',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'No rows for {path}')
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def write_dictionary(output):
    descriptions = {
        'study_revision': 'Published source study revision; constant within this export.',
        'profile': 'nominal or drift; keep profiles separate in experimental comparisons.',
        'family_id': 'Executed scene family W01/W02/W04/C01/C02/C03.',
        'campaign': 'Frozen source campaign directory; part of trial identity.',
        'run_id': 'Trial identifier within a campaign; can repeat in other profiles/campaigns.',
        'variant': 'Scene variant number, 1 through 10.',
        'seed': 'Recorded random seed, 101 through 110.',
        'strategy': 'whole_body or distal_only navigation skin; these are physical contact logs for both.',
        'success': 'Recorded task success; failed attempts are retained.',
        'termination_reason': 'Recorded reason the trial ended.',
        'source_row': 'One-based row in the original decompressed sensor_surface_contacts.jsonl.gz; preserves order.',
        'time_s': 'Recorded simulation time within this trial.',
        'physics_step': 'Recorded physics-step index, not a contiguous CSV row or 50-Hz sample index.',
        'contact_index': 'Native contact index within this sample; reused later, not an episode ID.',
        'geom_id': 'Robot collision geometry ID within this trial model.',
        'body_part': 'Original robot body-part taxonomy; elbows belong to forearms and knees to shins.',
        'anatomical_region': 'Published anatomical classifier; torso chest/back/sides are based on local outward direction.',
        'side': 'Original side label; left and right are kept separate.',
        'body_name': 'Named articulated robot body/link defining the link-local coordinate frame.',
        'geom_name': 'Named robot collision geometry defining the geometry-local coordinate frame.',
        'counterpart_geom_name': 'Recorded environment collision geometry; evaluator metadata.',
        'counterpart_role': 'Recorded environment category, including flat_ground.',
        'raw_is_support': 'Original transducer support flag; different from the published analysis role.',
        'analysis_contact_role': 'support means ordinary upward floor stance on hand/wrist/forearm/ankle/foot; environment means remaining task/body contact.',
        'meets_1n_threshold': 'True when normal_force_n >= 1.0, the published analysis threshold.',
        'normal_force_n': 'Positive scalar normal force magnitude, not full resultant force or pressure.',
        'distance_m': 'Native signed contact separation; source surface rows are nonpositive.',
    }
    rows = []
    for field in CONTACT_SCHEMA:
        name, units = field.name, 'not applicable'
        description = descriptions.get(name)
        if name.startswith('world_') and name.endswith('_m'):
            description = 'Recorded native contact point component in this trial simulator world frame; evaluator-only.'
        elif name.startswith('link_') and name.endswith('_m'):
            description = 'Same recorded contact point in body_name articulated-link frame, not the robot base or center-of-mass frame.'
        elif name.startswith('geom_') and name.endswith('_m'):
            description = 'Same recorded contact point in geom_name collision-geometry frame.'
        elif name.startswith('quantized_taxel_link_'):
            description = 'Separately retained 10-mm quantized taxel component in the link frame; NOT the unquantized contact point.'
        elif name.startswith('reaction_world_'):
            description = 'Unit reaction direction component ON the robot, in the world frame; opposite outward robot surface normal.'
            units = 'dimensionless'
        elif name.startswith('normal_link_'):
            description = 'Unit reaction direction component ON the robot, in the articulated-link frame; opposite outward normal.'
            units = 'dimensionless'
        if name.endswith('_m'): units='meter'
        elif name=='time_s': units='second'
        elif name=='normal_force_n': units='newton'
        elif pa.types.is_boolean(field.type): units='boolean'
        elif pa.types.is_integer(field.type): units='integer index or identifier'
        if description is None: raise ValueError(f'Missing column description: {name}')
        rows.append({'file':'complete_coordinates/*.csv.gz and contacts_first_observed.csv',
            'column':name,'type':str(field.type),'units':units,'description':description})
    extras = {
        'matching_point_records': ('count','Number of raw recorded points matching this compact row key across the entire trial; not episodes.'),
        'matching_records_ge_1n': ('count','Matching raw records with force >=1 N, which may exclude the representative first row.'),
        'first_recorded_time_s': ('second','Earliest recorded time for this compact row key.'),
        'last_recorded_time_s': ('second','Latest recorded time for this key; the interval may include contact-free gaps.'),
        'peak_normal_force_n': ('newton','Maximum force across matching records; may occur at a different point/time than this row.'),
    }
    for name,(units,description) in extras.items():
        rows.append({'file':'contacts_first_observed.csv','column':name,'type':'integer' if units=='count' else 'double',
            'units':units,'description':description})
    write_csv(output/'data_dictionary.csv',rows)


def prepare(root):
    state = read(root / 'refresh_state.json')
    final = read(root / 'finalization_state.json')
    if state['status'] != 'complete' or final['status'] != 'complete':
        raise ValueError('The current study is not finalized.')
    report_path = root / state['report']
    report_sha = digest(report_path)
    if report_sha != state['report_sha256']:
        raise ValueError('Current report hash does not match the publication state.')
    report = read(report_path)
    if not (report['revision'] == state['revision'] == final['revision']):
        raise ValueError('Publication revisions do not agree.')
    if not report['matrix_complete'] or not report['drift_matrix_complete']:
        raise ValueError('Current experiment matrix is incomplete.')
    runs = []
    seen = set()
    for profile, groups in [('nominal', report['groups_by_mode']),
                            ('drift', report['drift_sensitivity']['groups_by_mode'])]:
        expected_families = FAMILIES if profile == 'nominal' else ('W01',)
        for family in expected_families:
            for strategy in ('whole_body', 'distal_only'):
                group = groups[strategy][family]
                strata = set()
                for source in group['source_runs']:
                    run = Path(source).resolve()
                    run.relative_to(root)
                    if run in seen:
                        raise ValueError(f'Duplicate canonical trial: {run}')
                    seen.add(run)
                    m = read(run / 'metrics.json')
                    if (m['family_id'], m['strategy'], m['uncertainty_profile']) != (family, strategy, profile):
                        raise ValueError(f'Incorrect canonical selection: {run}')
                    pair = (int(m['variant']), int(m['seed']))
                    if pair in strata:
                        raise ValueError(f'Duplicate variant/seed in {profile}/{family}/{strategy}')
                    strata.add(pair)
                    source_file = run / 'sensor_surface_contacts.jsonl.gz'
                    if not source_file.is_file():
                        raise ValueError(f'Missing coordinate log: {source_file}')
                    runs.append({
                        'study_revision': report['revision'], 'profile': profile,
                        'family_id': family, 'campaign': run.parent.name,
                        'run_id': m['run_id'], 'variant': int(m['variant']), 'seed': int(m['seed']),
                        'strategy': strategy, 'success': bool(m['success']),
                        'termination_reason': m['termination_reason'],
                        'model_sha256': m['model_sha256'],
                        'geometry_revision': m.get('geometry_revision', ''),
                        'protocol_sha256': m.get('protocol_sha256', ''),
                        'duration_s': float(m['duration_s']),
                        'sampled_frames': int(m['sampled_frames']),
                        'contact_sampling_dt_s': float(m['contact_sampling_dt_s']),
                        'physics_dt_s': float(m['physics_dt_s']),
                        'source_file': str(source_file),
                        'source_file_bytes': source_file.stat().st_size,
                        'source_metrics': str(run / 'metrics.json'),
                    })
                if strata != {(v, s) for v in range(1, 11) for s in range(101, 111)}:
                    raise ValueError(f'Unexpected trial matrix: {profile}/{family}/{strategy}')
    if len(runs) != 1400:
        raise ValueError(f'Expected 1400 canonical trials, got {len(runs)}')
    return report, report_path, report_sha, runs


def first_observations(table):
    groups = table.group_by(GROUP_KEYS, use_threads=False).aggregate(FIRST_AGG)
    indices = pc.subtract(groups['source_row_min'], 1)
    first = table.take(indices)
    for raw, name in FIRST_EXTRA.items():
        first = first.append_column(name, groups[raw])
    return first


def verify_partition(path, expected_counts, samples):
    """Re-read the written CSV, checking all row counts and sampled float fidelity."""
    actual_counts = Counter()
    checked = set()
    numeric = [f.name for f in CONTACT_SCHEMA if pa.types.is_floating(f.type)]
    with gzip.open(path, 'rb') as f:
        reader = pacsv.open_csv(f,
            read_options=pacsv.ReadOptions(block_size=4 * 1024 * 1024),
            convert_options=pacsv.ConvertOptions(column_types=CONTACT_SCHEMA))
        for batch in reader:
            t = pa.Table.from_batches([batch])
            counts = t.group_by('run_id', use_threads=False).aggregate([('source_row', 'count')]).to_pylist()
            for row in counts:
                run_id = row['run_id']
                actual_counts[run_id] += row['source_row_count']
                needed = samples[run_id]
                selected = pc.and_(pc.equal(t['run_id'], run_id),
                    pc.is_in(t['source_row'], value_set=pa.array(list(needed), type=pa.int64())))
                for point in t.filter(selected).to_pylist():
                    source_row = point['source_row']
                    original = needed[source_row]
                    for key in numeric:
                        if point[key] != original[key]:
                            raise AssertionError(f'CSV changed {key} at {run_id}:{source_row}')
                    for key in ('physics_step', 'contact_index', 'body_name', 'geom_name', 'side'):
                        if point[key] != original[key]:
                            raise AssertionError(f'CSV identity mismatch {key} at {run_id}:{source_row}')
                    checked.add((run_id, source_row))
    for run_id, count in expected_counts.items():
        if actual_counts[run_id] != count:
            raise AssertionError(f'CSV row count mismatch: {run_id}')
    if set(actual_counts) - set(expected_counts):
        raise AssertionError('Unexpected trial in written CSV')
    required = {(run, row) for run, items in samples.items() for row in items}
    if checked != required:
        raise AssertionError('Missing numeric fidelity samples')
    return {'passed': True, 'rows_read_back': sum(actual_counts.values()),
            'trials_read_back': len(actual_counts), 'float_fidelity_samples': len(checked)}


def export_partition(args):
    profile, family, runs, output = args
    output = Path(output)
    pa.set_cpu_count(1)
    stem = f'{profile}_{family}'
    target = output / 'complete_coordinates' / f'{stem}.csv.gz'
    partial = target.with_suffix('.gz.partial')
    counts, samples, inventory, first_tables, part_stats = {}, {}, [], [], []
    began = time.time()
    with gzip.open(partial, 'wb', compresslevel=1) as sink:
        with pacsv.CSVWriter(sink, CONTACT_SCHEMA,
                write_options=pacsv.WriteOptions(batch_size=16384)) as writer:
            for index, meta in enumerate(runs, 1):
                source = Path(meta['source_file'])
                with gzip.open(source, 'rb') as stream:
                    empty = not stream.read(1)
                if empty:
                    table = pa.Table.from_batches([], schema=CONTACT_SCHEMA)
                else:
                    raw = pajson.read_json(source,
                        read_options=pajson.ReadOptions(use_threads=False, block_size=4 * 1024 * 1024))
                    table = contact_table(raw, meta)
                n = table.num_rows
                if n:
                    writer.write_table(table)
                    first_tables.append(first_observations(table))
                    grouped_parts = table.group_by(
                        ['body_part', 'anatomical_region', 'side', 'analysis_contact_role'], use_threads=False
                    ).aggregate([('source_row', 'count'), ('meets_1n_threshold', 'sum')])
                    part_stats.extend(grouped_parts.append_column('run_id',
                        pa.repeat(meta['run_id'], grouped_parts.num_rows)).to_pylist())
                samples[meta['run_id']] = {i+1: table.slice(i, 1).to_pylist()[0]
                    for i in sorted({0, n // 2, n - 1}) if n}
                counts[meta['run_id']] = n
                support = pc.equal(table['analysis_contact_role'], 'support')
                meets = table['meets_1n_threshold']
                support_count = int(pc.sum(support).as_py() or 0)
                meets_count = int(pc.sum(meets).as_py() or 0)
                support_ge = int(pc.sum(pc.and_(support, meets)).as_py() or 0)
                inventory.append(dict(meta,
                    source_file_sha256=digest(source),
                    coordinate_records=n, records_ge_1n=meets_count,
                    task_body_records=n-support_count,
                    ordinary_stance_records=support_count,
                    task_body_records_ge_1n=meets_count-support_ge,
                    ordinary_stance_records_ge_1n=support_ge,
                    coordinate_csv=f'complete_coordinates/{stem}.csv.gz'))
                if index % 20 == 0 or index == len(runs):
                    write_json(output / 'progress' / f'{stem}.json', {
                        'profile': profile, 'family_id': family, 'status': 'exporting',
                        'trials': index, 'expected_trials': len(runs),
                        'coordinate_records': sum(counts.values()),
                        'elapsed_s': round(time.time()-began, 1)})
    partial.replace(target)
    first = pa.concat_tables(first_tables)
    first_path = output / 'progress' / f'{stem}_first.csv'
    pacsv.write_csv(first, first_path)
    validation = verify_partition(target, counts, samples)
    result = {
        'profile': profile, 'family_id': family, 'status': 'verified',
        'trials': len(runs), 'coordinate_records': sum(counts.values()),
        'first_observation_rows': first.num_rows,
        'complete_file': str(target.relative_to(output)),
        'complete_file_bytes': target.stat().st_size,
        'complete_file_sha256': digest(target),
        'first_file': str(first_path.relative_to(output)),
        'elapsed_s': round(time.time()-began, 1), 'validation': validation,
        'inventory': inventory, 'part_stats': part_stats,
    }
    write_json(output / 'progress' / f'{stem}_result.json', result)
    write_json(output / 'progress' / f'{stem}.json', {k:v for k,v in result.items()
        if k not in ('inventory', 'part_stats')})
    return result


def finish(output, results, report, report_path, report_sha, began):
    inventory = [r for result in results for r in result['inventory']]
    inventory.sort(key=lambda m:(m['profile'],m['family_id'],m['strategy'],m['variant'],m['seed']))
    write_csv(output / 'trial_inventory.csv', inventory)
    summary = []
    for profile in ('nominal', 'drift'):
        for family in FAMILIES:
            for strategy in ('whole_body', 'distal_only'):
                trials = [r for r in inventory if (r['profile'],r['family_id'],r['strategy']) == (profile,family,strategy)]
                if not trials: continue
                successes = sum(r['success'] for r in trials)
                summary.append({
                    'study_revision': report['revision'], 'profile': profile,
                    'family_id': family, 'task': NAMES[family], 'strategy': strategy,
                    'trials': len(trials), 'successful_trials': successes,
                    'failed_trials': len(trials)-successes,
                    'zero_recorded_contact_trials': sum(r['coordinate_records']==0 for r in trials),
                    'zero_task_contact_trials_ge_1n': sum(r['task_body_records_ge_1n']==0 for r in trials),
                    'recorded_duration_s': sum(r['duration_s'] for r in trials),
                    **{key:sum(r[key] for r in trials) for key in (
                        'coordinate_records','records_ge_1n','task_body_records',
                        'ordinary_stance_records','task_body_records_ge_1n','ordinary_stance_records_ge_1n')},
                })
    write_csv(output / 'experiment_summary.csv', summary)
    # Re-read the compact CSVs, preserving original column types including IDs.
    first_tables = [pacsv.read_csv(output / r['first_file'],
        convert_options=pacsv.ConvertOptions(column_types=CONTACT_SCHEMA)) for r in results]
    first = pa.concat_tables(first_tables)
    order = pc.sort_indices(first, sort_keys=[('profile','ascending'),('family_id','ascending'),
        ('strategy','ascending'),('variant','ascending'),('seed','ascending'),('source_row','ascending')])
    pacsv.write_csv(first.take(order), output / 'contacts_first_observed.csv')
    by_run = {(r['profile'],r['family_id'],r['run_id']):r for r in inventory}
    body = defaultdict(lambda: {'point_records':0,'records_ge_1n':0,'trials':set()})
    for result in results:
        for row in result['part_stats']:
            m = by_run[(result['profile'],result['family_id'],row['run_id'])]
            key = (m['profile'],m['family_id'],m['strategy'],row['body_part'],
                   row['anatomical_region'],row['side'],row['analysis_contact_role'])
            b = body[key]
            b['point_records'] += row['source_row_count']
            b['records_ge_1n'] += row['meets_1n_threshold_sum']
            b['trials'].add(row['run_id'])
    body_rows=[]
    body_keys=('profile','family_id','strategy','body_part','anatomical_region','side','analysis_contact_role')
    for key, value in sorted(body.items()):
        body_rows.append(dict(zip(body_keys,key), point_records=value['point_records'],
            records_ge_1n=value['records_ge_1n'],trials_with_recorded_contact=len(value['trials'])))
    write_csv(output / 'body_contact_summary.csv', body_rows)
    write_csv(output / 'complete_coordinate_files.csv', [{
        'profile':r['profile'],'family_id':r['family_id'],'file':r['complete_file'],
        'trials':r['trials'],'point_records':r['coordinate_records'],
        'compressed_bytes':r['complete_file_bytes'],'sha256':r['complete_file_sha256'],
        'csv_read_back_passed':r['validation']['passed'],
    } for r in results])
    manifest = {
        'status':'complete', 'study_revision':report['revision'],
        'source_report':str(report_path), 'source_report_sha256':report_sha,
        'nominal_trials':sum(r['profile']=='nominal' for r in inventory),
        'drift_trials':sum(r['profile']=='drift' for r in inventory),
        'coordinate_records':sum(r['coordinate_records'] for r in inventory),
        'first_observation_rows':first.num_rows,
        'source_report_unchanged':digest(report_path)==report_sha,
        'all_csv_partitions_read_back':all(r['validation']['passed'] for r in results),
        'float_fidelity_samples':sum(r['validation']['float_fidelity_samples'] for r in results),
        'compact_first_observation_scope':'One actual earliest row per trial/link/geom/anatomical region/counterpart/analysis role. This is NOT all points or an episode table.',
        'complete_coordinate_scope':'Every row of the selected robot-environment surface logs. Positive force includes below-1N rows; meets_1n_threshold labels the published threshold.',
        'source_precision':'Recorded float64 values; no coordinate rounding or taxel substitution.',
        'simulation_only':True,
        'elapsed_s':round(time.time()-began,1),
        'partitions':[{k:v for k,v in r.items() if k not in ('inventory','part_stats')} for r in results],
        'compact_files':{},
    }
    write_dictionary(output)
    for name in ['contacts_first_observed.csv','trial_inventory.csv','experiment_summary.csv','body_contact_summary.csv','data_dictionary.csv','complete_coordinate_files.csv']:
        f=output/name
        manifest['compact_files'][name]={'bytes':f.stat().st_size,'sha256':digest(f)}
    if not manifest['source_report_unchanged']:
        raise ValueError('Source report changed during export')
    write_json(output/'export_manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('study/tactile_navigation_whole_body'))
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--smoke',action='store_true',help='Export one real trial per family/profile into a separate smoke folder.')
    args=parser.parse_args()
    began=time.time()
    root=args.root.resolve()
    report,report_path,report_sha,runs=prepare(root)
    output=root/'contact_coordinate_exports'/report['revision']
    if args.smoke:output=output/'smoke_check'
    output.mkdir(parents=True,exist_ok=True)
    for folder in ('complete_coordinates','progress'):(output/folder).mkdir(exist_ok=True)
    groups=defaultdict(list)
    for meta in runs:groups[(meta['profile'],meta['family_id'])].append(meta)
    jobs=[(profile,family,items[:1] if args.smoke else items,str(output))
          for (profile,family),items in groups.items()]
    write_json(output/'export_manifest.json',{'status':'running','study_revision':report['revision'],
        'source_report_sha256':report_sha,'expected_trials':sum(len(j[2]) for j in jobs),
        'smoke_check':args.smoke})
    print(json.dumps({'status':'started','output':str(output),'jobs':len(jobs),
        'trials':sum(len(j[2]) for j in jobs)},indent=2),flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=max(1,args.workers)) as pool:
        futures={pool.submit(export_partition,job):job[:2] for job in jobs}
        for future in as_completed(futures):
            result=future.result()
            results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k not in ('inventory','part_stats')}),flush=True)
    results.sort(key=lambda r:(r['profile'],r['family_id']))
    manifest=finish(output,results,report,report_path,report_sha,began)
    if args.smoke:
        manifest['smoke_check']=True
        write_json(output/'export_manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('partitions','compact_files')},indent=2),flush=True)


if __name__=='__main__':main()
