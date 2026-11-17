"""Record physical walking feasibility separately from measured utility outcomes."""
import ast
import hashlib
import json
from pathlib import Path
from .walking_campaign import source_hashes
from ..restart.run import save_json


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):return json.loads(Path(path).read_text())

def parts(path):
    tree=ast.parse(Path(path).read_text());result={}
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
            if node.name=='WalkingNavigator':
                for method in node.body:
                    if isinstance(method,ast.FunctionDef):result[node.name+'.'+method.name]=ast.dump(method)
            else:result[node.name]=ast.dump(node)
    return result


def physical_gate(root):
    root=Path(root);freeze=read(root/'development/walking_measured_freeze.json')
    current=source_hashes()
    if current!=freeze['source_hashes']:raise ValueError('Qualification freeze no longer matches executed sources; qualify a fresh revision')
    checks=[]
    for folder in ['walking_motor_v01_straight','walking_motor_v02_body_probe','walking_motor_v03_turn']:
        path=root/'development'/folder/'report.json'
        if not path.exists() and folder=='walking_motor_v01_straight':
            path=root/'development'/'walking_motor_straight'/'report.json'
        report=read(path)
        if report['status']!='passed' or report['runtime_root_override'] or report['external_wrenches']:
            raise ValueError('Physical motor qualification failed')
        checks.append({'kind':'floor_motor','path':str(path.relative_to(root)),'sha256':sha(path),'case':report['case']})
    paths={
      'W01':root/'runs/walking_pilot_v03_drift/W01-V10-S1002-whole_body',
      'W02':root/'runs/walking_pilot_v03_exit/W02-V01-S1002-whole_body',
      'W04':root/'runs/walking_pilot_v02/W04-V01-S1001-whole_body'}
    for family,run in paths.items():
        metrics=read(run/'metrics.json');audit=read(run/'audit.json');sources=read(run/'protocol_source_hashes.json')
        if metrics['cohort']!='development' or not metrics['success'] or audit['status']!='passed':raise ValueError('Missing physical family demonstration')
        mismatches=[name for name,value in current.items() if sources[name]!=value]
        transfer=None
        if family=='W04':
            if mismatches!=['whole_body/walking.py']:raise ValueError('W04 qualification transfer changed unexpected sources')
            before=parts(run/'source_snapshot/whole_body/walking.py');after=parts(Path(__file__).with_name('walking.py'))
            required=['compact_arms','HeightStratifiedBoundaryMap','WalkingNavigator.event','WalkingNavigator.navigation_hits',
                'WalkingNavigator.update','WalkingNavigator.wall_task','WalkingNavigator.clutter_task','WalkingNavigator.output']
            if any(before[name]!=after[name] for name in required):raise ValueError('W04 path changed since qualified physical demonstration')
            a=ast.parse((run/'source_snapshot/whole_body/walking.py').read_text());b=ast.parse(Path(__file__).with_name('walking.py').read_text())
            def init(tree):
                cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WalkingNavigator')
                return next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
            ia,ib=init(a),init(b)
            if len(ib.body)!=len(ia.body)+1 or any(ast.dump(x)!=ast.dump(y) for x,y in zip(ia.body,ib.body[:-1])) or ast.unparse(ib.body[-1])!='self.exit_probe_started = -1.0':
                raise ValueError('W04 initializer transfer changed more than inactive exit probe timer')
            transfer={'scope':'Only W02 exit_task plus an inactive W02 timer changed after this physical W04 demonstration',
                      'unchanged_executed_methods_verified_by_AST':required,'shared_runner_geometry_gait_sensor_sources_identical':True}
        elif mismatches:raise ValueError('Qualified source differs from final experiment: '+str(mismatches))
        checks.append({'kind':'physical_family_trial','family_id':family,'run':str(run.relative_to(root)),
            'metrics_sha256':sha(run/'metrics.json'),'native_audit_sha256':sha(run/'audit.json'),'branch_transfer':transfer})
    result={'status':'passed','scope':'Physical controller and task feasibility, not evidence of comparative tactile benefit or optimal placement',
        'source_hashes':current,'checks':checks,'development_history':'development/walking_development_summary.json',
        'frozen_before_measured_outcomes':True,'earlier_failed_checks_and_trials_retained':True,'qualification_source_sha256':sha(__file__)}
    save_json(root/'development/walking_physical_qualification.json',result)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();print(json.dumps(physical_gate(a.root)))
