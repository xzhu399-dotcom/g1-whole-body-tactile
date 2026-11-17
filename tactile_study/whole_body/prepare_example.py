"""Prepare a completed family's immutable media; never publish current aliases."""
from __future__ import annotations
import argparse
from pathlib import Path
from .reporting import DEFAULT_ROOT,EXPECTED_SEEDS,audit_summary,select_example,read,sha,write
from . import media
from ..restart.browser_video import ensure_browser_video


def prepare(root,campaign,family,fps=20):
    root=Path(root).resolve();folder=root/'runs'/campaign
    runs=[]
    for path in sorted(folder.glob('*/metrics.json')):
        m=read(path)
        if m['family_id']==family and m['strategy']=='whole_body' and m['cohort']=='measured' and m['uncertainty_profile']=='nominal':runs.append(path.parent)
    identities={(read(p/'metrics.json')['variant'],read(p/'metrics.json')['seed']) for p in runs}
    if len(runs)!=100 or identities!={(v,s) for v in range(1,11) for s in EXPECTED_SEEDS}:raise ValueError('Complete measured100-trial family required')
    rows=[]
    for run in runs:
        row=audit_summary(root,run);row['campaign']=campaign;rows.append(row)
        if len(rows)%25==0:print(f'{family}: audited {len(rows)}/100 before immutable example selection',flush=True)
    chosen,selection=select_example(rows)
    target=root/'example_videos'/family/(campaign+'_'+chosen['metrics']['protocol_sha256'][:8])/(Path(chosen['run']).name+'__media_'+sha(media.__file__)[:8])
    media.render(chosen['run'],target,fps=fps);browser=ensure_browser_video(target)
    result={'family':family,'source_run':chosen['run'],'output':str(target),'selection':selection,'browser_video':browser,
        'status':'immutable_prepared_not_published','current_aliases_changed':False,'campaign_qualification_still_required':True}
    write(root/'qualification'/(family+'_prepared_example.json'),result);print(target,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--campaign',required=True);p.add_argument('--family',required=True);p.add_argument('--fps',type=float,default=20)
    a=p.parse_args();prepare(a.root,a.campaign,a.family,a.fps)
