"""Explicit excluded-pilot adapter for renderer QA; never publishes current data."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
from ..restart import reporting as native
from ..uncertain_map.reporting import write
from . import analysis
from .visuals import surface_figures


def render(run,root):
    run,root=Path(run).resolve(),Path(root).resolve()
    base=native.summarize_cached(root,run)
    if base['metrics'].get('cohort') in ('measured','control'):
        raise ValueError('Development adapter cannot accept measured evidence')
    base=copy.deepcopy(base);m=base['metrics']
    if 'uncertainty_profile' not in m:
        value=m.get('navigation_uncertainty_profile',m.get('navigation_uncertainty'))
        if isinstance(value,dict):value=value.get('profile')
        if value not in ('nominal','drift'):raise ValueError('Development profile must be explicitly recorded')
        m['uncertainty_profile']=value
    row=analysis.project_run(root,run,base)
    group=analysis.aggregate([row],m['family_id'])
    folder=surface_figures(group,root,'EXCLUDED DEVELOPMENT PILOT | renderer QA only')
    write(root/'development_gallery.json',{'status':'excluded_development_renderer_QA','run':str(run),'surface_images':str(folder),
        'canonical_profile_adapter_applied_in_memory_only':True,'native_logs_modified':False,'current_results_published':False})
    print(folder,flush=True)
    return folder


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();render(a.run,a.root)
