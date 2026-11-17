"""Prespecified representative walking sensor-only replay matrix (all variants, seed101)."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout
import json
import time
from pathlib import Path
from .walking_replay import replay
from ..restart.run import save_json


def worker(task):
    run,seed,strategy,profile=task
    with (Path(run)/'permitted_input_replay_console.txt').open('w',encoding='utf-8') as stream:
        with redirect_stdout(stream):
            result=replay(run,seed=seed,strategy=strategy,uncertainty_profile=profile)
    return {'run':str(run),'status':result['status'],'frames':result['sampled_frames_replayed'],
        'maximum_error':max(result['maximum_absolute_numeric_error'].values()),'uncertainty_profile':profile}


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaigns',type=Path,nargs='+',required=True)
    p.add_argument('--seed',type=int,default=101);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--watch',action='store_true',help='Replay finalized representatives as the frozen campaigns produce them')
    args=p.parse_args();tasks=[]
    for campaign in args.campaigns:
        protocol=json.loads((campaign/'campaign_protocol.json').read_text())
        if args.seed not in protocol['seeds']:raise ValueError('Requested replay seed absent from frozen matrix')
        for family in protocol['families']:
            for variant in protocol['variants']:
                for strategy in protocol['strategies']:
                    run=campaign/f'{family}-V{variant:02d}-S{args.seed:02d}-{strategy}'
                    if not args.watch and not (run/'audit.json').exists():raise ValueError('Missing finalized representative trial: '+str(run))
                    tasks.append((str(run),args.seed,strategy,protocol['uncertainty_profile']))
    results=[]
    pending=list(tasks);active={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while pending or active:
            ready=[t for t in pending if (Path(t[0])/'audit.json').exists()]
            for task in ready[:max(0,args.workers-len(active))]:
                active[pool.submit(worker,task)]=task;pending.remove(task)
            finished=[f for f in active if f.done()]
            for future in finished:
                results.append(future.result());active.pop(future)
                state={'completed':len(results),'planned':len(tasks),'last':results[-1]}
                print(json.dumps(state),flush=True)
                save_json(args.campaigns[0].parent/'walking_replay_progress.json',state)
            if pending or active:time.sleep(3.)
    for campaign in args.campaigns:
        selected=[r for r in results if Path(r['run']).parent.resolve()==campaign.resolve()]
        save_json(campaign/'replay_matrix_audit.json',{'status':'passed','seed':args.seed,'observed_replays':len(selected),
            'sampling_plan':'All declared variants and tactile modes at prespecified seed101; navigation-only stress kept separate',
            'scope':'Exact odometry/noise/pose/memory/action/event replay; not a hardware model validation', 'runs':selected})

if __name__=='__main__':main()
