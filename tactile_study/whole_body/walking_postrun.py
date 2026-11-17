"""Wait for frozen walking execution, then audit the complete matrix and physical probes."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import time
from .walking_audit import audit as audit_matrix
from .walking_motion_audit import audit as audit_motion
from ..restart.run import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaigns',nargs='+',required=True,type=Path)
    args=p.parse_args();pending=list(args.campaigns);done=[]
    while pending:
        for campaign in list(pending):
            path=campaign/'campaign_integrity.json'
            if not path.exists():continue
            integrity=json.loads(path.read_text())
            if integrity['status']!='passed':raise ValueError('Execution integrity failed: '+str(campaign))
            with (campaign/'postrun_audit_console.txt').open('w',encoding='utf-8') as stream:
                with redirect_stdout(stream):result=audit_matrix(campaign)
            motions=[audit_motion(p.parent) for p in sorted(campaign.glob('*/metrics.json'))]
            save_json(campaign/'physical_probe_motion_audit.json',{'status':'completed','runs':motions})
            done.append({'campaign':str(campaign),'matrix_status':result['status'],
                'attempts':result['observed_attempts'],'pairs':result['matched_pairs'],
                'uncertainty_profile':result['uncertainty_profile'],
                'physical_probe_audits':len(motions)})
            pending.remove(campaign)
            save_json(args.campaigns[0].parent/'walking_postrun_audit_progress.json',{'completed':done,'pending':list(map(str,pending))})
            print(json.dumps(done[-1]),flush=True)
        if pending:time.sleep(5.)

if __name__=='__main__':main()
