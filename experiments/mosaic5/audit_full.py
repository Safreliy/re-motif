"""Account for each unique training row used in the full-data regime."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import numpy as np
from audit_splits import manifest,require
from stats_results import TARGETS, EXACT


def full(root, controls):
    tasks=manifest()['tasks']
    complete={t:sorted(i for group in tasks[t]['fit'] for i in group)
              for t in (*TARGETS,'c10all')}
    out={}
    for task,expected in complete.items():
        counts=list(map(len,tasks[task]['fit']))
        require((counts==[500]*5)==(task in EXACT),'exact K500 subset')
        out[task]=dict(counts=counts,rows=len(expected),exact_K500=task in EXACT,
                       support_checks=0,permutation_checks=0,direct_checks=0)
    for bank in range(5):
        schedules=defaultdict(dict)
        for mode in ('mvb' if controls else 'm'):
            for p in sorted((root/f't000{mode}{bank}').glob('*.npz')):
                row=json.loads(p.with_suffix('.json').read_bytes())
                task=row['task']
                m=row['method']
                require(row['k']==0 and row['support']==0 and row['bank']==bank,'key')
                rec=out[task]
                with np.load(p) as arr:
                    support=arr['support_id']
                    require(np.array_equal(np.sort(support),complete[task]), 'missing support')
                    rec['support_checks']+=1
                    if m in ('iv_grow','iv_static','linear_q4'):
                        rec['direct_checks']+=1
                        continue
                    order=arr['sampled_id'].flatten()
                require(m not in schedules[task], 'duplicate schedule')
                schedules[task][m]=order
                n=rec['rows']
                for i in range(0,len(order),n):
                    chunk=np.sort(order[i:i+n])
                    if len(chunk)==n:
                        require(np.array_equal(chunk,complete[task]), 'bad epoch')
                    else:
                        require(len(set(chunk))==len(chunk) and set(chunk)<=set(complete[task]),'bad tail')
                require(len(order)>=n,'incomplete epoch')
                rec['permutation_checks']+=1
        for t in complete:
            s=schedules[t]
            require(len(s)==(10 if controls else 4),'schedule count')
            ref=s['static']
            for method,order in s.items():
                common=min(len(order),len(ref))
                require(np.array_equal(order[:common],ref[:common]), 'unpaired schedule')
                if method.startswith('cnn'):
                    require(np.array_equal(order,s['cnn']), 'cnn augment pair')
                prefix='cnn' if method.startswith('cnn') else 'V'
                passes,tail=divmod(len(order),out[t]['rows'])
                summary=dict(presentations=len(order),full_epochs=passes,tail=tail)
                require(out[t].setdefault(prefix,summary)==summary, 'presentation count')
    for row in out.values():
        require(row['support_checks']==(65 if controls else 20),'coverage')
    return dict(tasks=out,domains={'c100':sum(out[t]['rows'] for t in TARGETS),
                                  'c10':out['c10all']['rows']},
                K500_subset_rows=sum(out[t]['rows'] for t in EXACT),
                controls=controls)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--controls',action='store_true')
    args=parser.parse_args()
    print(json.dumps(full(args.root,args.controls),indent=2))
