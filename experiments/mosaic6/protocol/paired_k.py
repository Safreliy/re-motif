"""Descriptive K100 vs K20 interaction with accumulation, after primary evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import coverage, ids, load_tasks, orders, panel, pipeline
from .raw import check, compact, sha
from .stats import MAIN, REPEATS, _summarize


def paired(rows, tasks, repeats=REPEATS):
    seeds,order_ids=list(range(32)),[0,1,2]
    seqs=orders()[:3]
    contrasts={}
    for k in (20,100):
        sub=[r for r in rows if r['k']==k and r['task']!='c10all']
        index,seq=panel.verify(sub,seeds,order_ids,False)
        check(seq==seqs,'sequence mismatch')
        if k==20:
            smaller=index
        else:
            for key,r in index.items():
                panel.match(smaller[key],r,('task','pos','seed','order','inner','mode','method',
                            'batch','steps','n_candidates','probe','head_sha','aug_sha'))
                if r['pos']==1:
                    panel.match(smaller[key],r,('parent','parent_sha'))
        for task in seqs[0]:
            for seed in seeds:
                support=ids(tasks,task,k,seed)
                check([a[:20] for a in support]==ids(tasks,task,20,seed),'not nested')
                digest=sha(compact(support).encode())
                for arm in MAIN:
                    for o in ([-1] if arm[1]=='R' else order_ids):
                        check(index[arm,seed,o,task]['support_sha']==digest,'support mismatch')
        lr,lc,nr,nc=[panel.tensor(index,seqs,seeds,order_ids,m)['adapt'] for m in MAIN]
        contrasts['k'+str(k)]=((lc-lr)+(nc-nr))/2
    contrasts['delta']=contrasts['k100']-contrasts['k20']
    task_id=np.array([[int(t[1:])-12 for t in seq] for seq in seqs])
    mask=np.ones_like(task_id,dtype=bool)
    mask[:,0]=False
    result=_summarize(contrasts,task_id,mask,False,repeats)
    return dict(seeds=seeds,orders=order_ids,positions=list(range(2,9)),nested_supports=256,
                paired_jobs=len(index),paired_cells=int(mask.sum()*len(seeds)),
                post_hoc=True,resamples=repeats,effects=result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/mosaic6/results'))
    p.add_argument('--out',type=Path,default=Path('scratch/independent'))
    args=p.parse_args()
    plans=coverage.expected(args.root/'lock.json',args.root/'schedule.zip')
    tasks=load_tasks('docs/mosaic5/splits.json')
    tags=[f'm{k}s{s:02}' for k in (20,100) for s in range(32)]
    rows,audit=pipeline.validate(plans,args.root,tags,tasks)
    result=paired(rows,tasks)
    result['inputs_sha256']=audit['inputs_sha256']
    raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    args.out.mkdir(parents=True,exist_ok=True)
    tmp=args.out/'paired_k.partial'
    tmp.write_bytes(raw)
    tmp.replace(args.out/'paired_k.json')
    print('paired_k',sha(raw))


if __name__=='__main__':
    main()
