"""Source-only FP32 hard search latency, balanced order, no accuracy selection."""
from itertools import product
import time
import json
from pathlib import Path



def calibrate(bank,manifest,take,config):
    import torch, data, search
    from runner import save
    key=config['mode']
    folder={'spatial':'f01','dag':'h01'}[key]
    root=Path(config['root'])
    k=config['k']
    rows=[]
    for seed,repeat,task_id in product(range(5),range(3),range(10)):
        task=f'c{task_id:02d}'
        spec=manifest[task]
        assert spec['split']=='source'
        start_seed=data.adapt_seed(task,seed,repeat)
        x,y=take(bank,spec,[r[:k] for r in spec['support'][str(repeat)]])
        pair=[torch.load(f'{folder}/{seed*2+i:05d}.pt',map_location='cuda',weights_only=True)
              for i in range(2)]
        # Warm up this architecture once per queue before the timing window.
        if not rows:
            for ck in pair:
                search.adapt(ck['lib'],ck['w'],x,y,5,start_seed,mode=key,candidates=8)
            torch.cuda.synchronize()
        index=30*seed+10*repeat+task_id
        budgets=[8,16,24,32]
        offset=index%4
        for position,count in enumerate(budgets[offset:]+budgets[:offset]):
            first=(index+count//8)%2
            for arm in (first,1-first):
                ck=pair[arm]
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t=time.perf_counter()
                g,h,log=search.adapt(ck['lib'],ck['w'],x,y,5,start_seed,mode=key,
                                     candidates=count,pack=8,batch=256,reg=.1)
                torch.cuda.synchronize()
                seconds=time.perf_counter()-t
                assert len(log['correct'])==count
                rows.append(dict(task=task,k=k,mode=key,seed=seed,support=repeat,grow=bool(arm),
                                 candidates=count,position=position,first=first==arm,seconds=seconds,
                                 images=(count+1)*len(x),peak_bytes=torch.cuda.max_memory_allocated()))
        if task_id==9:
            save(root/'progress.json',dict(count=len(rows)))
            print(len(rows))
    return rows


if __name__=='__main__':
    import sys
    from gpu_plan import DIGEST
    for i,(mode,k) in enumerate(product(('spatial','dag'),(100,20))):
        name=f'y0{i+1}'
        payload=dict(manifest=DIGEST,jobs=[],prefix=dict(diagnostic='timing',root=name,k=k,mode=mode))
        (Path(sys.argv[1])/(name+'.ready')).write_text(json.dumps(payload))
