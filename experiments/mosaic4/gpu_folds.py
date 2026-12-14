"""Validation-only post-confirmation experiment using the original P01 candidates."""
import json
import time
from pathlib import Path

import torch
import data
import graph
import library
import search


@torch.no_grad()
def evaluate(bank,manifest,take):
    assert Path('t510.done').exists(), 'confirmation first'
    records=[]
    previous=json.loads(Path('p01/prefix.json').read_bytes())
    for i,ref in enumerate(previous):
        row=json.loads(Path(ref['checkpoint']).with_suffix('.json').read_bytes())
        task=manifest[row['task']]
        assert task['split']=='validation' and row['split']=='validation'
        k=row['k']
        x,y=take(bank,task,[r[:k] for r in task['support'][str(row['support'])]])
        ck=torch.load(row['source'],weights_only=True)
        lib,w=ck['lib'],ck['w'].cuda()
        seed=data.adapt_seed(row['task'],row['seed'],row['support'])
        assert k%5==0
        splits=[]
        for fold in range(5):
            val=[j for j in range(len(y)) if (j%k)//(k//5)==fold]
            fit=[j for j in range(len(y)) if (j%k)//(k//5)!=fold]
            splits.append((torch.tensor(fit,device=x.device),torch.tensor(val,device=x.device)))
        def score(folds):
            torch.cuda.synchronize()
            start=time.perf_counter()
            groups=[]
            maps=[library.make_map(lib,seed*1009+j,'free') for j in range(32)]
            for offset in range(0,32,8):
                f=search.features(lib,w,maps[offset:offset+8],x)
                scores=[]
                for fold in folds:
                    train,test=splits[fold]
                    head=search.ridge(f[:,train],y[train],5,.1)
                    pred=graph.predict(f[:,test],head).argmax(-1)
                    scores.append((pred==y[test]).sum(1))
                groups.append(torch.stack(scores))
            counts=torch.cat(groups,dim=1).tolist()
            return counts,time.perf_counter()-start

        methods={}
        for name in (['single','five'] if (i//2)%2==0 else ['five','single']):
            methods[name]=score([4] if name=='single' else range(5))
        single,single_s=methods['single']
        five,five_s=methods['five']
        assert single[0]==five[4]==ref['inner']
        records.append(dict(ref,inner_folds=five,single_s=single_s,five_s=five_s))
        print(i,single_s,five_s)
    return records
