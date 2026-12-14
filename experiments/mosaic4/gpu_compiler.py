"""Isolated source-only speed study. Original graph and search code remain on disk."""
from contextlib import contextmanager
import hashlib
import json
import time

import torch
import graph
import search
import data


class HostLayer(graph.Layer):
    """Assemble the activation table before crossing the Python–torch boundary."""
    def __init__(self,specs,dim,size):
        torch.nn.Module.__init__(self)
        self.shape=(len(specs),size,dim)
        codes=[[0]*size for _ in specs]
        arrays={name:[] for name in ('index','addr','col','bias','dest')}
        acts=set()
        for b,nodes in enumerate(specs):
            for j,(_,row,act,src) in enumerate(nodes):
                dest=b*size+j
                arrays['bias'].append(row)
                arrays['dest'].append(dest)
                arrays['index'].extend(dest*dim+i for i in src)
                arrays['addr'].extend([row]*len(src))
                arrays['col'].extend(range(len(src)))
                acts.add(act)
                codes[b][j]=graph.ACTS.index(act)
        for name,values in arrays.items():
            self.register_buffer(name,torch.tensor(values,dtype=torch.long))
        self.acts=sorted(acts)
        self.register_buffer('codes',torch.tensor(codes,dtype=torch.uint8)[:,None,:])


@contextmanager
def execution(strategy):
    """Cache only hard program buffers. Never retain inputs, activations or labels."""
    layer,features=graph.Layer,search.features
    cache={}
    def cached(lib,w,maps,x,batch=256):
        if len(maps)==1:
            return features(lib,w,maps,x,batch)
        key=json.dumps([lib,maps],sort_keys=True,separators=(',',':'))
        if key not in cache:
            cache[key]=graph.Program(lib,maps).to(x.device)
        program=cache[key]
        return torch.cat([program(part,w) for part in x.split(batch)],dim=1)
    try:
        if strategy!='baseline':
            graph.Layer=HostLayer
        if strategy=='cache':
            search.features=cached
        yield cache
    finally:
        graph.Layer,search.features=layer,features
        cache.clear()


def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def compare(bank,manifest,take):
    results=[]
    strategies=['baseline','host','cache']
    for mode,folder in [('spatial','f01'),('dag','h01')]:
        for index in range(10):
            ck=torch.load(f'{folder}/{index:05d}.pt',map_location='cuda',weights_only=True)
            lib,w=ck['lib'],ck['w']
            for task_id in range(10):
                task=f'c{task_id:02d}'
                spec=manifest[task]
                assert spec['split']=='source'
                seed=data.adapt_seed(task,index//2,0)
                supports=[(k,*take(bank,spec,[r[:k] for r in spec['support']['0']])) for k in (100,20,5)]
                if task_id==index==0:
                    for strategy in strategies:
                        with execution(strategy):
                            search.adapt(lib,w,*supports[0][1:],5,seed,mode=mode)
                rotation=(index*10+task_id)%3
                rows={k:[] for k,_,_ in supports}
                for strategy in strategies[rotation:]+strategies[:rotation]:
                    with execution(strategy) as cache:
                        for k,x,y in supports:
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            t=time.perf_counter()
                            g,h,log=search.adapt(lib,w,x,y,5,seed,mode=mode,pack=8,batch=256)
                            torch.cuda.synchronize()
                            seconds=time.perf_counter()-t
                            peak=torch.cuda.max_memory_allocated()
                            logits=graph.predict(search.features(lib,w,[g],x)[0],h)
                            rows[k].append(dict(strategy=strategy,seconds=seconds,peak_bytes=peak,cache=len(cache),
                                                winner=log['winner'],map_sha=hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest(),
                                                scores=log['correct'],head_sha=digest(h),logits_sha=digest(logits),
                                                labels_sha=digest(logits.argmax(-1))))
                for k,records in rows.items():
                    fields=('winner','scores','map_sha','head_sha','logits_sha','labels_sha')
                    differences=[f for f in fields if any(r[f]!=records[0][f] for r in records[1:])]
                    results.append(dict(mode=mode,index=index,task=task,k=k,records=records,differences=differences))
            print(mode,index,len(results))
    return results
