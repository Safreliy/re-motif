"""Blocked source transfer on the original grid and four cyclic translations."""
import json
import math
from pathlib import Path

import torch
import data
import graph
import graph_fold as fold
import library
import search
from gpu_fold_exchange import state
from gpu_mac import ridge as ridge_mac

OFFSETS=((0,0),(0,2),(2,0),(2,2))


def views(x,shift):
    if not shift:
        return (x,)
    return (x,*(torch.roll(x,offset,dims=(-2,-1)) for offset in OFFSETS[1:]))


def features(lib,w,maps,inputs):
    engine=graph.Program(lib,maps).to(w.device) if lib else None
    def compute(chunk):
        if engine:
            return engine(chunk,w)
        p=chunk.reshape(1,len(chunk),3,8,4,8,4).permute(0,1,3,5,2,4,6)
        return p.reshape(1,len(chunk),2,4,2,4,48).mean((3,5)).flatten(2)
    vectors=[torch.cat([compute(chunk) for chunk in x.split(256)],dim=1) for x in inputs]
    f=vectors[0] if len(inputs)==1 else torch.stack(vectors,0).mean(0)
    layers=engine.layers if engine else ()
    return f,(sum(layer.index.numel() for layer in layers),
              sum(math.prod(layer.shape) for layer in layers))


def adapt(x,y,lib,w,row,shift):
    costs=[0,0]
    scores=[]
    g=winner=None
    elapsed=0.
    signatures=None
    if lib:
        start=fold.clock()
        fit,hold=search.split(y,5)
        maps=[library.make_map(lib,row['adapt_seed']*1009+j,row['mode']) for j in range(32)]
        inputs=views(x,shift)
        for j in range(0,32,8):
            f,counts=features(lib,w,maps[j:j+8],inputs)
            h=search.ridge(f[:,fit],y[fit],5,.1)
            pred=graph.predict(f[:,hold],h).argmax(-1)
            scores.append((pred==y[hold]).sum(1))
            costs=[a+b for a,b in zip(costs,counts)]
        scores=torch.cat(scores).tolist()
        winner=scores.index(max(scores))
        g=maps[winner]
        elapsed=fold.clock()-start
        signatures=fold.sha256(json.dumps(maps,sort_keys=True).encode()).hexdigest()
    start=fold.clock()
    f,price=features(lib,w,[g],views(x,shift))
    h=search.ridge(f[0],y,5,.1)
    refit_s=fold.clock()-start
    assert torch.isfinite(h).all()
    result=dict(correct=scores,winner=winner,fit_s=elapsed,refit_s=refit_s,maps_sha=signatures,
                search_patch=costs,winner_patch=price)
    return result,dict(map=g,head=h)


def evaluate(q,r,n,lib,w,model,result,shift):
    start=fold.clock()
    f,price=features(lib,w,[model['map']],views(q,shift))
    pred=graph.predict(f[0],model['head']).argmax(1)
    elapsed=fold.clock()-start
    assert price==result['winner_patch']
    result.update(eval_s=elapsed,hits=int((pred==r).sum()),pred=pred.tolist())
    count=64*(4 if shift else 1)
    for i,name in enumerate(('structural_mac','dense_mac')):
        result[name]=dict(search=(count*n*result['search_patch'][i]+
            32*(ridge_mac(n*4//5,5)+(n//5)*192*5)) if lib else 0,
            refit=count*n*price[i]+ridge_mac(n,5),eval=len(q)*(count*price[i]+192*5))


@torch.no_grad()
def run(bank,manifest,take,config):
    replay=json.loads(Path('ze0/prefix.json').read_bytes())
    assert Path('ze0.done').is_file() and replay['records']==1100 and not replay['content_diffs']
    root=Path(config['root'])
    flat=root.name=='zf0'
    reference=Path('z41' if root.name=='zf2' else 'z40')
    plan=fold.read_plan(manifest)
    count=0
    for i in range(600):
        if flat and (i%2 or (i//24)%5):
            continue
        rec,src=state(reference,50+i)
        idx=count
        count+=1
        row={k:rec[k] for k in ('method','mode','task','seed','support','k','block','query_sha',
                               'support_sha','plan_sha','split')}
        if flat:
            row.update(method='flat_patch',mode='flat',seed=None)
            lib,w=None,None
        else:
            row.update({k:rec[k] for k in ('source','source_sha','table_sha','adapt_seed')})
            lib,w=src['lib'],src['w'].cuda()
            assert fold.table_sha(w)==row['table_sha']
            assert row['adapt_seed']==data.adapt_seed(row['task'],row['seed'],row['support'])
        first='shift' if (int(row['task'][1:])+(row['seed'] or 0)+row['support'])%2==0 else 'base'
        row.update(first=first)
        if fold.saved(root,idx,row):
            continue
        task=row['task']
        assert task in plan['blocks'][row['block']]['recipients'] and row['plan_sha']==fold.EXPECTED
        t=plan['tasks'][task]
        ids=t['support'][str(row['k'])][str(row['support'])]
        assert fold.hash_rows(ids)==row['support_sha'] and fold.hash_rows(t['query'])==row['query_sha']
        x,y=take(bank,manifest[task],ids)
        torch.cuda.reset_peak_memory_stats()
        models,runs={},{}
        for name in (['shift','base'] if first=='shift' else ['base','shift']):
            runs[name],models[name]=adapt(x,y,lib,w,row,name=='shift')
        assert runs['base']['maps_sha']==runs['shift']['maps_sha']
        q,r=take(bank,manifest[task],t['query'])
        for name,result in runs.items():
            evaluate(q,r,len(y),lib,w,models[name],result,name=='shift')
            models[name]['head']=models[name]['head'].cpu()
        if flat:
            old=json.loads(Path(f'zb0/{idx:05d}.json').read_bytes())
            assert all(row[k]==old[k] for k in ('task','support','k','support_sha','query_sha'))
            assert runs['base']['pred']==old['pool']['base']['pred']
        else:
            assert runs['base']['winner']==rec['log']['winner']
            assert runs['base']['correct']==rec['log']['correct'] and runs['base']['pred']==rec['pred']
            assert fold.table_sha(w)==row['table_sha']
        row.update(runs=runs,n=len(q),peak_bytes=torch.cuda.max_memory_allocated(),
                   seconds=sum(z['fit_s']+z['refit_s']+z['eval_s'] for z in runs.values()))
        fold.save(root,idx,dict(lib=lib,w=None if flat else w.cpu(),models=models),row)
    assert count==(60 if flat else 600)
    return dict(count=count,offsets=OFFSETS)
