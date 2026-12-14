"""Independent inner-selection rerun on the held-out source-category supports."""
import json
from pathlib import Path
import torch
import graph
import data
import graph_fold
import library
import search


def cross_validate(lib,w,x,y,maps,five):
    n=len(y)
    k=n//5
    assert n==5*k and k%5==0
    splits=[]
    for j in (range(5) if five else (4,)):
        test=[i for i in range(n) if (i%k)//(k//5)==j]
        train=[i for i in range(n) if (i%k)//(k//5)!=j]
        splits.append((torch.tensor(train,device=x.device),torch.tensor(test,device=x.device)))
    pieces=[]
    for i in range(0,32,8):
        f=search.features(lib,w,maps[i:i+8],x,batch=256)
        scores=[]
        for fit,hold in splits:
            h=search.ridge(f[:,fit],y[fit],5,.1)
            pred=graph.predict(f[:,hold],h).argmax(-1)
            scores.append((pred==y[hold]).sum(1))
        pieces.append(torch.stack(scores))
    folds=torch.cat(pieces,dim=1)
    total=folds.sum(0).tolist()
    winner=total.index(max(total))
    log=dict(winner=winner,correct=total,n=n if five else n//5)
    if five:
        log['inner_folds']=folds.tolist()
    return log


@torch.no_grad()
def run(bank,manifest,take,config):
    folder=Path(config['root'])
    reference=Path(config['reference'])
    assert reference.name in ('z40','z41')
    assert reference.with_suffix('.done').exists()
    plan=graph_fold.read_plan(manifest)
    count=0
    for i in range(600):
        ref=json.loads((reference/f'{50+i:05d}.json').read_bytes())
        task=ref['task']
        assert ref['split']=='source_fold'
        assert task in plan['blocks'][ref['block']]['recipients']
        assert ref['plan_sha']==graph_fold.EXPECTED
        mode,rep,k=ref['mode'],ref['support'],ref['k']
        first='five' if (int(task[1:])+rep+ref['seed'])%2 else 'single'
        row={key:ref[key] for key in ('task','method','mode','seed','support','k','block','source',
             'source_sha','table_sha','query_sha','support_sha','adapt_seed','plan_sha','split')}
        row.update(first=first,reference=ref['checkpoint'])
        if graph_fold.saved(folder,i,row):
            continue
        pt=Path(ref['source'])
        assert graph_fold.sha256(pt.read_bytes()).hexdigest()==ref['source_sha']
        ck=torch.load(pt,map_location='cpu',weights_only=True)
        assert graph_fold.table_sha(ck['w'])==ref['table_sha']
        lib,w=ck['lib'],ck['w'].cuda()
        t=plan['tasks'][task]
        x,y=take(bank,manifest[task],t['support'][str(k)][str(rep)])
        seed=ref['adapt_seed']
        assert seed==data.adapt_seed(task,ref['seed'],rep)
        assert graph_fold.hash_rows(t['query'])==ref['query_sha']
        assert graph_fold.hash_rows(t['support'][str(k)][str(rep)])==ref['support_sha']
        maps=[library.make_map(lib,seed*1009+j,mode) for j in range(32)]
        row['maps_sha']=graph_fold.sha256(json.dumps(maps,sort_keys=True).encode()).hexdigest()
        runs={}
        models={}
        for name in (['five','single'] if first=='five' else ['single','five']):
            torch.cuda.reset_peak_memory_stats()
            tick=graph_fold.clock()
            log=cross_validate(lib,w,x,y,maps,name=='five')
            seconds=graph_fold.clock()-tick
            runs[name]=dict(log,fit_s=seconds,peak_bytes=torch.cuda.max_memory_allocated())
        for name in ('single','five'):
            g=maps[runs[name]['winner']]
            h=search.ridge(search.features(lib,w,[g],x,256)[0],y,5,.1)
            models[name]=(g,h)
        assert runs['single']['winner']==ref['log']['winner']
        assert runs['single']['correct']==ref['log']['correct']==runs['five']['inner_folds'][4]
        assert models['single'][0]==torch.load(ref['checkpoint'],map_location='cpu',weights_only=True)['map']
        q,r=take(bank,manifest[task],t['query'])
        for name,(g,h) in models.items():
            yhat=graph.predict(search.features(lib,w,[g],q)[0],h).argmax(1)
            runs[name].update(pred=yhat.tolist(),hits=(yhat==r).sum().item())
        assert runs['single']['pred']==ref['pred']
        assert graph_fold.table_sha(w)==ref['table_sha']
        row.update(single=runs['single'],five=runs['five'],n=len(q),seconds=sum(v['fit_s'] for v in runs.values()))
        g,h=models['five']
        graph_fold.save(folder,i,dict(lib=lib,w=w.cpu(),map=g,head=h.cpu()),row)
        count+=1
        if i%25==0:
            print(i)
    return dict(count=count,total=600)
