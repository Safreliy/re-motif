"""Predeclared source-only nested prefixes dab0651."""
from gpu_mac import ridge as ridge_mac
import json
from pathlib import Path
import torch
import graph
import data
import graph_fold
import library
import search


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
        row={key:ref[key] for key in ('task','method','mode','seed','support','k','block','source',
             'source_sha','table_sha','query_sha','support_sha','adapt_seed','plan_sha','split')}
        row.update(reference=ref['checkpoint'])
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
        previous=Path('z42' if reference.name=='z40' else 'z43')
        baseline=json.loads((previous/f'{i:05d}.json').read_bytes())
        maps,scores,runs=[],[],{}
        tick=graph_fold.clock()
        fit,hold=search.split(y,5)
        for limit in (8,16,32,64,128):
            for start in range(len(maps),limit,8):
                group=[library.make_map(lib,seed*1009+j,mode) for j in range(start,start+8)]
                maps.extend(group)
                f=search.features(lib,w,group,x,256)
                h=search.ridge(f[:,fit],y[fit],5,.1)
                pred=graph.predict(f[:,hold],h).argmax(-1)
                scores.append((pred==y[hold]).sum(1))
            correct=torch.cat(scores).tolist()
            runs[str(limit)]=dict(winner=correct.index(max(correct)),fit_s=graph_fold.clock()-tick)
        row['maps_sha']=graph_fold.sha256(json.dumps(maps[:32],sort_keys=True).encode()).hexdigest()
        assert row['maps_sha']==baseline['maps_sha']
        assert correct[:32]==ref['log']['correct'] and runs['32']['winner']==ref['log']['winner']
        assert maps[runs['32']['winner']]==torch.load(ref['checkpoint'],map_location='cpu',weights_only=True)['map']
        signatures=[graph_fold.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest() for g in maps]
        mac=[64*sum(len(src)*graph.width(lib[a]) for a,src in graph.expand(lib,g)['nodes']) for g in maps]
        models={}
        for b,log in runs.items():
            j=log['winner']
            g=maps[j]
            tick=graph_fold.clock()
            h=search.ridge(search.features(lib,w,[g],x,256)[0],y,5,.1)
            log.update(refit_s=graph_fold.clock()-tick,unique=len(set(signatures[:int(b)])),
                       search_mac=len(y)*sum(mac[:int(b)])+int(b)*(ridge_mac(len(fit),5)+len(hold)*192*5),
                       refit_mac=len(y)*mac[j]+ridge_mac(len(y),5))
            models[b]=(g,h)
        q,r=take(bank,manifest[task],t['query'])
        for b,(g,h) in models.items():
            yhat=graph.predict(search.features(lib,w,[g],q)[0],h).argmax(1)
            runs[b].update(pred=yhat.tolist(),hits=(yhat==r).sum().item())
        assert runs['32']['pred']==ref['pred']
        assert graph_fold.table_sha(w)==ref['table_sha']
        row.update(correct=correct,prefixes=runs,n=len(q),map_sha=signatures,mac_per_image=mac,
                   seconds=runs['128']['fit_s']+sum(v['refit_s'] for v in runs.values()))
        g,h=models['128']
        graph_fold.save(folder,i,dict(lib=lib,w=w.cpu(),map=g,head=h.cpu()),row)
        count+=1
        if i%25==0:
            print(i)
    return dict(count=count,total=600)
