"""Timing plan 5c124cc. One packet beyond deadline is charged but never admitted."""
from pathlib import Path
import json
import torch
import data
import graph
import graph_fold as fold
import library
import runner
import search
from gpu_fold_exchange import state


def measured(lib,w,x,y,mode,key,limit):
    progress=[]
    maps=[]
    scores=[]
    choice=None
    accepted=0
    start=fold.clock()
    fit,hold=search.split(y,5)
    for base in range(0,32 if limit is None else 64,8):
        group=[library.make_map(lib,1009*key+j,mode) for j in range(base,base+8)]
        maps.extend(group)
        f=search.features(lib,w,group,x,batch=256)
        h=search.ridge(f[:,fit],y[fit],5,.1)
        pred=graph.predict(f[:,hold],h).argmax(-1)
        scores.extend((pred==y[hold]).sum(1).tolist())
        winner=scores.index(max(scores))
        elapsed=fold.clock()-start
        progress.append(elapsed)
        if limit is not None and elapsed>limit:
            break
        choice=winner
        accepted=len(maps)
    result=dict(pack_s=progress,correct=scores,accepted=accepted,winner=choice,limit_s=limit,
                fit_s=elapsed,overrun_s=0 if limit is None else max(0,elapsed-limit))
    return result,maps


def read(p):
    return json.loads(p.read_bytes())


def pair(reference,i,plan,bank,manifest,take):
    inputs=[]
    for a in (0,1):
        rec,m=state(reference,50+2*i+a)
        task,k,rep=rec['task'],rec['k'],rec['support']
        assert task in plan['blocks'][rec['block']]['recipients']
        t=plan['tasks'][task]
        ids=t['support'][str(k)][str(rep)]
        assert rec['plan_sha']==fold.EXPECTED and rec['split']=='source_fold'
        assert rec['adapt_seed']==data.adapt_seed(task,rec['seed'],rep)
        assert fold.hash_rows(ids)==rec['support_sha'] and fold.hash_rows(t['query'])==rec['query_sha']
        inputs.append((rec,m['lib'],m['w'].cuda()))
    assert all(inputs[0][0][k]==inputs[1][0][k] for k in
               ('mode','task','block','k','support','seed','adapt_seed','support_sha','query_sha'))
    return inputs,*take(bank,manifest[task],ids)


@torch.no_grad()
def run(bank,manifest,take,config):
    root=Path(config['root'])
    calibration=root.name=='za0'
    refs={'za0':['z40','z41'],'za1':['z40'],'za2':['z41']}[root.name]
    plan=fold.read_plan(manifest)
    count=0
    # Warm up both branches, both K for every architecture before any timed pairs.
    for name in refs:
        for i in (0,3):
            sides,x,y=pair(Path(name),i,plan,bank,manifest,take)
            for _ in range(2):
                for rec,lib,w in sides:
                    measured(lib,w,x,y,rec['mode'],rec['adapt_seed'],None)
    for offset,name in enumerate(refs):
        ref=Path(name)
        budget=Path('z70' if name=='z40' else 'z71')
        for i in range(300):
            paths=[root/f'{600*offset+2*i+a:05d}.json' for a in (0,1)]
            sides,x,y=pair(ref,i,plan,bank,manifest,take)
            rows=[]
            for a,(rec,lib,w) in enumerate(sides):
                row={k:rec[k] for k in ('mode','method','task','block','k','support','seed','source','source_sha',
                          'table_sha','split','support_sha','query_sha','adapt_seed','plan_sha')}
                assert rec['table_sha']==fold.table_sha(w)
                row['repeats']=[]
                rows.append(row)
            if all(p.exists() for p in paths):
                for path,row in zip(paths,rows):
                    prev=read(path)
                    assert all(prev[k]==v for k,v in row.items() if k!='repeats')
                    assert len(prev['repeats'])==(1 if calibration else 5)
                continue
            mode,k,task=row['mode'],row['k'],row['task']
            limit=None if calibration else config['limits'][mode][str(k)]
            runs=[]
            for rep in range(1 if calibration else 5):
                first=int((int(task[1:])+row['seed']+row['support']+rep)%2==0)
                for a in (first,1-first):
                    rec,lib,w=sides[a]
                    result,maps=measured(lib,w,x,y,mode,rec['adapt_seed'],limit)
                    result.update(repeat=rep,first=a==first)
                    rows[a]['repeats'].append(result)
                    runs.append((a,result,maps))
            checks=[read(budget/f'{2*i+a:05d}.json') for a in (0,1)]
            for a,result,maps in runs:
                digests=[fold.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest() for g in maps]
                assert digests==checks[a]['map_sha'][:len(maps)]
                assert result['correct']==checks[a]['correct'][:len(maps)]
                result.update(maps_sha=fold.sha256(json.dumps(maps,sort_keys=True).encode()).hexdigest())
            if not calibration:
                q,r=take(bank,manifest[task],plan['tasks'][task]['query'])
                for a,result,maps in runs:
                    _,lib,w=sides[a]
                    if result['winner'] is None:
                        result.update(hits=0,pred=[],refit_s=0)
                        continue
                    g=maps[result['winner']]
                    start=fold.clock()
                    h=search.ridge(search.features(lib,w,[g],x,256)[0],y,5,.1)
                    elapsed=fold.clock()-start
                    pred=graph.predict(search.features(lib,w,[g],q)[0],h).argmax(1)
                    result.update(hits=int((pred==r).sum()),pred=pred.tolist(),refit_s=elapsed)
            for a,path in enumerate(paths):
                assert rows[a]['table_sha']==fold.table_sha(sides[a][2])
                rows[a].update(n=0 if calibration else len(r),seconds=sum(
                    z['fit_s']+z.get('refit_s',0) for z in rows[a]['repeats']))
                runner.save(path,rows[a])
                count+=1
    return dict(count=count,total=600*len(refs))
