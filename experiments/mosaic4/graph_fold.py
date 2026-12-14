"""Blocked transfer within CIFAR-100 source train, with no shared checkpoints."""
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
import data
import graph
import search


EXPECTED = '10a8b0a4b9b903611171f795f8f57410747a434e5735b7f7c3e0118a6790398c'


def hash_rows(groups):
    return sha256(json.dumps(groups,separators=(',',':')).encode('ascii')).hexdigest()


def table_sha(w):
    return sha256(w.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def read_plan(manifest,path=Path('source_fold.json')):
    buf = path.read_bytes()
    if sha256(buf).hexdigest()!=EXPECTED:
        raise ValueError('wrong source-fold plan')
    plan = json.loads(buf)
    names = [f'c{i:02}' for i in range(10)]
    assert sorted(plan['tasks'])==names
    assert len(plan['blocks'])==5
    for b,block in enumerate(plan['blocks']):
        assert block['block']==b and block['recipients']==names[2*b:2*b+2]
        assert block['donors']==names[:2*b]+names[2*b+2:]
        assert all(not v['id'] and not v['rgb'] for v in block['overlap'].values())
    used = set()
    for name in names:
        t,p = manifest[name],plan['tasks'][name]
        assert t['split']=='source' and t['dataset']=='c100'
        for split in ('fit','hold'):
            assert hash_rows(t[split])==p['sha256'][split]
            ids = [i for row in t[split] for i in row]
            assert used.isdisjoint(ids) and len(ids)==len(set(ids))
            used.update(ids)
        assert hash_rows(p['query'])==p['sha256']['query']
        for k in ('100','20'):
            for r in ('0','1','2'):
                rows = p['support'][k][r]
                assert hash_rows(rows)==p['sha256']['support'][k][r]
                assert rows==[v[:int(k)] for v in t['support'][r]]
        for c in range(5):
            sup = set().union(*(p['support']['100'][r][c] for r in ('0','1','2')))
            hold = t['hold'][c]
            query = hold+[i for i in t['fit'][c] if i not in sup][:190]
            assert len(query)==240 and sup.isdisjoint(query) and p['query'][c]==query
    return plan


def saved(folder,index,row):
    pt = folder/f'{index:05}.pt'
    path = pt.with_suffix('.json')
    if pt.exists() and path.exists():
        old = json.loads(path.read_text())
        if any(old.get(k)!=v for k,v in row.items()):
            raise ValueError(f'configuration mismatch {path}')
        if sha256(pt.read_bytes()).hexdigest()==old['sha256']:
            return old
    return None


def save(folder,index,state,row):
    import runner
    pt = folder/f'{index:05}.pt'
    temp = pt.with_suffix('.pt.tmp')
    torch.save(state,temp)
    temp.replace(pt)
    row.update(checkpoint=pt.as_posix(),sha256=sha256(pt.read_bytes()).hexdigest())
    runner.save(pt.with_suffix('.json'),row)
    return row


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def fit(folder,block,seed,mode,grow,tasks,plan):
    b = block['block']
    idx = 10*b+2*seed+int(grow)
    donors = block['donors']
    config = dict(mode=mode,grow=grow,steps=300,batch=64,population=16,pack=8)
    row = dict(method='fold_source',block=b,seed=seed,config=config,donors=donors,
               recipients=block['recipients'],plan_sha=EXPECTED,
               data_sha={t:{k:plan['tasks'][t]['sha256'][k] for k in ('fit','hold')} for t in donors})
    old = saved(folder,idx,row)
    if old:
        return old
    torch.cuda.reset_peak_memory_stats()
    row['start'] = time.time()
    start = clock()
    # fit_source is intentionally given only tensors belonging to these 8 donors.
    with torch.enable_grad():
        lib,w,h = search.fit_source(tasks,seed,tasks[0][0].device,**config)
    elapsed = clock()-start
    assert torch.isfinite(w).all()
    graph.validate(lib,w)
    for phase in h:
        assert len(phase['baseline'])==8
        if grow:
            for p in phase['proposals']:
                local = p['source_task']
                assert 0<=local<8
                p['donor'] = donors[local]
    row.update(log=h,table_sha=table_sha(w),seconds=elapsed,end=time.time(),
               peak_bytes=torch.cuda.max_memory_allocated())
    return save(folder,idx,dict(lib=lib,w=w.cpu()),row)


@torch.no_grad()
def run(bank,manifest,take,config):
    plan = read_plan(manifest)
    folder,mode = Path(config['root']),config['mode']
    assert mode in ('dag','spatial')
    saved_maps = 0
    for block in plan['blocks']:
        b = block['block']
        tasks = []
        for name in block['donors']:
            t = manifest[name]
            tasks.append((*take(bank,t,t['fit']),*take(bank,t,t['hold'])))
        for seed in range(5):
            for grow in (False,True):
                src = fit(folder,block,seed,mode,grow,tasks,plan)
                state = torch.load(src['checkpoint'],map_location='cpu',weights_only=True)
                lib,w = state['lib'],state['w'].to(tasks[0][0].device)
                assert table_sha(w)==src['table_sha']
                graph.validate(lib,w)
                for p,name in enumerate(block['recipients']):
                    t = manifest[name]
                    query = plan['tasks'][name]
                    q,r = take(bank,t,query['query'])
                    assert len(q)==1200
                    for u,k in enumerate((100,20)):
                        for rep in range(3):
                            idx = 50+(((((b*5+seed)*2+p)*2+u)*3+rep)*2+int(grow))
                            key = data.adapt_seed(name,seed,rep)
                            groups = query['support'][str(k)][str(rep)]
                            row = dict(method='fold_grow' if grow else 'fold_static',mode=mode,
                                       task=name,k=k,seed=seed,support=rep,block=b,
                                       source=src['checkpoint'],source_sha=src['sha256'],
                                       table_sha=src['table_sha'],split='source_fold',
                                       query_sha=hash_rows(query['query']),support_sha=hash_rows(groups),
                                       adapt_seed=key,plan_sha=EXPECTED)
                            if saved(folder,idx,row):
                                continue
                            x,y = take(bank,t,groups)
                            torch.cuda.reset_peak_memory_stats()
                            row['start'] = time.time()
                            tic = clock()
                            g,h,log = search.adapt(lib,w,x,y,5,key,mode,32,batch=256,pack=8,reg=.1)
                            fit_s = clock()-tic
                            pred = graph.predict(search.features(lib,w,[g],q)[0],h).argmax(1)
                            elapsed = clock()-tic
                            assert torch.isfinite(h).all() and table_sha(w)==src['table_sha']
                            log.update(fit_s=fit_s,eval_s=elapsed-fit_s,
                                       peak_bytes=torch.cuda.max_memory_allocated())
                            row.update(seconds=elapsed,end=time.time(),log=log,
                                       n=len(r),correct=int((pred==r).sum()),pred=pred.tolist())
                            save(folder,idx,dict(lib=lib,w=w.cpu(),map=g,head=h.cpu()),row)
                            saved_maps += 1
    return dict(mode=mode,count=saved_maps,total=650)

