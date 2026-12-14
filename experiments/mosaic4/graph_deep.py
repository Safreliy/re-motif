"""Validation on held-out source pairs: depth budget experiment.

An independent generator, not part of frozen confirmation. Shared plan across
all four arms, 5x60 updates, equal 32 proposals, quota of 8 promoted IDs.
"""
import random
import time
from pathlib import Path

import torch
import data
import graph
from graph_modes import Builder
from graph_fold import EXPECTED,read_plan,hash_rows,table_sha,clock,save,saved
import library
import search


def plan(seed,source=False):
    rng = random.Random(seed*37+742)
    shapes = [(1,2,1),(2,2,1),(3,2,1),(4,1,1),(4,3,1),(4,4,1),
              (4,4,2),(4,4,3),(4,4,4),(4,4,5)]
    # One eighth of transfer draws sample short paths (d<=2) to keep
    # second and later generations optional in both paired regimes.
    if not source and rng.randrange(8)==0:
        shapes = [s for s in shapes if s[-1]<=2]
    for _ in range(128):
        pending = [(i,) for i in range(48)]
        levels = [0]*48
        budget = rng.randrange(34,49)
        calls = []
        while budget:
            n,o,d = rng.choice(shapes)
            if 2*d-1>budget:
                d = 1
            budget -= 2*d-1
            choices = [i for i,h in enumerate(levels) if h+d<=12]
            args = []
            for _ in range(n):
                live = [a for a in pending if levels[a[0]]+d<=12]
                j = rng.choice(rng.choice(live)) if live and rng.random()<.75 else rng.choice(choices)
                args.append(j)
                pending = [a for a in pending if j not in a]
            lo = len(levels)
            levels.extend([max(levels[j] for j in args)+d]*o)
            pending.append(tuple(range(lo,lo+o-int(d>1))))
            calls.append((o,d,args))
        if len(pending)>48 or (source and not any(d==5 for _,d,_ in calls)):
            continue
        out = [rng.choice(a) for a in pending]
        out.extend(rng.randrange(len(levels)) for _ in range(48-len(out)))
        rng.shuffle(out)
        return calls,out
    raise ValueError('failed to draw a legal graph')


def check(lib,g):
    flat = graph.expand(lib,g)
    calls = len(flat['nodes'])
    mac = sum(graph.width(lib[k])*len(src) for k,src in flat['nodes'])
    depth = len(graph.levels(lib,flat))
    assert calls<=48 and depth<=12 and mac<=1024
    return dict(calls=calls,depth=depth,mac_patch=mac)


def make_map(lib,seed,source=False,forced=None):
    specs,out = plan(seed,source)
    b = Builder(lib,seed,False,forced)
    exposed = list(range(48))
    for j,(o,d,src) in enumerate(specs):
        args = [exposed[i] for i in src]
        exposed.extend(b.one(args,o) if d==1 else b.block(args,d,j))
    g = dict(n=48,nodes=b.nodes,out=[exposed[i] for i in out])
    check(lib,g)
    return g


def proposals(lib,maps,gen,key,count):
    offered = library.propose(lib,maps,gen,key,count,general=True)
    for a in offered:
        t = a['type']
        # Limit the extra branch to a single primitive. Duplicating a nested
        # parent would make the constant 2*d-1 call budget invalid.
        if gen>1 and a['op']=='duplicate':
            t['nodes'][1][0] = t['nodes'][-1][0]
            a['op'] = 'parallel_primitive'
        assert lib[t['nodes'][0][0]]['gen']==gen-1
        assert len(graph.expand(lib,t)['nodes'])<=2*gen+1
    return offered


def fit_source(tasks,seed,device,*,grow,rounds,phase_steps=60,batch=64,pack=8):
    assert rounds in (2,4)
    schedule = [0,3] if rounds==2 else [0,1,2,3]
    count,quota = 32//rounds,8//rounds
    lib,w = library.base(seed)
    w = w.to(device)
    maps = [make_map(lib,seed*1009+i,source=True) for i in range(len(tasks))]
    history = []
    for phase in range(5):
        # Even phases without a selection restart the temporary head and AdamW.
        stream = seed*100000+phase*1000+700
        w = search._train(lib,w,maps,tasks,phase_steps,batch,stream)
        if phase not in schedule:
            continue
        gen = len(history)+1
        key = seed*100000+700+(gen-1)*count
        baseline = search._score(lib,w,maps,tasks,pack)
        rank = sorted(range(len(tasks)),key=lambda i:-baseline[i][i])
        donors = rank[:max(1,len(tasks)//2)]
        if grow:
            offers = proposals(lib,[maps[i] for i in donors],gen,key,count)
            for a in offers:
                a['source_task'] = donors[a['source_task']]
        else:
            offers = [dict(op='static') for _ in range(count)]
        pool = lib+[a['type'] for a in offers] if grow else lib
        old = [make_map(lib,key+i,source=True) for i in range(count)]
        before = search._score(lib,w,old,tasks,pack)
        candidates = []
        for i,g in enumerate(old):
            if grow:
                g = make_map(pool,key+i,source=True,forced=len(lib)+i)
            else:
                rng = random.Random(key+i+20000)
                nodes = []
                for k,src in g['nodes']:
                    ids = [j for j,t in enumerate(lib) if t['n']==len(src)
                           and graph.width(t)==graph.width(lib[k])]
                    nodes.append([rng.choice(ids),src])
                g = dict(g,nodes=nodes)
            candidates.append(g)
        acc = search._score(pool,w,candidates,tasks,pack)
        for i,(g,a,scores) in enumerate(zip(candidates,offers,acc)):
            bits,mac = search._cost(pool,g)
            if grow:
                bits += search._cost(lib,a['type'])[0]
            value = sum(scores)/len(scores)-1e-6*bits-1e-5*mac
            b0,m0 = search._cost(lib,old[i])
            initial = sum(before[i])/len(tasks)
            calls = sum(k==len(lib)+i for k,_ in g['nodes']) if grow else 0
            assert not grow or calls>0
            a.update(original=before[i],initial_bits=b0,initial_mac=m0,delta=sum(scores)/len(scores)-initial,
                     delta_penalized=value-initial+1e-6*b0+1e-5*m0,placements=calls,scaffold_seed=key+i,
                     index=i,score=value,acc=scores,bits_proxy=bits,mac_patch=mac,accepted=False)
        winners,seen = [],set()
        for a in sorted(offers,key=lambda v:-v['score']):
            sig = repr(a.get('type',a['index']))
            if sig in seen:
                continue
            seen.add(sig)
            if len(winners)<quota:
                a['accepted'] = True
                if grow:
                    a['id'] = len(lib)
                    lib.append(a['type'])
                winners.append(a)
        assert len(winners)==quota
        maps = []
        for i in range(len(tasks)):
            a = winners[i%quota]
            g = candidates[a['index']]
            if grow:
                index = len(pool)-count+a['index']
                g = dict(g,nodes=[[a['id'] if k==index else k,src] for k,src in g['nodes']])
            maps.append(g)
        usage = [[sum(k==a.get('id') for k,_ in g['nodes']) for g in maps] for a in winners]
        history.append(dict(generation=gen,step=(phase+1)*phase_steps,baseline=baseline,
                            proposals=offers,distinct=len(seen),survivors=quota,training_usage=usage))
    graph.validate(lib,w)
    assert len(lib)==(72 if grow else 64)
    return lib,w,history


@torch.no_grad()
def adapt(lib,w,x,y,key):
    fit,hold = search.split(y,5)
    maps = [make_map(lib,key*1009+i) for i in range(32)]
    scores = []
    for i in range(0,32,8):
        f = search.features(lib,w,maps[i:i+8],x)
        h = search.ridge(f[:,fit],y[fit],5,.1)
        scores.append((graph.predict(f[:,hold],h).argmax(-1)==y[hold]).sum(1))
    correct = torch.cat(scores).tolist()
    winner = correct.index(max(correct))
    g = maps[winner]
    head = search.ridge(search.features(lib,w,[g],x)[0],y,5,.1)
    counts = [sum(lib[k]['gen']==j for k,_ in g['nodes']) for j in range(5)]
    return g,head,dict(winner=winner,correct=correct,n=len(hold),direct=counts,**check(lib,g))



def fit(folder,block,seed,mode,grow,tasks,plan,rounds):
    b = block['block']
    idx = (rounds//2-1)*50+10*b+2*seed+int(grow)
    donors = block['donors']
    config = dict(mode=mode,grow=grow,steps=300,batch=64,population=32//rounds,pack=8,rounds=rounds)
    row = dict(method='deep_source',rounds=rounds,mode=mode,block=b,seed=seed,config=config,donors=donors,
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
        lib,w,h = fit_source(tasks,seed,tasks[0][0].device,grow=grow,rounds=rounds)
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
    assert mode=='dag'
    saved_maps = 0
    for rounds in (2,4):
        for block in plan['blocks']:
            b = block['block']
            tasks = []
            for name in block['donors']:
                t = manifest[name]
                tasks.append((*take(bank,t,t['fit']),*take(bank,t,t['hold'])))
            for seed in range(5):
                for grow in (False,True):
                    src = fit(folder,block,seed,mode,grow,tasks,plan,rounds)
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
                                idx = 100+(rounds//2-1)*600+(((((b*5+seed)*2+p)*2+u)*3+rep)*2+int(grow))
                                key = data.adapt_seed(name,seed,rep)
                                groups = query['support'][str(k)][str(rep)]
                                row = dict(method='deep_grow' if grow else 'deep_static',mode=mode,rounds=rounds,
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
                                g,h,log = adapt(lib,w,x,y,key)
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
    return dict(mode=mode,count=saved_maps,total=1300)

