"""Train-only attribution study. Does not read, inspect, or score test tasks."""
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import data
import graph
import graph_lineage
import graph_modes
import library
import search


def table_sha(w):
    return hashlib.sha256(w.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def source(folder,index):
    path = Path(folder)/f'{index:05}.json'
    row = json.loads(path.read_text())
    assert row['seed']==index//2 and row['config']['grow']==bool(index%2)
    assert row['config']['steps']==300 and row['config']['population']==16
    return row,graph_lineage.load_checkpoint(Path('.'),row)


@torch.enable_grad()
def replay(tasks,seed,mode,history,trained,lib):
    """Use recorded source decisions, replaying the first 200/300 updates."""
    dev = tasks[0][0].device
    base,w = library.base(seed)
    assert lib[:64]==base
    initial = [library.make_map(base,seed*1009+i,mode) for i in range(len(tasks))]
    w1 = search._train(base,w.to(dev),initial,tasks,100,64,seed*100000+700)
    first = [g for phase,i,g in trained if phase==1]
    w2 = search._train(lib[:68],w1,first,tasks,100,64,seed*100000+1700)
    proposals = history['proposals']
    assert [a['index'] for a in proposals]==list(range(16))
    pool = lib[:68]+[a['type'] for a in proposals]
    candidates = [graph_modes.make_map(pool,a['scaffold_seed'],mode,forced=68+i,source=True)
                  for i,a in enumerate(proposals)]
    scores = search._score(pool,w2,candidates,tasks,8)
    recomputed = [sum(s)/len(s)-1e-6*a['bits_proxy']-1e-5*a['mac_patch']
                  for a,s in zip(proposals,scores)]
    differences = [abs(x-y) for a,s in zip(proposals,scores) for x,y in zip(a['acc'],s)]
    chosen,seen = [],set()
    for i in sorted(range(16),key=lambda i:-recomputed[i]):
        key = json.dumps(proposals[i]['type'],sort_keys=True)
        if key not in seen and len(chosen)<4:
            chosen.append(i)
        seen.add(key)
    # This replay of phase 3 only checks drift. No control uses its weights.
    last = [g for phase,i,g in trained if phase==2]
    w3 = search._train(lib,w2,last,tasks,100,64,seed*100000+2700)
    return w2,w3,dict(replay_top=chosen,replay_score=recomputed,
                      replay_score_error=max(abs(a['score']-v) for a,v in zip(proposals,recomputed)),
                      replay_max_error=max(differences),different=sum(v>1e-7 for v in differences))


def quartets(seed,history,lib):
    proposals = history['proposals']
    top = [a['index'] for a in sorted(proposals,key=lambda a:a.get('id',1<<20)) if a['accepted']]
    rand = random.Random(474100+seed).sample(range(16),4)
    assert [proposals[i]['type'] for i in top]==lib[68:]
    alt = lib[:68]+[proposals[i]['type'] for i in rand]
    assert len({json.dumps(t,sort_keys=True) for t in alt[68:]})==4
    return alt,dict(top=top,random=rand,intersection=sorted(set(rand)&set(top)),
                    shared_same_slot=sum(i==j for i,j in zip(top,rand)),
                    top_scores=[proposals[i]['score'] for i in top],
                    random_scores=[proposals[i]['score'] for i in rand])


def controls(tasks,seed,mode):
    folder = {'spatial':'f01','dag':'h01'}[mode]
    sr,static = source(folder,2*seed)
    gr,grown = source(folder,2*seed+1)
    assert sr['config']['mode']==gr['config']['mode']==mode
    lib,_,trained = graph_lineage.rebuild(gr)
    assert lib==grown['lib'] and static['lib']==lib[:64]
    assert static['w'].shape==grown['w'].shape==(192,5)
    dev = tasks[0][0].device
    ws,wg = static['w'].to(dev),grown['w'].to(dev)
    for matrix in (ws,wg):
        graph.validate(lib,matrix)
        assert torch.isfinite(matrix).all()
    h = gr['log'][1]
    alt,log = quartets(seed,h,lib)
    mid,reproduced,extra = replay(tasks,seed,mode,h,trained,lib)
    graph.validate(alt,mid)
    assert torch.isfinite(mid).all()
    log.update(extra,source_sha=[sr['sha256'],gr['sha256']],
               static_sha=table_sha(ws),grown_sha=table_sha(wg),pre_sha=table_sha(mid),
               replay_final_sha=table_sha(reproduced),
               final_max_error=float((wg-reproduced).abs().max()))
    cases = dict(top4=(lib,mid),random4=(alt,mid),
                 static_static=(static['lib'],ws),grow_grow=(lib,wg))
    if log['static_sha']!=log['grown_sha']:
        cases.update(static_grow=(static['lib'],wg),grow_static=(lib,ws))
    return cases,log


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def run(bank,manifest,take,config):
    import runner
    root = Path(config['root'])
    # Positive whitelist of train-only source and validation categories.
    tasks = []
    for i in range(10):
        t = manifest[f'c{i:02}']
        tasks.append((*take(bank,t,t['fit']),*take(bank,t,t['hold'])))
    count = 0
    cache = {}
    failed = []
    for m,mode in enumerate(('spatial','dag')):
        for seed in range(5):
            start = clock()
            cases,info = controls(tasks,seed,mode)
            cache[m,seed] = cases,info,clock()-start
            # Do not inspect validation if source selection has drifted.
            if (info['different'] or info['replay_score_error']>1e-7 or
                    info['top']!=info['replay_top']):
                failed.append(dict(mode=mode,seed=seed,info=info))
    if failed:
        return dict(count=0,source_drift=failed)
    for m,mode in enumerate(('spatial','dag')):
        for seed in range(5):
            cases,info,replay_seconds = cache[m,seed]
            for rep in range(3):
                for i,task in enumerate(('c10','c11')):
                    t = manifest[task]
                    x,y = take(bank,t,[v[:100] for v in t['support'][str(rep)]])
                    q,r = take(bank,t,t['hold'])
                    key = data.adapt_seed(task,seed,rep)
                    for j,(case,(lib,w)) in enumerate(cases.items()):
                        index = (((m*5+seed)*3+rep)*2+i)*6+j
                        path = root/f'{index:05}.json'
                        pt = path.with_suffix('.pt')
                        row = dict(mode=mode,seed=seed,support=rep,task=task,case=case,
                                   method='factor_'+case,k=100,split='validation')
                        if path.exists() and pt.exists():
                            old = json.loads(path.read_text())
                            assert all(old[k]==v for k,v in row.items())
                            if old['sha256']==hashlib.sha256(pt.read_bytes()).hexdigest():
                                continue
                        torch.cuda.reset_peak_memory_stats()
                        row['start'] = time.time()
                        tic = clock()
                        g,h,log = search.adapt(lib,w,x,y,5,key,mode,32,batch=256,pack=8,reg=.1)
                        fit_s = clock()-tic
                        pred = graph.predict(search.features(lib,w,[g],q)[0],h).argmax(1)
                        seconds = clock()-tic
                        assert torch.isfinite(h).all()
                        log.update(peak_bytes=torch.cuda.max_memory_allocated(),fit_s=fit_s,
                                   eval_s=seconds-fit_s,table_sha=table_sha(w),source=info,
                                   replay_s_per_seed=replay_seconds,adapt_seed=key)
                        tmp = path.with_suffix('.pt.tmp')
                        torch.save(dict(lib=lib,w=w.cpu(),map=g,head=h.cpu()),tmp)
                        tmp.replace(pt)
                        row.update(checkpoint=pt.as_posix(),sha256=hashlib.sha256(pt.read_bytes()).hexdigest(),
                                   seconds=seconds,end=time.time(),correct=int((pred==r).sum()),
                                   n=len(r),pred=pred.tolist(),log=log)
                        runner.save(path,row)
                        count += 1
    return dict(count=count)

