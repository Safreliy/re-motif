"""Hold-out diagnostics, independent of configuration selection."""
import json
from pathlib import Path
import torch
import data
import graph
import library
import search


@torch.no_grad()
def prefix(bank,manifest,take,series):
    if isinstance(series,dict) and series.get("root") in ("z70","z71"):
        from gpu_fold_budget import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root") in ("z80","z81"):
        from gpu_fold_exchange import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root") in ("za0","za1","za2"):
        from gpu_deadline import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root")=="z90":
        from graph_deep import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root") in ("zb0","zb1","zb2"):
        from gpu_pool import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root","").startswith("zc"):
        from gpu_learning_curve import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root")=="zd0":
        from graph_deep_gpu import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root")=="ze0":
        from gpu_reproduce import run
        return run(series)
    if isinstance(series,dict) and series.get("root") in ("zf0","zf1","zf2"):
        from gpu_shift import run
        return run(bank,manifest,take,series)
    if series=="compiler":
        from gpu_compiler import compare
        return compare(bank,manifest,take)
    if isinstance(series,dict) and series.get("root") in ("z42","z43"):
        from gpu_fold_selection import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root")=="z30":
        from graph_factor import run
        return run(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root") in ("z40","z41"):
        from graph_fold import run
        return run(bank,manifest,take,series)
    if series=="permutation":
        from gpu_invariance import evaluate
        return evaluate(bank,manifest,take)
    if isinstance(series,dict) and series.get("diagnostic")=="timing":
        from gpu_timing import calibrate
        return calibrate(bank,manifest,take,series)
    if isinstance(series,dict) and series.get("root") in ("i01","x02","x03"):
        from iii_rgb import run
        return run(bank,manifest,take,series)
    if series=="rtx2":
        from replay_extra import replay
        return replay(bank,manifest,take)
    if series=="rtx":
        from replay_rtx import replay
        return replay(bank,manifest,take)
    if series=="fivefold":
        from gpu_folds import evaluate
        return evaluate(bank,manifest,take)
    rows=[]
    for folder,mode in series:
        for path in sorted(Path(folder).glob('[0-9]*.json')):
            row=json.loads(path.read_bytes())
            if row['method'] not in ('free_static','free_grow'):
                continue
            assert row['split']=='validation'
            task=manifest[row['task']]
            assert task['split']=='validation'
            xt,yt=take(bank,task,task['hold'])
            x,y=take(bank,task,[r[:row['k']] for r in task['support'][str(row['support'])]])
            ck=torch.load(row['source'],weights_only=True)
            lib,w=ck['lib'],ck['w'].cuda()
            seed=data.adapt_seed(row['task'],row['seed'],row['support'])
            reg=row['adapt'].get('reg',.1)
            counts=[]
            for i in range(0,32,8):
                maps=[library.make_map(lib,seed*1009+j,mode) for j in range(i,i+8)]
                program=graph.Program(lib,maps).cuda()
                f=torch.cat([program(b,w) for b in x.split(256)],dim=1)
                h=search.ridge(f,y,5,reg)
                ft=torch.cat([program(b,w) for b in xt.split(256)],dim=1)
                pred=graph.predict(ft,h).argmax(-1)
                counts.extend((pred==yt).sum(1).tolist())
            out={k:row[k] for k in ('method','task','seed','support','k','checkpoint','correct')}
            out.update(inner=row['log']['correct'],outer=counts,n_inner=row['log']['n'],
                       n_outer=len(yt),winner=row['log']['winner'])
            rows.append(out)
            print(path,counts[out['winner']],out['correct'])
    return rows


@torch.no_grad()
def latency(bank,manifest,take):
    """Measure throughput including normalization, excluding host transfers and model loading."""
    import controls
    import time
    rows=[]
    rows_by_class=[r[:200] for r in manifest['c00']['fit']]
    raw=bank['c100']['train'][[j for r in rows_by_class for j in r]]
    raw=(raw*127.5+127.5).round().byte()
    for name in ['a01/00000','a01/00001','a03/00000','b02/00000','b02/00001',
                 'b02/00007','b02/00009','f02/00000','g02/00000']:
        meta=json.loads(Path(name+'.json').read_bytes())
        ck=torch.load(name+'.pt',map_location='cuda',weights_only=True)
        method=meta['method']
        t=time.perf_counter()
        if 'lib' in ck:
            p=graph.Program(ck['lib'],[ck['map']]).cuda()
            def apply(x):
                return graph.predict(p(x,ck['w'])[0],ck['head'])
        elif method=='cnn':
            apply=controls.cnn(5).cuda().to(memory_format=torch.channels_last).eval()
            apply.load_state_dict(ck['state_dict'])
        elif method=='linear_q4':
            def apply(x):
                return controls.predict_q4(x,**ck['state_dict'])
        else:
            def apply(x):
                return graph.predict(controls.flat_features(x),ck['state_dict']['head'])
        torch.cuda.synchronize()
        init=time.perf_counter()-t
        for batch in (1,32,128,512):
            a=raw[:batch]
            def step():
                return apply((a.float()-127.5)/127.5).argmax(1)
            stream=torch.cuda.Stream()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with torch.cuda.stream(stream):
                for _ in range(10):
                    gold=step()
            torch.cuda.synchronize()
            for capture in (False,True):
                tick=time.perf_counter()
                if capture:
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream):
                        out=step()
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(out,gold)
                    run=g.replay
                else:
                    run=step
                setup=time.perf_counter()-tick
                reps=max(32,512//int(batch**.5))
                times=[]
                for _ in range(5):
                    tick=time.perf_counter()
                    for i in range(reps):
                        run()
                    torch.cuda.synchronize()
                    times.append(time.perf_counter()-tick)
                rows.append(dict(checkpoint=name,method=method,batch=batch,init_s=init,
                                 capture=capture,setup_s=setup,iterations=reps,runs_s=times,
                                 peak_bytes=torch.cuda.max_memory_allocated(),
                                 images_s=batch*reps/sorted(times)[2]))
                if capture:
                    del g,out,run
            print(name,batch,rows[-1]['images_s'])
    return rows
