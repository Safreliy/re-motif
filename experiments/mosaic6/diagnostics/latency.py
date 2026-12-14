"""Operator queue entry. Resident FP32 latency, one real fixed RGB support, no fitting."""
import json
import sys
import time
from pathlib import Path
from statistics import median


def plan_from(jobs, task='c12'):
    """Select one representative per inference graph, independent of accuracy."""
    chosen = {}
    for j in jobs:
        if j['seed']!=0 or j['k']!=20 or j['task']!=task:
            continue
        if j['order'] not in (-1,0):
            continue
        inner=j['inner']
        rank = (j['method'] not in ('growth','cnn'), j['order']!=-1, j['name'])
        if inner not in chosen or rank<chosen[inner][0]:
            chosen[inner] = (rank,j['name'])
    if not chosen:
        raise ValueError('no latency jobs')
    return dict(entry='latency.py', task=task, k=20, seed=0, warm=20, repeats=30,
                jobs=[dict(name=chosen[k][1],inner=k) for k in sorted(chosen)])


def profile(methods, batches, warm, repeats, synchronize):
    """Alternate model order. Each row occupies every rank exactly once per batch."""
    if len(methods)==0 or len(set(methods))!=len(methods) or repeats<1 or warm<1:
        raise ValueError('bad timing setup')
    labels=list(methods)
    results={}
    for batch,x in batches.items():
        series={k:[] for k in labels}
        for f in methods.values():
            for _ in range(warm):
                f(x)
            synchronize()
        for i in range(len(labels)):
            for name in labels[i:]+labels[:i]:
                f=methods[name]
                for _ in range(3):
                    f(x)
                synchronize()
                start=time.perf_counter_ns()
                for _ in range(repeats):
                    f(x)
                    if batch==1:
                        synchronize()
                if batch!=1:
                    synchronize()
                series[name].append((time.perf_counter_ns()-start)/1e6/repeats)
        results[str(batch)]={name:dict(ms=median(ms),samples_ms=ms,images_s=batch*1000/median(ms))
                             for name,ms in series.items()}
    return results


def evaluate(plan):
    from trainer import (torch, tasks, protocol, subset, controls, factory, digest, environment,
                         save, sha)
    environment(plan)
    cfg=json.loads(plan.read_bytes())
    task=cfg['task']
    rows=protocol.ids(tasks,task,cfg['k'],cfg['seed'])
    x,_,ids=subset(task,rows)
    order=list(range(len(x)))
    # Interleave classes; include the same images in every method.
    n=cfg['k']
    order.sort(key=lambda i:(i%n,i//n))
    x=x[order].contiguous()
    methods,records={},{}
    for job in cfg['jobs']:
        name,inner=job['name'],job['inner']
        path=Path(name+'.pt')
        meta=json.loads(Path(name+'.json').read_bytes())
        if (inner in methods or digest(path)!=meta['pt_sha'] or meta['inner']!=inner
                or meta['task']!=task or meta['k']!=cfg['k'] or meta['seed']!=cfg['seed']):
            raise ValueError('checkpoint mismatch '+name)
        state=torch.load(path,map_location='cpu',weights_only=True)['model']
        if inner=='cnn':
            m=controls.cnn(len(rows)).cuda().to(memory_format=torch.channels_last).eval()
            m.load_state_dict(state)
            methods[inner]=m
        else:
            m=factory(inner).restore(state).cuda().eval()
            if next(reversed(m.tasks))!=task:
                raise ValueError('latency expects current task')
            methods[inner]=lambda batch,m=m:m(batch,task)
        records[inner]=dict(name=name,pt_sha=meta['pt_sha'],params=sum(p.numel() for p in m.parameters()))
    batches={b:x[:b] for b in (1,64)}
    with torch.inference_mode():
        for key,f in methods.items():
            ref=f(batches[64])
            if not torch.isfinite(ref).all():
                raise ValueError('non-finite logits')
            records[key]['logits_sha']=sha(ref.cpu().numpy().tobytes())
            records[key]['first_diff']=float((f(batches[1])-ref[:1]).abs().max())
        summary=profile(methods,batches,cfg['warm'],cfg['repeats'],torch.cuda.synchronize)
        for key,f in methods.items():
            if records[key]['logits_sha']!=sha(f(batches[64]).cpu().numpy().tobytes()):
                raise ValueError('eval changed logits')
    result=dict(config=cfg,ids=ids[order[:64]].tolist(),models=records,timings=summary,
                torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    save(plan.with_suffix('.json'),result)
    print({b:{k:round(v['ms'],4) for k,v in row.items()} for b,row in summary.items()})


if __name__=='__main__':
    if sys.argv[1]=='--make':
        rows=[r for path in sys.argv[3:] for r in json.loads(Path(path).read_bytes())['jobs']]
        Path(sys.argv[2]).write_bytes(json.dumps(plan_from(rows),indent=1).encode())
    else:
        evaluate(Path(sys.argv[1]))
