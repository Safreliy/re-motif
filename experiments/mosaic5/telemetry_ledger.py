"""Join chronologically ordered server timestamps and whole-GPU samples."""
import argparse
import json
import statistics
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def summarize(points):
    if not points:
        return {'samples':0}
    _,util,vram,watts,temp=zip(*points)
    return dict(samples=len(points),mean_gpu_pct=statistics.mean(util),peak_gpu_pct=max(util),
                peak_used_mib=max(vram),mean_w=statistics.mean(watts),peak_c=max(temp))


def ledger(root,monitor):
    points=load(monitor)
    assert len(points)>1 and all(len(t)==5 for t in points)
    diffs=[y[0]-x[0] for x,y in zip(points,points[1:])]
    assert min(diffs)>0
    first,last=points[0][0],points[-1][0]
    active=set()
    plans={}
    files=list(root.glob('*.done'))+list(root.glob('*.first_failure'))+list(root.glob('*.failed'))
    events=sorted(((f,load(f)) for f in files),key=lambda x:x[1]['start'])
    end=None
    seconds=0.
    for marker,info in events:
        start,stop=info['start'],info['end']
        if stop>last or start<first:
            if stop<first or start>last:
                continue
        assert end is None or start>=end,marker
        end=stop
        seconds+=max(0,min(last,stop)-max(first,start))
        ids=[i for i,p in enumerate(points) if start<=p[0]<stop]
        active.update(ids)
        name=marker.name.removesuffix('.done')
        rec=dict(start=start,end=stop,wall_s=stop-start,code=info['code'],
                 pid=info['pid'],**summarize([points[i] for i in ids]))
        if info['code']==0:
            rows=[load(p) for p in (root/name).glob('*.json') if p.name!="environment.json"]
            rows=[r for group in rows for r in (group if isinstance(group,list) else [group]) if isinstance(r,dict)]
            rec.update(records=len(rows),fit_s=sum(r.get('fit_s',0.) for r in rows),
                       inference_s=sum(r.get('inference_s',r.get('infer_s',0.)) for r in rows),
                       allocated_bytes=max([r.get('peak_bytes',0) for r in rows],default=0))
        plans[name]=rec
    return dict(monitor=monitor.name,first=first,last=last,span_s=last-first,
                median_interval_s=statistics.median(diffs),max_interval_s=max(diffs),
                over_5s=sum(x>5 for x in diffs),worker_wall_s=seconds,
                worker_wall_fraction=seconds/(last-first),
                all=summarize(points),during_plans=summarize([points[i] for i in sorted(active)]),
                outside_plans=summarize([p for i,p in enumerate(points) if i not in active]),plans=plans)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path)
    p.add_argument('monitor',type=Path)
    a=p.parse_args()
    print(json.dumps(ledger(a.runs,a.monitor),indent=2))
