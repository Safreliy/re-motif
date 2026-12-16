"""Summarize the logged device intervals per phase without extrapolation."""
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics as st
from usage import account


def phase(name):
    if name.startswith("kv_"):
        return "kv"
    if name in ("a_probe","evo_probe","select_scale","release_benchmarks") or name.startswith("b_probe_") or name.startswith("profile_") or name.startswith("restore"):
        return "diagnostics"
    if name.startswith("large_"):
        return "large_lr" if "_197_" in name else "large"
    if name.startswith(("wall_","extra_wall_")):
        return "wall" if name.startswith("wall_") else "extra_wall"
    if name.endswith("_rep17"):
        return "replica"
    if name.endswith("_223"):
        return "pilots"
    if "_197_" in name:
        return "lr"
    if name.startswith(("freeze","reveal")):
        return "sealed"
    if name.endswith(("_101","_113","_127","_139","_151","_163")) and not name.startswith("extra_"):
        return "main"
    return "additional"


def measured(spans, samples):
    """Clip trapezoids to occupied intervals, keeping gaps longer than 5 s empty."""
    out=dict(covered_s=0.,busy_s=0.,energy_Wh=0.)
    vram=[]
    util=[]
    cursor=0
    for begin,end in spans:
        while cursor+1<len(samples) and samples[cursor+1][0]<=begin:
            cursor+=1
        for i in range(cursor,len(samples)-1):
            a,b=samples[i:i+2]
            if a[0]>=end:break
            delta=b[0]-a[0]
            if delta<=0: raise ValueError("invalid sample order")
            left,right=max(a[0],begin),min(b[0],end)
            if delta>5 or right<=left: continue
            dt=right-left
            center=(left-a[0]+dt/2)/delta
            out['covered_s']+=dt
            out['busy_s']+=dt*(a[1]+center*(b[1]-a[1]))/100
            out['energy_Wh']+=dt*(a[3]+center*(b[3]-a[3]))/3600
        for row in samples[cursor:]:
            if row[0]>end:break
            if row[0]>=begin:
                util.append(row[1])
                vram.append(row[2])
    out.update(max_device_MiB=max(vram,default=None),samples=len(vram),
               median_util=st.median(util) if util else None)
    if not out["covered_s"]:
        out.update(busy_s=None,energy_Wh=None)
    return out


def summary(raw):
    with (raw/'gpu.csv').open() as f:
        samples=[list(map(float,row)) for row in csv.reader(f) if row]
    usage=account(raw)
    groups={}
    for job in usage['jobs']:
        groups.setdefault(phase(job['name']),[]).append(job)
    rows=[]
    for k,jobs in groups.items():
        spans=[tuple(datetime.fromisoformat(j[t]).timestamp() for t in ['start','end']) for j in jobs]
        readings=measured(spans,samples)
        duration=sum(j['wall_s'] for j in jobs)
        if readings['covered_s']>duration+.0011*len(jobs):raise ValueError(k)
        rows.append(dict(group=k,jobs=len(jobs),first=jobs[0]['start'],last=jobs[-1]['end'],
                         wall_s=duration,train_s=sum(j.get('train_s',0) for j in jobs),
                         tokens=sum(j.get('tokens',0) for j in jobs),
                         peak_alloc=max(j.get('peak_alloc',0) for j in jobs),
                         included_probe_s=sum(j.get('probe_s_in_train',0) for j in jobs),
                         coverage_fraction=min(1.,readings['covered_s']/duration),**readings))
    return rows


if __name__=='__main__':
    print(json.dumps(summary(Path(__file__).resolve().parents[1]/'raw'),indent=2))
