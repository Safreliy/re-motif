"""Time-weighted monitoring and throughput. No imputation across missing periods."""
import json
import statistics
from pathlib import Path


def telemetry(samples,start,end):
    area = [0.]*4
    covered = low = 0
    for (t,*a),(u,*b) in zip(samples,samples[1:]):
        dt = min(end,u)-max(start,t)
        if dt<=0 or u-t>6:
            continue
        covered += dt
        low += dt * ((a[0]+b[0])/2<10)
        for i in range(4):
            area[i] += (a[i]+b[i])*.5*dt
    return dict(seconds=end-start,observed=covered,coverage=covered/(end-start),
                below10_s=low,means=[v/covered if covered else None for v in area])


def summarize(records):
    groups = {}
    for rec in records:
        groups.setdefault((rec['method'],rec['k']),[]).append(rec)
    for (method,k),rows in sorted(groups.items()):
        yield dict(method=method,k=k,count=len(rows),
                   accuracy=statistics.mean(x['correct']/x['n'] for x in rows),
                   seconds=sum(x['seconds'] for x in rows),
                   median_s=statistics.median(x['seconds'] for x in rows),
                   peak_mib=max(x['log']['peak_bytes'] for x in rows)/2**20)


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    samples = sorted(r for p in root.glob('monitor_*.json') for r in json.loads(p.read_bytes()))
    print(telemetry(samples,samples[0][0],samples[-1][0]))
    for p in sorted(root.glob('*.done')):
        window = json.loads(p.read_bytes())
        rows = [json.loads(f.read_bytes()) for f in sorted((root/p.stem).glob('[0-9]*.json'))]
        if p.with_suffix('.jsonl').exists():
            rows=[json.loads(line) for line in p.with_suffix('.jsonl').read_text().splitlines()]
        intervals=[window]
        if p.with_suffix('.first_failure').exists():
            intervals.insert(0,json.loads(p.with_suffix('.first_failure').read_bytes()))
        for event in intervals:
            print(p.stem,event['code'],telemetry(samples,event['start'],event['end']))
        for r in summarize(r for r in rows if isinstance(r.get('correct'),int)):
            print(r)
