"""Summarize measured GPU time and memory, counting each task batch once."""
import gzip
import json
from pathlib import Path
from statistics import median, quantiles
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'/'operator'


def summary(values):
    q1,_,q3 = quantiles(values,n=4,method='inclusive')
    return dict(n=len(values),median=median(values),q1=q1,q3=q3)


def batches(queue):
    seen = set()
    for line in gzip.open(ROOT/queue/'logs.jsonl.gz'):
        row = json.loads(line)
        name = row['config']['id']
        if name not in seen:
            seen.add(name)
            yield row


def rates(rows):
    shape = {(r['steps'],r['batch_tasks'],r['batch']) for r in rows}
    assert len(shape)==1
    steps,t,b = shape.pop()
    return dict(steps=steps,tasks=t,batch=b,
                seconds=summary([r['train_s'] for r in rows]),
                allocated_peak_mb=summary([r['peak_mb'] for r in rows]),
                extra_peak_mb=summary([r['peak_mb']-r['allocated_mb'] for r in rows]))


def inference(rows):
    stats = [r['stats'] for r in rows]
    t = rows[0]['batch_tasks']
    n = stats[0]['mac']
    dense = stats[0].get('dense_mac',n)
    timed = {}
    for field in ['assembly','1','32','256']:
        if field not in stats[0]:
            continue
        raw = [block for s in stats for block in s[field]['ms']]
        timed[field] = dict(ms=summary(raw),peak_bytes=max(s[field]['peak_bytes'] for s in stats))
        if field!='assembly':
            timed[field]['us_per_image'] = median(raw)*1000/(int(field)*t)
    return dict(tasks=t,logical_mac=n,executed_mac=dense,bench=timed)


def measurements():
    result = {}
    for queue in ('main','controls'):
        if not (ROOT/queue/'summary.json').exists():
            continue
        by_method = defaultdict(list)
        for row in batches(queue):
            if queue=='controls' and row['config'].get('family')!='control':
                continue
            by_method[row['method']].append(row)
        for method,rows in by_method.items():
            src = [r for r in rows if r['phase']=='source']
            test = [r for r in rows if r['phase']=='test' and r['shot']==20]
            bench = [r for r in test if r['config']['bench']]
            result[method] = dict(adapt=rates(test))
            if src:
                result[method]['source'] = rates(src)
            if bench:
                result[method]['inference'] = inference(bench)
    return result


if __name__=='__main__':
    print(json.dumps(measurements(),indent=1))
