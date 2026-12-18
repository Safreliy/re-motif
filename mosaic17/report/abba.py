"""Independent verification of the initial full GPU benchmark from raw durations."""
from itertools import product
import json
from math import isclose, isfinite
from random import Random
from statistics import median

PAIRS = [('stock+graph','views+graph'), ('stock','views+graph'),
         ('views','views+graph'), ('views','pack'), ('pack','fusion')]
LIMITS = {'bf16': (.03,.10,.35), 'fp32': (.0001,.001,.03)}
ITERS = {'train':6, 'prefill':12, 'decode':64}


def require(ok, key):
    if not ok:
        raise ValueError(f'Invalid ABBA evidence: {key}')


def interval(series):
    rng = Random(170704)
    draws = sorted(median(rng.choices(series,k=len(series))) for _ in range(4000))
    return median(series), draws[99], draws[3899]


def rates(r):
    samples = r['samples']
    require([s['side'] for s in samples] == list('ABBA'), 'order')
    tokens = r['batch'] * (1 if r['mode']=='decode' else 512)
    observed = []
    for s in samples:
        require(s['iterations']==ITERS[r['mode']] and 0<s['seconds']<float('inf'), 'duration')
        speed = tokens*s['iterations']/s['seconds']
        require(isclose(speed,s['tok_s'],rel_tol=1e-12), 'throughput')
        observed.append(speed)
    a,b,c,d = observed
    return (a+d)/2, (b+c)/2, (b+c)/(a+d)


def verify(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()]
    if not rows or rows[-1]['kind']!='end':
        return None
    require(rows[0]['kind']=='config' and rows[0]['seed']==170704, 'config')
    pairs,modes,batches,types,count = PAIRS,ITERS,[16,1],LIMITS,7
    if path.stem.startswith(('repeat','extra')):
        args = rows[0]['args']
        modes,batches,types,count = (args[k] for k in ('modes','batches','precisions','blocks'))
        pairs = ([('stock+graph','fusion+graph')] if path.stem=='repeatfusion' else
                 PAIRS[:1] if path.stem.startswith('repeat') and path.stem!='repeatfusion1' else
                 [('stock+graph','fusion+graph'),('views+graph','fusion+graph')])
        require(args['pairs']==[list(p) for p in pairs] and count in (7,21), 'supplemental design')
    checks, blocks, summaries, maxima = set(), {}, {}, {}
    for r in rows:
        kind = r['kind']
        if kind not in ('check','abba','summary'):
            continue
        base = r['mode'],r['batch'],r['precision']
        if kind=='check':
            key = (*base,r['path'])
            require(key not in checks and r['passed'],key)
            checks.add(key)
            names = ['logits','grad','delta'] if base[0]=='train' else ['logits']
            for name,limit in zip(names,LIMITS[base[2]]):
                m = r['metrics'][name]
                require(m['limit']==limit and 0<=m['relative']<=limit and
                        isfinite(m['max_abs']) and m['max_abs']>=0,key)
                k = base[2],name
                maxima[k] = max(maxima.get(k,0),m['relative'])
            continue
        key = (*base,r['A_path'],r['B_path'])
        samples = blocks.setdefault(key,[])
        if kind=='abba':
            require(r['block']==len(samples) and key not in summaries,key)
            samples.append(rates(r))
            continue
        require(key not in summaries and r['complete'] and r['blocks']==len(samples)==count,key)
        for name,series in zip(('A','B','ratio'),zip(*samples)):
            calc = interval(series)
            require(all(isclose(a,b,rel_tol=1e-12) for a,b in zip(calc,r[name]))
                    and len(r[name])==3,key)
        summaries[key] = calc
    cases = list(product(modes,batches,types))
    require(set(blocks)==set(summaries)=={(*c,*p) for c in cases for p in pairs},'coverage')
    require(checks=={(*c,p) for c in product(modes,batches,LIMITS) for pair in pairs for p in pair},'checks')
    return summaries,maxima


if __name__=='__main__':
    from pathlib import Path
    import sys
    results,maxima = verify(Path(sys.argv[1]))
    print(len(results),maxima)
    for key,values in results.items():
        if key[3:]==PAIRS[0]:
            print(key, values)
