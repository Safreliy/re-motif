"""Read one complete calibration and generate full-precision numeric plans for review."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse
import json
import statistics


def limits(rows):
    samples=defaultdict(list)
    order=defaultdict(Counter)
    keys=set()
    for row in rows:
        key=tuple(row[k] for k in ('mode','k','method','seed','support','task'))
        assert key not in keys
        keys.add(key)
        run,=row['repeats']
        assert run['limit_s'] is None and run['accepted']==32
        assert run['pack_s'][-1]==run['fit_s']>0 and len(run['pack_s'])==4
        assert 'hits' not in run and 'pred' not in run
        samples[key[:3]].append(run['fit_s'])
        order[key[:3]][run['first']]+=1
    assert len(keys)==1200
    values={}
    for mode in ('dag','spatial'):
        values[mode]={}
        for k in (20,100):
            times=[]
            for m in ('fold_static','fold_grow'):
                key=(mode,k,m)
                assert len(samples[key])==150 and order[key]=={True:75,False:75}
                times.append(statistics.median(samples[key]))
            values[mode][str(k)]=min(times)
    return values


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    read=lambda path:json.loads(path.read_bytes())
    plan=read(a.raw/'za0.plan')
    values=limits(read(row) for row in sorted((a.raw/'za0').glob('[0-9]*.json')))
    print(json.dumps(values,indent=2))
    for name in ('za1','za2'):
        plan['prefix']=dict(root=name,limits=values)
        (a.dest/f'{name}.ready').write_text(json.dumps(plan))
