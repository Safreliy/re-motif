"""Source-only timing analysis. All pairs concern five-class tasks."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'


def describe(xs):
    xs=sorted(xs)
    ix=.9*(len(xs)-1)
    lo,hi=math.floor(ix),math.ceil(ix)
    return dict(n=len(xs),median=statistics.median(xs),p90=xs[lo]+(ix-lo)*(xs[hi]-xs[lo]))


def summarize(rows):
    blocks=defaultdict(dict)
    for row in rows:
        key=row['mode'],row['k'],row['candidates']
        pair=row['task'],row['seed'],row['support']
        data=blocks[key].setdefault(pair,{})
        assert row['task'] in [f'c{i:02d}' for i in range(10)]
        assert row['grow'] not in data and row['seconds']>0
        assert row['images']==(row['candidates']+1)*row['k']*5
        data[row['grow']]=row
    results=[]
    for (mode,k,n),pairs in sorted(blocks.items()):
        assert len(pairs)==150
        assert all(r[False]['first']!=r[True]['first'] for r in pairs.values())
        assert Counter(r[True]['first'] for r in pairs.values())=={True:75,False:75}
        a=[r[False]['seconds'] for r in pairs.values()]
        b=[r[True]['seconds'] for r in pairs.values()]
        ratios=[g/s for g,s in zip(b,a)]
        results.append(dict(mode=mode,k=k,candidates=n,classes=5,static_s=describe(a),
                            grow_s=describe(b),paired_grow_over_static=describe(ratios),
                            grow_faster=sum(t<1 for t in ratios),total_ratio=sum(b)/sum(a)))
    return results


if __name__=='__main__':
    all_rows=[r for i in range(1,5) for r in json.loads((ROOT/f'y0{i}/prefix.json').read_bytes())]
    summary=summarize(all_rows)
    assert len(all_rows)==4800 and len(summary)==16
    (ROOT/'timing.json').write_text(json.dumps(summary,indent=2)+'\n')
