"""Describe individual K, recipe and architecture blocks on hold or confirm."""
import json,gzip
from collections import defaultdict
from pathlib import Path
from statistics import mean
from sys import argv

def summarize(paths):
    groups=defaultdict(list)
    for path in paths:
        with gzip.open(path) as f:
            for line in f:
                r=json.loads(line)
                assert r['phase'] in ('hold','confirm')
                name=path.name.split('scores')[0] if r['phase']=='hold' else 'confirm'
                groups[name,r['k'],r['method'],r['recipe'],r['inner']].append(r)
    out=[]
    for key,sub in sorted(groups.items()):
        name,k,method,recipe,inner=key
        current=[r for r in sub if r['pos']==2]
        reset={(r['seed'],r['task']):r for r in sub if r['mode']=='reset'}
        assert len(reset)==sum(r['mode']=='reset' for r in sub)
        def ref(r):return reset[r['seed'],r['task']]
        record=dict(plan=name,k=k,method=method,recipe=recipe,inner=inner,
                    n=len(sub),accept=sum(r['choice']>=0 for r in sub),
                    reset=mean(r['accuracy'][-1] for r in reset.values()),
                    avg=mean(r['accuracy'][-1] for r in [*sub,*reset.values()]),
                    sec=mean(r['times'][-1] for r in sub))
        if current:
            assert len(current)==len(reset)
            record.update(probe=mean(r['accuracy'][0] for r in reset.values()),
                before=mean(r['accuracy'][0]-ref(r)['accuracy'][0] for r in current),
                after=mean(r['accuracy'][-1]-ref(r)['accuracy'][-1] for r in current),
                forget=mean(reset[r['seed'],t]['accuracy'][-1]-v for r in current
                            for t,v in r['matrix'].items() if t!=r['task']))
        out.append(record)
    return out

if __name__=='__main__':
    default=Path(__file__).resolve().parents[1]/'results'
    paths=list(map(Path,argv[1:])) or list(default.glob('[aeh]*scores.jsonl.gz'))
    print(json.dumps(summarize(paths),indent=1,allow_nan=False))
