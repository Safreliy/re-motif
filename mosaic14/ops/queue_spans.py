"""Separate failed process time from true between-job gaps, using raw UTC."""
import csv
import json
from pathlib import Path
from telemetry import measured
from usage import START, STOP, read, utc


def spans(raw):
    with (raw/'gpu.csv').open() as f:
        samples=[list(map(float,row)) for row in csv.reader(f) if row]
    groups={'startup':[],'between':[],'success':[],'failure':[],'ongoing':[],'tail':[]}
    last=START
    current=None
    longest=[]
    for ts,kind,*args in read(raw/'events.jsonl'):
        if kind=='start':
            assert current is None and ts>=last
            groups['startup' if last==START else 'between'].append((last,ts))
            if last!=START and ts-last>=1:
                longest.append(dict(start=utc(last),end=utc(ts),seconds=ts-last,next=args[0]))
            current=(ts,args[0])
        if kind=='end':
            start,name=current
            assert name==args[0] and ts>=start
            groups['failure' if args[1] else 'success'].append((start,ts))
            last,current=ts,None
    through=min(STOP,max(last,samples[-1][0]))
    if current is None and through>last:groups['tail'].append((last,through))
    elif current is not None:
        through=max(through,current[0])
        groups['ongoing'].append((current[0],through))
    results={k:dict(count=len(v),elapsed_s=sum(b-a for a,b in v),**measured(v,samples)) for k,v in groups.items()}
    assert abs(sum(r['elapsed_s'] for r in results.values())-(through-START))<1e-4
    return dict(through=utc(through),groups=results,between_ge_1s=longest)


if __name__=='__main__':
    print(json.dumps(spans(Path(__file__).resolve().parents[1]/'raw'),indent=2))
