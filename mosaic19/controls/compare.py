"""Paired bootstrap of delta NMSE, resampling whole documents."""
import argparse
import json
import math
import random
from pathlib import Path


def compare(a,b,reps=5000):
    for key in ('layer','split','sha256','n'):
        if a[key]!=b[key]:
            raise ValueError(key)
    x,y = a['docs'],b['docs']
    if not x or x.keys()!=y.keys():
        raise ValueError('documents')
    keys = sorted(x)
    for key in keys:
        for i in (1,3):
            if not math.isclose(x[key][i],y[key][i],rel_tol=1e-5):
                raise ValueError('teacher energy')
    rng = random.Random(1919)
    def diff(sample,i):
        def nmse(rows):
            return sum(rows[k][i] for k in sample)/sum(rows[k][i+1] for k in sample)
        return nmse(x)-nmse(y)
    draws = [rng.choices(keys,k=len(keys)) for _ in range(reps)]
    result = dict(a=a['method'],b=b['method'],documents=len(keys),seed=1919,reps=reps)
    for i,name in [(0,'expert'),(2,'moe')]:
        values = sorted(diff(sample,i) for sample in draws)
        result[name] = dict(delta=diff(keys,i),low=values[int(.025*reps)],
                            high=values[int(.975*reps)])
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('summary',type=Path)
    parser.add_argument('a')
    parser.add_argument('b')
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.summary.read_text(encoding='utf8').splitlines()]
    def select(name):
        row, = [r for r in rows if r['method']==name]
        return row
    print(json.dumps(compare(select(args.a),select(args.b)),allow_nan=False))
