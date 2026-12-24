"""Plan fresh matched-horizon runs from frozen equal-data logs. No test access."""
import argparse
import json
from pathlib import Path
from .account import account


def observed(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    header=rows[0]
    cfg=header['config']
    counts=account(**cfg)
    assert rows[-1]['unique']==header['params']==counts['params']
    last=rows[-2]
    steps=int(header['args']['steps'])
    nt=int(header['args']['batch'])*cfg['length']
    assert last['step']==steps and last['tokens']==steps*nt
    return dict(log=str(path),weights=rows[-1]['sha256'],steps=steps,
                train_seconds=last['seconds'],wall_seconds=last['wall'],
                total_seconds=rows[-1]['total'],tokens=last['tokens'],
                ideal=nt*steps*counts['ideal'],executed=nt*steps*counts['executed'],
                seed=header['args']['seed'],train=header['train_sha'],
                cal=header['cal_sha'],config=cfg)


def plan(runs,metric):
    # Reuse the anchor model at its actual full horizon. Nearest whole update.
    budget=min(r[metric] for r in runs)
    result=[]
    for r in runs:
        n=max(1,round(r['steps']*budget/r[metric]))
        result.append(dict(log=r['log'],steps=n,reuse=n==r['steps'],
                           predicted=r[metric]*n/r['steps']))
    return dict(metric=metric,budget=budget,runs=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('logs',nargs='+',type=Path)
    a=p.parse_args()
    runs=list(map(observed,a.logs))
    for k in ('train','cal','seed','tokens','steps'):
        assert len({r[k] for r in runs})==1,k
    print(json.dumps(dict(observed=runs,plans=[plan(runs,k) for k in
                           ('train_seconds','ideal','executed')]),indent=2))
