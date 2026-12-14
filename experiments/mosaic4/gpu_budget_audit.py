"""Reconstruct wall-clock cutoffs and verify pooled heads from log files, without PyTorch."""
from pathlib import Path
import json
import argparse
from hashlib import sha256
from gpu_deadline_limits import limits

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'


def read(p):
    return json.loads(p.read_bytes())


def check(name,models=None):
    ref=ROOT/('z41' if name in ('za2','zb2') else 'z40')
    done=read(ROOT/f'{name}.done')
    plan=ROOT/f'{name}.plan'
    assert done['code']==0 and done['sha256']==sha256(plan.read_bytes()).hexdigest()
    flat=name=='zb0'
    calibration=name=='za0'
    timer=name.startswith('za')
    rows=sorted((ROOT/name).glob('[0-9]*.json'))
    assert len(rows)==(1200 if calibration else 60 if flat else 600)
    hits=answers=skipped=0
    if timer:
        values=limits(read(row) for row in sorted((ROOT/'za0').glob('[0-9]*.json')))
        if not calibration:
            assert read(plan)['prefix']['limits']==values
    keys=set()
    for i,p in enumerate(rows):
        row=read(p)
        key=tuple(row[k] for k in ('mode','method','task','seed','support','k'))
        assert key not in keys
        keys.add(key)
        if not flat:
            folder=ROOT/'z41' if calibration and i>=600 else ref
            baseline=read(folder/f'{50+i%600:05d}.json')
            for field in ('mode','method','task','seed','support','k','table_sha','source_sha',
                          'adapt_seed','plan_sha','query_sha','support_sha'):
                assert baseline[field]==row[field]
        if timer:
            runs=row['repeats']
            assert len(runs)==(1 if calibration else 5)
            limit=values[row['mode']][str(row['k'])]
            for rep,run in enumerate(runs):
                grow=row['method']=='fold_grow'
                assert run['repeat']==rep and run['first']==(grow==((int(row['task'][1:])+row['seed']+row['support']+rep)%2==0))
                t=run['pack_s']
                assert t==sorted(t) and 0<t[0]<=t[-1]==run['fit_s']
                assert len(t)*8==len(run['correct'])
                if calibration:
                    assert len(t)==4 and run['correct']==baseline['log']['correct']
                    continue
                assert len(t)<=8 and run['limit_s']==limit
                assert all(el<=limit for el in t[:-1]) and (t[-1]>limit or len(t)==8)
                assert run['overrun_s']==max(0,t[-1]-limit)
                accepted=8*sum(el<=limit for el in t)
                assert accepted==run['accepted']
                if not accepted:
                    assert run['hits']==0 and run['pred']==[] and run['refit_s']==0 and run['winner'] is None
                    skipped+=1
                else:
                    s=run['correct'][:accepted]
                    assert run['winner']==s.index(max(s)) and run['refit_s']>0
                    if run['winner']==baseline['log']['winner']:
                        assert run['pred']==baseline['pred']
        else:
            if models is not None:
                assert sha256((models/row['checkpoint']).read_bytes()).hexdigest()==row['sha256']
            if not flat:
                assert row['pool']['base']['pred']==baseline['pred']
                assert row['pool']['base']['correct']==baseline['log']['correct']
            assert set(row['pool'])=={'base','projected','full'}
            for tag,r in row['pool'].items():
                assert r['F']==(768 if tag=='full' else 192)
                assert r['head_bits']==(r['F']+1)*5*32 and r['pool_bits']==2
                assert r['projection_mac']==(768 if tag=='projected' else 0)
                s=r['correct']
                assert len(s)==(0 if flat else 32)
                assert r['winner']==(None if flat else s.index(max(s)))
            runs=row['pool'].values()
        if not calibration:
            for run in runs:
                if not run['pred']:
                    assert timer and not run['accepted']
                    continue
                assert len(run['pred'])==row['n']==1200
                assert run['hits']==sum(y==i//240 for i,y in enumerate(run['pred']))
                answers+=1200
                hits+=run['hits']
    return dict(keys=len(keys),hits=hits,answers=answers,refusals=skipped)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path)
    parser.add_argument('names',nargs='*',default=['za0','za1','za2','zb0','zb1','zb2'])
    args=parser.parse_args()
    print(json.dumps({k:check(k,args.models) for k in args.names},indent=2))
