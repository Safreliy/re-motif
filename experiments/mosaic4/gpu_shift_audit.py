"""Recompute costs, match unshifted decisions and verify each recorded answer."""
from pathlib import Path
import json
from hashlib import sha256
import argparse
import statistics
from gpu_mac import ridge

RAW=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'


def read(p):
    return json.loads(p.read_bytes())


def audit(name,models=None):
    root=RAW/name
    reference=RAW/({'zf0':'zb0','zf1':'z40','zf2':'z41'}[name])
    finish=read(root.with_suffix('.done'))
    assert finish['code']==0 and sha256(root.with_suffix('.plan').read_bytes()).hexdigest()==finish['sha256']
    assert read(root/'prefix.json')['offsets']==[[0,0],[0,2],[2,0],[2,2]]
    flat=name=='zf0'
    paths=sorted(root.glob('[0-9]*.json'))
    assert len(paths)==(60 if flat else 600)
    keys=set()
    groups={}
    for i,p in enumerate(paths):
        row=read(p)
        assert row['checkpoint']==f'{name}/{i:05d}.pt' and row['n']==1200
        if models is not None:
            assert sha256((models/row['checkpoint']).read_bytes()).hexdigest()==row['sha256']
        base=read(reference/f'{i+(0 if flat else 50):05d}.json')
        key=tuple(row[k] for k in ('task','k','support','method','seed'))
        assert key not in keys
        keys.add(key)
        for field in ('mode','method','task','k','support','seed','block','plan_sha','query_sha','support_sha'):
            assert base[field]==row[field]
        first='shift' if (int(row['task'][1:])+(row['seed'] or 0)+row['support'])%2==0 else 'base'
        assert row['first']==first
        a,b=(row['runs'][key] for key in ('base','shift'))
        assert a['search_patch']==b['search_patch'] and a['maps_sha']==b['maps_sha']
        if flat:
            assert base['pool']['base']['pred']==a['pred']
        else:
            assert row['table_sha']==base['table_sha'] and row['source_sha']==base['source_sha']
            assert base['log']['correct']==a['correct'] and base['pred']==a['pred']
            prices=read(RAW/('z70' if name=='zf1' else 'z71')/f'{i:05d}.json')
            assert sum(prices['mac_per_image'][:32])==64*a['search_patch'][0]
        n=5*row['k']
        for kind,r in row['runs'].items():
            assert len(r['pred'])==1200 and all(0<=j<5 for j in r['pred'])
            assert sum(v==j//240 for j,v in enumerate(r['pred']))==r['hits']
            if flat:
                assert r['fit_s']==0 and not r['correct'] and r['winner'] is None
            else:
                assert len(r['correct'])==32 and r['winner']==r['correct'].index(max(r['correct']))
                assert prices['mac_per_image'][r['winner']]==64*r['winner_patch'][0]
            for j,measure in enumerate(('structural_mac','dense_mac')):
                copies=64*(4 if kind=='shift' else 1)
                work=copies*r['winner_patch'][j]
                mac=dict(search=0 if flat else n*copies*r['search_patch'][j]+32*(ridge(n*4//5,5)+192*n),
                         refit=work*n+ridge(n,5),eval=1200*(work+192*5))
                assert mac==r[measure]
            assert all(r['dense_mac'][k]>=r['structural_mac'][k] for k in ('search','refit','eval'))
            groups.setdefault((row['method'],row['k'],kind),[]).append(r)
    out=[]
    for (method,k,kind),runs in sorted(groups.items()):
        out.append(dict(method=method,k=k,kind=kind,count=len(runs),accuracy=statistics.mean(r['hits']/1200 for r in runs),
                        median_adapt_s=statistics.median(r['fit_s']+r['refit_s'] for r in runs),
                        median_eval_s=statistics.median(r['eval_s'] for r in runs),
                        structural_mac=sum(sum(r['structural_mac'].values()) for r in runs),
                        dense_mac=sum(sum(r['dense_mac'].values()) for r in runs)))
    return dict(keys=len(keys),answers=len(keys)*2400,groups=out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path)
    parser.add_argument('names',nargs='*',default=['zf0','zf1','zf2'])
    args=parser.parse_args()
    print(json.dumps({key:audit(key,args.models) for key in args.names},indent=2))
