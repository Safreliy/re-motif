"""Post-freeze secondary analysis f653a2c. Price exact structural prefixes before scoring."""
from pathlib import Path
import json
import itertools
import sys


def ridge(n,c,d=192):
    return n*(d*d+d*c)+d*c+sum(i*i for i in range(1,d))+d*(d-1)*c


def prices(job):
    import torch
    import data,graph,library
    lib=torch.load(job['source'],map_location='cpu',weights_only=True)['lib']
    c=10 if job['task']=='c10all' else 5
    n=c*job['k']
    fit=n*4//5
    seed=data.adapt_seed(job['task'],job['seed'],job['support'])
    costs=[]
    for i in range(32):
        g=library.make_map(lib,seed*1009+i,job['mode'])
        flat=graph.expand(lib,g)
        costs.append(64*sum(len(src)*graph.width(lib[k]) for k,src in flat['nodes']))
    return dict(M=costs,P=[n*m+ridge(fit,c)+(n-fit)*192*c for m in costs],
                Q=[n*m+ridge(n,c) for m in costs])


def generate():
    for key in ('100','200'):
        plan=json.loads(Path('t'+key+'.plan').read_bytes())
        jobs=plan['jobs']
        for i in range(0,len(jobs),2):
            pair=jobs[i:i+2]
            assert all(pair[0][k]==pair[1][k] for k in ('mode','task','seed','support','k'))
            assert pair[0]['method'].endswith('_grow') and pair[1]['method'].endswith('_static')
            charges=list(map(prices,pair))
            limit=min(sum(r['P']) for r in charges)
            reserve=max(max(r['Q']) for r in charges)
            for job,cost in zip(pair,charges):
                count=sum(p<=limit for p in itertools.accumulate(cost['P']))
                assert 1<=count<=32
                job['adapt']['candidates']=count
                used=sum(cost['P'][:count])
                job['mac']=dict(cost,L=limit,H=reserve,count=count,
                                used_search=used,left_search=limit-used)
        plan['extension']='f653a2c'
        Path('w'+key+'.ready').write_text(json.dumps(plan,separators=(',',':')))
        print(key,len(jobs),min(j['mac']['count'] for j in jobs),max(j['mac']['count'] for j in jobs))


def enrich(root):
    for p in sorted(root.glob('[0-9]*.json')):
        row=json.loads(p.read_bytes())
        cost=row['mac']
        scores=row['log']['correct']
        assert cost['count']==len(scores)
        winner=scores.index(max(scores))
        assert winner==row['log']['winner']
        refit=cost['Q'][winner]
        cost.update(used_refit=refit,left_refit=cost['H']-refit)
        assert cost['left_refit']>=0 and cost['left_search']>=0
        print(json.dumps(row,separators=(',',':')))


if __name__=='__main__':
    if len(sys.argv)==1:
        generate()
    else:
        enrich(Path(sys.argv[1]))
