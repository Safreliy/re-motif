"""Document-paired effect of capping aggregated calls on the operator's L00 replays."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .paired import samples, bounds


def paired(name,field,k,docs):
    a,b,energy,n=np.array(docs).sum(0)
    picks=samples(len(docs))
    u,v,e,_=np.array(docs)[picks].sum(1).T
    lo,hi=bounds((v-u)/e)
    return dict(sample=name,field=field,k=k,docs=len(docs),tokens=int(n),
                union=a/energy,cap8=b/energy,delta=(b-a)/energy,low=lo,high=hi)


def transfer(folder):
    replay=json.loads((folder/'ops_residual.json').read_text('utf-8-sig'))
    long=json.loads((folder/'ops_long_routes.json').read_text('utf-8-sig'))
    for k in ('176','192'):
        for sample,src,n in [('pilot','data',4),('technical','data',17),('prose','prose/data',4)]:
            def model(key):
                return {r['doc']:r for r in replay['rows'] if r['source']==src and r['model']==key}
            a,b=model('k'+k),model('k'+k+'_cap8')
            assert a.keys()==b.keys() and len(a)>=n
            if n==17:
                assert sorted(a)==list(range(300000,300017))
            for field in ('routed','layer_output'):
                j=replay['fields'].index(field)
                docs=[]
                for d in sorted(a)[:n]:
                    x,y=a[d],b[d]
                    assert all(x[f]==y[f] for f in ('token_sha','norm2','n'))
                    docs.append([x['err2'][j],y['err2'][j],x['norm2'][j],x['n']])
                yield paired(sample,field,k,docs)
        for start in (0,256,2048,None):
            docs=[]
            for r in long['rows']:
                w=r['windows']
                assert w[0]['start']==0 and w[-1]['stop']==r['tokens']
                assert all(i['stop']==j['start'] for i,j in zip(w,w[1:]))
                chosen=[t for t in w if start is None or start==t['start']]
                if chosen:
                    docs.append(np.sum([[t['errors'][k],t['errors'][k+'_cap8'],t['ref'],
                                         t['stop']-t['start']] for t in chosen],axis=0))
            yield paired('long_'+('all' if start is None else str(start)),'routed',k,docs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    rows=list(transfer(parser.parse_args().folder))
    with Path(__file__).with_name('transfer.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
