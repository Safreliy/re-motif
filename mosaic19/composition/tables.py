"""Audit summary invariants. Export measured dispatch and document-paired tradeoffs."""
import argparse
import csv
import json
import statistics
from pathlib import Path
import numpy as np
from .paired import samples, bounds


def timing(data):
    for r in data['rows']:
        full=r['full']
        assert full['ms']==statistics.median(full['samples_ms'])
        count=sum(i*n for i,n in enumerate(r['hist']))
        assert sum(r['hist'])==r['n'] and count==r['calls']*r['n']
        assert count*6*2048*512==r['projection_flops']
        out=dict(name=data['name'],dev_sha=data['dev_sha'],map_sha=data['map_sha'],
                 overlay_sha=data.get('overlay_sha'))
        out.update({k:v for k,v in r.items() if k not in ('hist','full')})
        out.update({k:v for k,v in full.items() if k!='samples_ms'})
        out.update(reps=len(full['samples_ms']))
        yield out


def tradeoff(data):
    docs=sorted(data['rows'][0]['docs'])
    if len(docs)==17:
        assert list(map(int,docs))==list(range(300000,300017))
    picks=samples(len(docs))
    def scores(row):
        assert sorted(row['docs'])==docs
        x=np.array([row['docs'][i] for i in docs])
        a,b,c,d,e,f=x.sum(0)
        np.testing.assert_allclose([row['moe'],row['expert'],row['calls']],
                                   [np.sqrt(a/b),np.sqrt(c/d),e/f])
        a,b,c,d,e,f=x[picks].sum(1).T
        return np.sqrt(a/b),e/f
    base,calls=scores(data['rows'][0])
    for r in data['rows']:
        m,u=scores(r)
        lo,hi=bounds(m-base)
        l,h=bounds(u-calls)
        yield dict(tag=data['tag'],docs=len(docs),tokens=data['tokens'][1],
                   penalty=r['penalty'],calls=r['calls'],p95_calls=r['p95_calls'],
                   expert=r['expert'],moe=r['moe'],delta_moe_low=lo,delta_moe_high=hi,
                   delta_calls_low=l,delta_calls_high=h,source_sha=data['source_sha'],
                   dev_sha=data['dev_sha'],map_sha=r.get('map_sha'))


def capped(data):
    rows=data['rows']
    ref=next(r for r in rows if r['cap']==0)
    docs=sorted(ref['docs'])
    if len(docs)==17:
        assert list(map(int,docs))==list(range(300000,300017))
    picks=samples(len(docs))
    def sample(row):
        assert sorted(row['docs'])==docs
        vals=np.array([row['docs'][d] for d in docs])
        a,b,c,n=vals.sum(0)
        np.testing.assert_allclose([row['moe_nmse'],row['calls']],[a/b,c/n])
        assert row['tokens']==n
        if row['cap']:
            assert c<=row['cap']*n
        err,base,calls,tok=vals[picks].sum(1).T
        return err/base
    baseline=sample(ref)
    for row in rows:
        lo,hi=bounds(sample(row)-baseline)
        full=row['full']
        assert full['ms']==statistics.median(full['samples_ms'])
        yield dict(map_sha=data['map_sha'],dev_sha=data['dev_sha'],k=data['k'],s=data['s'],
                   cap=row['cap'],tokens=row['tokens'],docs=len(docs),calls=row['calls'],
                   moe_nmse=row['moe_nmse'],delta_low=lo,delta_high=hi,
                   rel_naive=row['rel_naive'],n_timed=row['n_timed'],ms=full['ms'],
                   reps=len(full['samples_ms']),schedule_ms=row['schedule_ms'],
                   delta=full['delta'],peak=full['peak'],reserved=full['reserved'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,default=Path('mosaic19/composition'))
    args=parser.parse_args()
    rows={'dispatch':[],'tradeoff':[]}
    for path in sorted(args.folder.glob('C_*.json')):
        data=json.loads(path.read_text('utf-8-sig'))
        if path.name.startswith('C_fit_'):
            rows['tradeoff'].extend(tradeoff(data))
        else:
            rows['dispatch'].extend(timing(data))
    rows['fused']=[]
    for path in sorted(args.folder.glob('fused_L*.json')):
        data=json.loads(path.read_text('utf-8-sig'))
        for r in data['rows']:
            full=r['full']
            assert full['ms']==statistics.median(full['samples_ms'])
            out=dict(name=path.stem,dev_sha=data['dev_sha'],map_sha=data['map_sha'],
                     extra_bytes=data['table_bytes'] if r['mode']=='lookup' else 0)
            out.update({k:v for k,v in r.items() if k!='full'})
            out.update({k:v for k,v in full.items() if k!='samples_ms'})
            out.update(reps=len(full['samples_ms']))
            rows['fused'].append(out)
    rows['capped']=[]
    for path in sorted(args.folder.glob('capped_L*.json')):
        rows['capped'].extend(dict(name=path.stem,**r) for r in capped(json.loads(path.read_text('utf-8-sig'))))
    for name,entries in rows.items():
        if entries:
            with (args.out/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in entries for k in row)),
                                 lineterminator='\n')
                w.writeheader()
                w.writerows(entries)
            print(name,len(entries))


if __name__=='__main__':
    main()
