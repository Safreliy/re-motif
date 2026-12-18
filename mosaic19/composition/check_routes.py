"""Verify all layer counts, separating within-expert repeats and top-8 reuse."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def audit(folder,suffix):
    teacher={v['layer']:v for v in read(folder/'teacher_all.json') if v['split']=='dev'}
    rows=read(folder/f'routes_{suffix}.json')
    assert sorted(r['layer'] for r in rows)==list(range(40))
    for r in rows:
        i=r['layer']
        tag=f'L{i:02d}_{suffix}'
        b=read(folder/f'bank_{tag}.json')
        t=teacher[i]
        assert b['sha256']==r['map_sha']
        assert b['inputs']['dev']['sha256']==r['dev_sha']==t['sha256']
        hist=r['hist']
        n=r['tokens']
        assert n==sum(hist)==t['tokens']
        assert r['union']==sum(j*v for j,v in enumerate(hist))
        assert 0<=r['cap8']<=min(8*n,r['live']) and r['live']<=r['union']
        ids=b['ids']
        counts=t['counts']
        assert len(ids)==len(counts)==256 and sum(counts)==n*8
        assert r['naive']==sum(len(m)*v for m,v in zip(ids,counts))
        pairs=[(v,sorted(map(abs,a))) for v,a in zip(counts,b['coef'],strict=True)]
        assert all(len(a)==2 for _,a in pairs)
        zero=sum(v for v,(low,high) in pairs if low==0)
        strong=sum(v for v,(low,high) in pairs if low>=.1*high>0)
        intra=sum(len(set(m))*v for m,v in zip(ids,counts))
        assert r['union']<=intra
        assert r['active']==len({j for m,v in zip(ids,counts) if v for j in m})
        path=folder/f'capped_{tag}.json'
        if path.exists():
            d=read(path)
            assert r['map_sha']==d['map_sha'] and r['dev_sha']==d['dev_sha']
            for item in d['rows']:
                if item['cap'] in (None,0,8):
                    assert item['calls']*n==r[{None:'naive',0:'union',8:'cap8'}[item['cap']]]
        yield dict(bank=suffix,layer=i,tokens=n,naive=r['naive']/n,
                   same_expert_saved=(r['naive']-intra)/n,top8_saved=(intra-r['union'])/n,
                   union=r['union']/n,live=r['live']/n,cap8=r['cap8']/n,
                   active=r['active'],zero_second=zero,strong_second=strong,checked_gpu=int(path.exists()),
                   dev_sha=r['dev_sha'],map_sha=r['map_sha'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('suffix',nargs='+')
    args=parser.parse_args()
    rows=[row for name in args.suffix for row in audit(args.folder,name)]
    with Path(__file__).with_name('routes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
