"""Audit B7 against independent precision plans and saved manifests, offline."""
import argparse
import csv
import json
from pathlib import Path
import sys
from .analyze import FP8,paired
from .diagonal import compare


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def series(root, layers):
    plans=read(root/'dp_plan.json')
    cal=read(root/'dp_calibration.json')
    capture=read(root/'teacher_all.json')
    inputs={(r['layer'],r['split']):r for r in capture}
    assert len(inputs)==len(capture)==120
    if set(layers)==set(range(40)):
        assert set(read(root/'banks_B7_0_40.json'))==set(map(str,range(40)))
    registry={}
    for path in root.glob('banks_B7_*_*.json'):
        for key,entry in read(path).items():
            if key in registry and registry[key]!=entry:
                raise ValueError(f'conflicting manifests for {key}')
            registry[key]=entry
    for i in layers:
        key=str(i)
        b=read(root/f'bank_L{i:02}_B7.json')
        m=registry[key]
        assert b['args']['layer']==i and b['args']['network_dp']
        assert b['inputs']['calibration']['sha256']==cal[key]['calibration_sha256']
        for split,start,n in [('train',100000,8),('calibration',200000,4),('dev',300000,4)]:
            assert b['inputs'][split]['docs']==list(map(str,range(start,start+n)))
            ref=inputs[i,split]
            assert ref['identity_max_abs']==0 and ref['docs']==n
            assert all(b['inputs'][split][k]==ref[k] for k in ('sha256','tokens'))
        assert b['freq']==inputs[i,'train']['counts']
        assert len(b['ids'])==len(b['coef'])==256
        assert all(len(set(pair))==2 for pair in b['ids'])
        bits=plans[key]
        assert bits==cal[key]['bits'] and len(bits)==256
        ids=sorted((j for j,q in enumerate(bits) if q),key=lambda j:-bits[j])
        assert ids==b['centers']
        assert all(0<=k<len(ids) for pair in b['ids'] for k in pair)
        assert all(b['ids'][e][0]==k for k,e in enumerate(ids))
        n=len(ids)
        assert b['trainable']==512*n+512
        expected=sum(3*2048*512*(q*8+1)//64 for q in bits if q)
        assert expected+n==cal[key]['payload']
        assert expected+2048*n+6144==sum(b['payload'].values())==m['payload']
        assert m['payload']<=m['bytes']==b['bytes']<=FP8//3
        assert m['sha256']==b['sha256'] and m['path']==b['path']
        assert m['dev']==b['trained']['moe_nmse']
        lo,hi=paired(b['quant_pruned']['docs'],b['trained']['docs'])
        yield dict(layer=i,k=n,raw=b['quant_pruned']['moe_nmse'],
                   delta_raw=m['dev']-b['quant_pruned']['moe_nmse'],
                   lo_raw=lo,hi_raw=hi,**compare(b),serialized=m['bytes'],
                   ratio=FP8/m['bytes'],sha256=m['sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--layers',type=int,nargs='+',default=range(40))
    a=p.parse_args()
    rows=list(series(a.root,a.layers))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
