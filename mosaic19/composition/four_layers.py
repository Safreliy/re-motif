"""Four matched isolated MoEs, grouped BF16, no packed inference."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
from .paired import samples,bounds


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def comparison(folder):
    picked=samples(4)
    teacher={row['layer']:row for row in read(folder/'teacher_all.json') if row['split']=='dev'}
    for k,high in [(176,131),(192,80)]:
        layers=[]
        for layer in [0,3,20,37]:
            tag=f'L{layer:02d}_K{k}_S2_R0_all_q4x{high}'
            d=read(folder/f'capped_{tag}.json')
            bank=read(folder/f'bank_{tag}.json')
            assert d['map_sha']==bank['sha256']
            assert d['dev_sha']==bank['inputs']['dev']['sha256']==teacher[layer]['sha256']
            rows={r['cap']:r for r in d['rows']}
            for r in rows.values():
                assert sorted(map(int,r['docs']))==list(range(300000,300004))
                assert r['n_timed']==r['tokens']==1024
                assert len(r['full']['samples_ms'])==11
                assert statistics.median(r['full']['samples_ms'])==r['full']['ms']
            layers.append((f'L{layer:02d}',rows))
        for label,subset in [(l,[r]) for l,r in layers]+[('four',[r for _,r in layers])]:
            for cap in [None,0,8,7]:
                def errors(limit):
                    arr=np.array([[row[limit]['docs'][str(i)][:2] for i in range(300000,300004)]
                                  for row in subset])
                    a,b=arr.sum(axis=1).T
                    x=arr[:,picked].sum(axis=2)
                    return np.exp(np.log(a/b).mean()),np.exp(np.log(x[:,:,0]/x[:,:,1]).mean(axis=0))
                base,bs=errors(0)
                point,ps=errors(cap)
                lo,hi=bounds(ps-bs)
                t=statistics.mean(r[cap]['full']['ms'] for r in subset)
                ref=statistics.mean(r[0]['full']['ms'] for r in subset)
                yield dict(k=k,layer=label,execution='decoded_bf16',mode={None:'naive',0:'union'}.get(cap,f'cap{cap}'),
                           calls=statistics.mean(r[cap]['calls'] for r in subset),
                           nmse=point,delta=point-base,low=lo,high=hi,ms=t,ms_pct=100*(t/ref-1))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    rows=list(comparison(parser.parse_args().folder))
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
