"""Refit L20 and evaluate two equal-step continuations on shifted dev inputs."""
import argparse
import gc
import json
from pathlib import Path
import torch
from .run import main as run, digest
from .fit import evaluate
from .analyze import paired
from .hybrid import expand


def main():
    p=argparse.ArgumentParser()
    p.add_argument('k',type=int,choices=(176,192))
    a=p.parse_args()
    high={176:131,192:80}[a.k]
    root=Path('summaries')
    def path(tag):
        return root/f'bank_L20_K{a.k}_S2_R0_{tag}_q4x{high}.json'
    def read(tag):
        log=json.loads(path(tag).read_text(encoding='utf8'))
        if digest(Path(log['path']))!=log['sha256']:
            raise ValueError('checkpoint mismatch')
        return log
    prior=read('all')
    changed=f'data/changed{a.k}'
    dev=Path(changed)/'L20_dev.pt'
    if digest(dev)==prior['inputs']['dev']['sha256']:
        raise ValueError('unchanged dev')
    logs={}
    for tag,data in [('extra','data'),('refit',changed)]:
        if not path(tag).exists():
            gc.collect()
            torch.cuda.empty_cache()
            run(['--layer','20','--k',str(a.k),'--q4',str(high),'--steps','64',
                 '--seed','1902','--lr','0.001','--tag','_'+tag,'--data',data,
                 '--refit',str(path('all'))])
        log=read(tag)
        if log['prior_sha256']!=prior['sha256'] or log['args']['data']!=data:
            raise ValueError('stale continuation')
        for key,val in dict(steps=64,seed=1902,lr=.001).items():
            if log['args'][key]!=val:
                raise ValueError('inconsistent continuation schedule')
        for split in ('train','calibration','dev'):
            if digest(Path(data)/f'L20_{split}.pt')!=log['inputs'][split]['sha256']:
                raise ValueError('input mismatch')
        logs[tag]=log
    data=torch.load(dev,map_location='cpu',weights_only=True)
    sample=tuple(data[k].cuda() for k in ('x','ids','p','y'))
    labels=logs['refit']['inputs']['dev']['docs']
    doc=torch.tensor([labels.index(str(d)) for d in data['doc']],device='cuda')
    result=dict(k=a.k,dev=digest(dev),docs=labels,sha={})
    for tag,log in dict(initial=prior,**logs).items():
        weights=torch.load(log['path'],map_location='cuda',weights_only=True)
        result['sha'][tag]=log['sha256']
        result[tag]=evaluate(expand(weights),sample,doc)
        del weights
    for tag in ('initial','refit'):
        expected=logs['refit']['initial' if tag=='initial' else 'trained']
        if abs(result[tag]['moe_nmse']-expected['moe_nmse'])>1e-6:
            raise ValueError('dev replay mismatch')
    result['delta']=result['refit']['moe_nmse']-result['extra']['moe_nmse']
    result['ci']=paired(result['extra']['docs'],result['refit']['docs'])
    report=root/f'refit_{a.k}.json'
    report.write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    print(report,result['delta'],result['ci'])


if __name__=='__main__':
    main()
