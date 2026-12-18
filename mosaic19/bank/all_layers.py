"""Train packed layer-local banks. Re-enter with same arguments after interruption."""
import argparse
import gc
import json
import shutil
from pathlib import Path
import torch
from .run import main as train, digest
from .analyze import FP8


def spec(text):
    start,stop=map(int,text.split(':'))
    if not 0<=start<stop<=40:
        raise ValueError('expected 0 <= start < stop <= 40')
    return range(start,stop)


def verify(log, args, layer, out):
    desired=dict(layer=layer,k=args.k,q4=args.q4,data=args.data,tag=args.tag,
                 s=2,seed=1901,steps=128,lr=.003,rank=0,batch=128,limit=32768)
    if any(log['args'][k]!=v for k,v in desired.items()) or log['args'].get('refit'):
        raise ValueError('incompatible arguments, use separate tag')
    if Path(log['path'])!=out or sum(log['payload'].values())>FP8//3:
        raise ValueError('unexpected path or byte count')
    for split in ('train','calibration','dev'):
        if digest(Path(args.data)/f'L{layer:02}_{split}.pt')!=log['inputs'][split]['sha256']:
            raise ValueError(f'changed {layer} {split}, use separate tag')
    if digest(out)!=log['sha256']:
        raise ValueError(f'checkpoint mismatch {out}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--layers',type=spec,default='0:40')
    p.add_argument('--k',type=int,default=192)
    p.add_argument('--q4',type=int,default=80)
    p.add_argument('--data',default='data')
    p.add_argument('--tag',default='_all')
    p.add_argument('--dp6',action='store_true')
    a=p.parse_args()
    if a.dp6:
        from .dp import calibration_plan
        if a.tag!='_all' or a.data!='data':
            p.error('network DP6 uses defaults for --tag and --data')
        a.tag='_B7'
    payload=a.k*(1228800+2048)+a.q4*393216+6144
    if not 0<=a.q4<a.k<=256 or payload>FP8//3:
        p.error('invalid configuration or >1/3 of FP8 payload')
    layers={}
    index=Path('summaries')/f'banks{a.tag}_K{a.k:03}_q4x{a.q4}_{a.layers.start}_{a.layers.stop}.json'
    if a.dp6:
        index=Path('summaries')/f'banks_B7_{a.layers.start}_{a.layers.stop}.json'
    for layer in a.layers:
        key=f'L{layer:02}_K{a.k:03}_S2_R0{a.tag}_q4x{a.q4}'
        if a.dp6:
            layout=calibration_plan(layer)
            key=f'L{layer:02}_B7'
            a.k=len(layout['centers'])
            a.q4=None
            payload=layout['weight_bytes']+a.k*2048+6144
            if payload>FP8//3:
                raise ValueError('DP6 bank exceeds 1/3 of FP8')
        summary=Path('summaries')/f'bank_{key}.json'
        out=Path('runs/bank')/f'{key}.pt'
        if not summary.exists():
            if shutil.disk_usage('.').free < 14*2**30+payload:
                raise RuntimeError('reserve insufficient for next layer')
            gc.collect()
            torch.cuda.empty_cache()
            options=['--network-dp','--diagonal-control'] if a.dp6 else ['--k',str(a.k),'--q4',str(a.q4)]
            train(['--layer',str(layer),*options,
                   '--lr','0.003','--seed','1901','--steps','128','--limit','32768',
                   '--tag',a.tag,'--data',a.data])
        log=json.loads(summary.read_text(encoding='utf8'))
        verify(log,a,layer,out)
        if a.dp6 and (log['dp_plan']!=json.loads(json.dumps(layout)) or
                      sum(log['payload'].values())!=payload or log['bytes']*3>FP8):
            raise ValueError('bank plan or budget mismatch')
        layers[str(layer)]=dict(path=log['path'],sha256=log['sha256'],bytes=log['bytes'],
                               payload=sum(log['payload'].values()),
                               dev=log['trained']['moe_nmse'])
        tmp=index.with_suffix('.partial')
        tmp.write_text(json.dumps(layers,indent=2),encoding='utf8')
        tmp.replace(index)
        print('verified',layer,layers[str(layer)],flush=True)


if __name__=='__main__':
    main()
