"""Confirmation only. Requires the locked file and its commit id."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import time

import numpy as np
import torch

from .train import atomic,run_group


def jobs(freeze):
    for seed in freeze['bank_seeds']:
        for item in freeze['configs']:
            geom,addr,k = (item[name] for name in ('geometry','address','k'))
            cfg = dict(geometry=geom,address=addr,k=k,bank_seed=seed,
                       layout_seed=1000+seed if geom in ('bridge','perm') else 0)
            scale = item['transfer']
            if item['role'] == 'ablation':
                methods = dict(transfer=scale)
                if (geom,addr)==('dilate','tile'):
                    methods['independent'] = 1.
            else:
                methods = dict(transfer=scale,random=item['random'],rms=scale,
                               shuffle=scale,joint=scale)
                if item['role']=='base':
                    methods.update(independent=1.,mlp=1.)
            yield cfg,scale,methods
            if item['role']!='ablation':
                yield cfg,1.,dict(matched=1.)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_id')
    ap.add_argument('commit')
    ap.add_argument('--root',type=Path,default=Path('docs/mosaic2'))
    args=ap.parse_args()
    root,run=args.root,args.run_id
    assert run.isidentifier() and re.fullmatch('[0-9a-f]{7,40}',args.commit)
    frozen = (root/'freeze.json').read_bytes()
    freeze = json.loads(frozen)
    plan = list(jobs(freeze))
    assert len(plan)>0 and freeze['bank_seeds']==[10,11,12,13,14]
    raw = root/'raw'/run
    raw.mkdir(parents=True)
    (root/'checkpoints'/run).mkdir(parents=True)
    print('PID',os.getpid(),time.time(),args.commit,flush=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    folder=Path(__file__).parent
    files=[folder/f'{name}.py' for name in ['tasks','graph','motif','train','run_final']]
    legacy=folder.parent/'neural_mosaic'
    files.extend([legacy/'runs_gpu/train.py',legacy/'baselines.py'])
    atomic(raw/'manifest.json',dict(pid=os.getpid(),python=platform.python_version(),
        started=time.time(),torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),jobs=plan,mode='test',freeze_commit=args.commit,
        freeze_sha256=hashlib.sha256(frozen).hexdigest(),
        sha256={p.relative_to(folder.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files}))
    metrics,src=[],[]
    for i,(base,init,methods) in enumerate(plan):
        cfg=dict(**base,run_id=run,phase='source',method='source',scale=init,W=16,L=4)
        rows,bank,initial,source=run_group(cfg,root,f's{i:03}')
        src.extend(rows)
        atomic(raw/'source.jsonl',src,lines=True)
        for w,l in freeze['sizes']:
            for m,scale in methods.items():
                cfg=dict(**base,run_id=run,phase='test',method=m,scale=scale,W=w,L=l)
                link=source if m in ('transfer','rms','shuffle','matched') else None
                export=base['bank_seed']==10 and m in ('transfer','random','matched')
                rows=run_group(cfg,root,f'g{i:03}_{m}_{w}_{l}',bank,initial,link,export)
                metrics.extend(rows)
        atomic(raw/'metrics.jsonl',metrics,lines=True)
    atomic(raw/'complete.json',dict(pid=os.getpid(),ended=time.time(),rows=len(metrics)))
    print('DONE',flush=True)


if __name__=='__main__':
    main()
