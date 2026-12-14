"""Serial GPU jobs. A run writes its own directory under raw/ and checkpoints/."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .train import atomic, run_group


B = ('B','tile',16)
AXES = [B, ('B','tile',256), *(('B','row',k) for k in [4,16,256]),
        *(('B','edge',k) for k in [2,4,16]),
        *((g,'tile',16) for g in ['A','dilate','bridge','perm','skip','tri','rect','fork',
                                  'mix','deep','stages']), ('B','patch',16)]


def plan(args):
    """A job is one graph/seed, with adapt methods grouped by source scaling."""
    if args.mode in ('axis','combo'):
        configs = AXES[args.start:args.stop] if args.mode=='axis' else args.configs
        return [(cfg,s,1.,{'transfer':1.}) for cfg in configs for s in [0,1]]
    if args.mode=='tune':
        return [(cfg,s,a,{'transfer':a,'random':a} if a!=1. else {'random':a})
                for cfg in args.configs for s in [0,1] for a in [.25,.5,1.]]
    raise ValueError(args.mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_id')
    ap.add_argument('mode',choices=['axis','combo','tune'])
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stop',type=int)
    ap.add_argument('--configs',type=json.loads)
    ap.add_argument('--root',type=Path,default=Path('docs/mosaic2'))
    args = ap.parse_args()
    assert args.run_id.isidentifier()
    jobs = plan(args)
    assert jobs
    root,run = args.root,args.run_id
    raw = root/'raw'/run
    raw.mkdir(parents=True)
    (root/'checkpoints'/run).mkdir(parents=True)
    print('PID',os.getpid(),time.time(),flush=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(__file__).parent
    files = [folder/f'{name}.py' for name in ['tasks','graph','motif','train','run']]
    legacy = folder.parent/'neural_mosaic'
    files.extend([legacy/'runs_gpu/train.py',legacy/'baselines.py'])
    manifest = dict(pid=os.getpid(),python=platform.python_version(),started=time.time(),
                    torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(),jobs=jobs,mode=args.mode,
                    sha256={p.relative_to(folder.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in files})
    atomic(raw/'manifest.json',manifest)
    metrics,src = [],[]
    for i,((g,a,k),seed,init,methods) in enumerate(jobs):
        base = dict(run_id=run,geometry=g,address=a,k=k,bank_seed=seed,
                    layout_seed=1000+seed if g in ('bridge','perm') else 0)
        cfg = dict(**base,phase='source',method='source',scale=init,W=16,L=4)
        if set(methods) != {'random'}:
            rows,bank,initial,source = run_group(cfg,root,f's{i:03}')
            src.extend(rows)
            atomic(raw/'source.jsonl',src,lines=True)
        else:
            bank,initial,source = None,None,None
        for w,l in [(16,4)]:
            for m,scale in methods.items():
                cfg = dict(**base,phase='val',method=m,scale=scale,W=w,L=l)
                rows = run_group(cfg,root,f'g{i:03}_{m}_{w}_{l}',bank,initial,source,
                                 export=seed==0 and m=='transfer' and args.mode!='tune')
                metrics.extend(rows)
                atomic(raw/'metrics.jsonl',metrics,lines=True)
    atomic(raw/'complete.json',dict(pid=os.getpid(),ended=time.time(),rows=len(metrics)))
    print('DONE',flush=True)


if __name__=='__main__':
    main()
