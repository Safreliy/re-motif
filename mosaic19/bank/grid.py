"""Resume at a completed, SHA-verified cell. One invocation per layer and group."""
import argparse
import gc
import json
from pathlib import Path
import torch
from .run import main, digest


def cells(group):
    # Same seed and updates, including baseline replicate under protocol seed.
    if group=='size':
        return [(k,2,0) for k in [32,64,80,128]]
    if group=='links':
        return [(64,1,0),(64,4,0),(64,2,8),(32,2,8)]
    if group=='geo':
        return [(64,2,0),(32,2,0)]
    if group=='compact':
        return [(32,1,0),(32,4,0)]
    raise ValueError(group)


def grid():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['size','links','geo','compact'])
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--seed',type=int,default=1901)
    args=p.parse_args()
    for k,s,r in cells(args.group):
        tag=f'_n{args.steps}_s{args.seed}'
        geo=args.group=='geo'
        key=f'L{args.layer:02}_K{k:03}_S{s}_R{r}'+('_A' if geo else '')+tag
        summary=Path('summaries')/f'bank_{key}.json'
        if summary.exists():
            log=json.loads(summary.read_text(encoding='utf8'))
            path=Path(log['path'])
            if path.is_file() and digest(path)==log['sha256']:
                for split,record in log['inputs'].items():
                    if digest(Path('data')/f'L{args.layer:02}_{split}.pt')!=record['sha256']:
                        raise RuntimeError(f'data changed for {key}')
                if geo and digest(Path('runs/geometry')/f'L{args.layer:02}_K{k:03}_S{s}.pt')!=log['geometry_sha256']:
                    raise RuntimeError(f'map changed for {key}')
                print('verified',key,flush=True)
                continue
        gc.collect()
        torch.cuda.empty_cache()
        main(['--layer',str(args.layer),'--k',str(k),'--s',str(s),'--rank',str(r),
              '--steps',str(args.steps),'--seed',str(args.seed),'--tag',tag]
             +(['--geometry'] if geo else []))


if __name__=='__main__':
    grid()
