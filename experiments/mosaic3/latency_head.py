"""Repeat the same latency comparison with a fused FP32 linear classifier and a graph."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch
from bench import stamp
from controls import pixels
import data
from latency_gpu import execute
from sparse_gpu import Kernel


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    start=time.time()
    raw=torch.stack([torch.from_numpy(data.load(args.data,'cifar',t,'test')[0].copy())
                     for t in range(16,20)]).cuda()
    x=pixels(raw.flatten(0,1),64).view(4,500,64)
    with gzip.open(args.root/'heads.jsonl.gz') as stream:
        heads={m['id']:m for m in map(json.loads,stream)}
    tic=stamp()
    kernel=Kernel('linear_static.cu',b'linear64')
    compile_s=stamp()-tic
    try:
        changes={}
        for seed in range(200,220):
            for rep in range(5):
                if time.time()-start>120:
                    raise TimeoutError('head verification')
                nets=[heads[f'control_cifar_head_{seed}_20_{rep}_{t}'] for t in range(16,20)]
                h,b=[torch.tensor([n[k] for n in nets],device='cuda') for k in ('head','bias')]
                pred=x.bmm(h)+b[:,None]
                got=kernel.bind(x,[h.transpose(1,2).contiguous(),b])()
                assert torch.isfinite(got).all()
                for i,m in enumerate(nets):
                    label=pred[i].argmax(-1)
                    assert hashlib.sha256(label.byte().cpu().numpy().tobytes()).hexdigest()==m['pred_hash']
                    changes[m['id']]=dict(changed=int((label!=got[i].argmax(-1)).sum()),
                                          max_abs=float((pred[i]-got[i]).abs().max()))
        result=execute(args,kernel)
        result.update(linear_compile_s=compile_s,linear_check=changes,started_verification=start)
        return result
    finally:
        kernel.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=100)
    args=p.parse_args()
    result=run(args)
    tmp=args.output.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0))
    tmp.replace(args.output)
