"""Benchmark inference straight from a packed NM3 v1 buffer, without matrix expansion."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import torch

from bench import atomic, measure, stamp
from controls import pixels
import data
from export import pack
from replay_rtx import records, unpack
from sparse_gpu import Kernel, compile_sparse, timed_graph


def encode(nets):
    for m in nets:
        assert (m['W'],m['L'],m['C'],m['K'])==(64,8,5,16)
        assert (not m['hier'] or m['M']==8) and m['train_head'] and not m['free']
    payload=pack(nets)
    assert payload[:4]==b'NM3\x01'
    n=nets[0]
    assert len(payload)==160+16*n['hier']+len(nets)*(
        1305+(192 if n['hier'] else 1024)+128*(n['route']!='fixed'))
    return torch.frombuffer(bytearray(payload),dtype=torch.uint8).cuda()


@torch.inference_mode()
def compare(root,main):
    start=time.time()
    print('pid',os.getpid(),flush=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    tasks=list(range(16,20))
    x=torch.stack([pixels(torch.from_numpy(data.load(root,'cifar',t,'test')[0].copy()).cuda(),64)
                   for t in tasks])
    labels={t:list(data.classes(root,'cifar',t)) for t in tasks}
    deploy={b['id']:b for b in records(main,'models')}
    grouped={}
    for r in records(main,'logs'):
        if r['phase']=='test' and r['shot']==20:
            grouped.setdefault(r['config']['id'],{})[r['task']]=r
    assert len(grouped)==400
    start_compile=stamp()
    kernel=Kernel('packed_static.cu',b'nm3')
    result=dict(start=start,pid=os.getpid(),torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                classes=labels,compile_s=stamp()-start_compile,groups={},bench={})
    expanded=Kernel()
    try:
        for key,group in sorted(grouped.items()):
            if time.time()-start>240:
                raise TimeoutError(key)
            rows=[group[t] for t in tasks]
            nets=[dict(deploy[r['id']],class_ids=labels[r['task']]) for r in rows]
            payload=encode(nets)
            expected=unpack(nets,'cuda')(x)
            got=kernel.bind(x,[payload])()
            assert torch.isfinite(got).all()
            errors=(expected-got).abs()
            checks=[hashlib.sha256(p.cpu().numpy().tobytes()).hexdigest()
                    for p in expected.argmax(-1).byte()]
            assert checks==[r['pred_hash'] for r in rows]
            result['groups'][key]=dict(max_abs=errors.max().item(),mean_abs=errors.mean().item(),
                changed=int((expected.argmax(-1)!=got.argmax(-1)).sum()),
                payload_sha256=hashlib.sha256(payload.cpu().numpy().tobytes()).hexdigest())
            if rows[0]['rep']==0 and rows[0]['seed']==200:
                for t in (1,4):
                    subset=nets[:t]
                    binary=encode(subset)
                    sparse=compile_sparse(subset)
                    dense=unpack(subset,'cuda')
                    stats=dict(bytes=binary.numel(),encode_and_upload=measure(lambda:encode(subset),
                                                                       warm=3,count=5))
                    for b in (1,32,256,500):
                        z=x[:t,:b].contiguous()
                        f=kernel.bind(z,[binary])
                        g=expanded.bind(z,sparse)
                        baseline=dense(z)
                        trial=f()
                        stats[b]=dict(max_abs=(trial-baseline).abs().max().item(),
                                      changed=int((trial.argmax(-1)!=baseline.argmax(-1)).sum()),
                                      packed=measure(f),sparse=measure(g),eager=measure(lambda:dense(z)),
                                      dense_graph=timed_graph(lambda:dense(z)))
                    result['bench'][rows[0]['method']+'_'+str(t)]=stats
                print('bench',key,flush=True)
    finally:
        kernel.close()
        expanded.close()
    result.update(end=time.time())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('main',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    res=compare(args.data,args.main)
    atomic(args.output,res)
    print('changed',sum(r['changed'] for r in res['groups'].values()),'of',800000)
