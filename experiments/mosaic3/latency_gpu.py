"""Single-request latency versus steady-state block timing. Uses existing exported models."""
import argparse
import gzip
import json
import os
from pathlib import Path
import random
from statistics import median
import time

import torch

from bench import stamp
from controls import pixels
import data
from packed_gpu import encode
from replay_rtx import records, unpack
from sparse_gpu import Kernel, compile_sparse


def capture(call):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    start=stamp()
    with torch.cuda.graph(graph,stream=stream):
        y=call()
    elapsed=stamp()-start

    def run():
        graph.replay()
        return y
    return run,elapsed


def compare(raw,nets,h,packed,expanded,count,rng,linear=None):
    t,b=raw.shape[:2]
    host=raw.contiguous().pin_memory()
    device=host.cuda()
    result=torch.empty(t,b,dtype=torch.uint8,pin_memory=True)
    x=pixels(device.flatten(0,1),64).view(t,b,64)
    dense=unpack(nets,'cuda')
    payload=encode(nets)
    weights=compile_sparse(nets)
    nm3=packed.bind(x,[payload])
    sparse=expanded.bind(x,weights)
    replay,capture_s=capture(lambda:dense(x))
    head,bias=[torch.tensor([m[key] for m in h],device='cuda') for key in ('head','bias')]
    direct=lambda:x.bmm(head)+bias[:,None]
    options={'eager':lambda:dense(x),'graph':replay,'packed':nm3,'sparse':sparse,'head':direct}

    if linear is not None:
        options['linear']=linear.bind(x,[head.transpose(1,2).contiguous(),bias])
        options['head_graph'],_=capture(direct)

    def raw_runner(fn):
        def run():
            device.copy_(host,non_blocking=True)
            x.copy_(pixels(device.flatten(0,1),64).view(t,b,64))
            result.copy_(fn().argmax(-1).byte(),non_blocking=True)
            return result
        return run
    runs={f'{k}/resident':v for k,v in options.items()}
    runs.update({f'{k}/pixels':raw_runner(v) for k,v in options.items()})
    pred=dense(x).argmax(-1).byte().cpu()
    linear=direct().argmax(-1).byte().cpu()
    changes={}
    for name,fn in runs.items():
        for _ in range(10):
            z=fn()
        stamp()
        expected=linear if name.split('/')[0] in ('head','linear','head_graph') else pred
        got=z if name.endswith('/pixels') else z.argmax(-1).cpu().byte()
        changes[name]=int((expected!=got).sum())
    order=list(runs)
    samples={k:[] for k in runs}
    for _ in range(count):
        rng.shuffle(order)
        for k in order:
            start=stamp()
            runs[k]()
            samples[k].append((stamp()-start)*1e6)
    return {'capture_s':capture_s,'changed':changes,'samples_us':samples,
            'median_us':{k:median(a) for k,a in samples.items()},
            'p95_us':{k:sorted(a)[(95*len(a)+99)//100-1] for k,a in samples.items()}}


@torch.inference_mode()
def execute(args,linear=None):
    start=time.time()
    print('pid',os.getpid(),flush=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    rng=random.Random(340)
    tasks=list(range(16,20))
    classes={t:list(data.classes(args.data,'cifar',t)) for t in tasks}
    images=torch.stack([torch.from_numpy(data.load(args.data,'cifar',t,'test')[0].copy())
                        for t in tasks])
    models={m['id']:m for m in records(args.root/'main','models')}
    with gzip.open(args.root/'heads.jsonl.gz') as f:
        heads={m['id']:m for m in map(json.loads,f)}
    packed=Kernel('packed_static.cu',b'nm3')
    expanded=Kernel()
    result=dict(pid=os.getpid(),start=start,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                count=args.count,seed=340,measurements={})
    try:
        for m in ('ff','fl','hf','hl'):
            h=[heads[f'control_cifar_head_200_20_0_{t}'] for t in tasks]
            nets=[dict(models[f'main_cifar_{m}_200_20_0_{t}'],class_ids=classes[t]) for t in tasks]
            for t in (1,4):
                for b in (1,32,256,500):
                    if time.time()-start>240:
                        raise TimeoutError(m)
                    key=f'{m}/{t}/{b}'
                    result['measurements'][key]=compare(images[:t,:b],nets[:t],h[:t],packed,
                                                        expanded,args.count,rng,linear)
            print(m,flush=True)
    finally:
        expanded.close()
        packed.close()
    result.update(end=time.time())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=100)
    args=p.parse_args()
    results=execute(args)
    tmp=args.output.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0))
    tmp.replace(args.output)
