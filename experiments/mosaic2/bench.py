"""Single deployed task, FP32 eager inference. Excludes host transfers and disk I/O."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

import torch

from .train import atomic, batch, nmse
from .graph import Graph


def deploy(r, ck, engine):
    def gpu(name):
        return torch.tensor(ck[name][0],device='cuda',dtype=torch.float32)
    if r['method']=='mlp':
        a,b = gpu('w1'),gpu('w2')
        return (lambda x: ((x@a).tanh()@b).tanh()), a.numel()+b.numel()
    graph = Graph(r['geometry'],r['W'],r['L'],r['address'],r['layout_seed']).float().cuda()
    if 'weights' in ck:
        weights = gpu('weights')
        def decode():
            return weights
    else:
        bank = gpu('bank')
        ids = torch.tensor(ck['indices'][0],device='cuda',dtype=torch.long)
        def decode():
            return bank[ids.index_select(0,graph.slot),graph.coord]
    # Every confirmed architecture has no residual or adaptive edge routing.
    assert r['address']!='patch' and not any(l['skip'] for l in graph.layers)
    dense_mac = sum(l['width_in']*l['width_out'] for l in graph.layers)
    if engine=='decode':
        return lambda x: graph(x[None],decode()[None])[0],dense_mac
    matrices = []
    for t,(layer,coeff) in enumerate(zip(graph.layers,decode().split(graph.sizes))):
        n,m = layer['width_in'],layer['width_out']
        idx = getattr(graph,f'idx{t}')
        scale = getattr(graph,f'scale{t}')
        matrix = coeff.new_zeros(n*m).scatter_add_(0,idx,coeff).view(m,n)
        matrices.append((matrix*scale[:,None]).T.contiguous())
    def forward(x):
        for mat in matrices:
            x = (x@mat).tanh()
        return x
    return forward,dense_mac


@torch.inference_mode()
def measure(r, root, engine, size):
    ck = json.loads((root/r['checkpoint']).read_bytes())
    forward,mac = deploy(r,ck,engine)
    _,(_,_,xq,yq) = batch('test',r['W'])
    x = xq[0].cuda()
    error = nmse(forward(x)[None],yq[0:1].cuda()).item()
    assert abs(error-r['nmse'])<1e-5, (r,error)
    x = x[:size].clone()
    for _ in range(30):
        forward(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    times = []
    for _ in range(11):
        t = time.perf_counter_ns()
        for _ in range(50):
            forward(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-t)/50000)
    peak = torch.cuda.max_memory_allocated()
    meta = {k:r[k] for k in ('geometry','address','k','W','L','bank_seed','program_id',
                              'method','checkpoint','mac','params','map_bits','bank_bits','nmse')}
    return dict(**meta,engine=engine,batch=size,median_us=statistics.median(times),times_us=times,
                peak_bytes=peak,extra_bytes=peak-baseline,dense_mac=mac,measured_nmse=error)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_id')
    ap.add_argument('--root',type=Path,default=Path('docs/mosaic2'))
    args = ap.parse_args()
    root = args.root
    path = root/'raw'/args.run_id
    path.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    print('PID',os.getpid(),flush=True)
    data = (root/'raw/confirm/metrics.jsonl').read_bytes()
    atomic(path/'manifest.json',dict(started=time.time(),pid=os.getpid(),torch=torch.__version__,
          cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),seed=12001,warmup=30,
          rounds=11,iterations=50,source_hash=hashlib.sha256(data).hexdigest(),
          benchmark_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    jobs = [(r,e,n) for r in map(json.loads,data.splitlines())
            if r['task']==0 and r['bank_seed']==10 and r['method'] in ('transfer','independent','mlp')
            for e in (['dense'] if r['method']=='mlp' else ['dense','decode']) for n in (1,512)]
    random.Random(12001).shuffle(jobs)
    rows = []
    for r,e,n in jobs:
        row = measure(r,root,e,n)
        rows.append(row)
        atomic(path/'bench.jsonl',rows,lines=True)
        print(len(rows),r['checkpoint'],e,n,row['median_us'],flush=True)
    atomic(path/'complete.json',dict(pid=os.getpid(),rows=len(rows),ended=time.time()))
    print('DONE',flush=True)


if __name__=='__main__':
    main()
