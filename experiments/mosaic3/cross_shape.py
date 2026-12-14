"""CPU validation only. Transfer identical W64 L8 HL tables across seven shapes."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from controls import pixels
import data
from final_audit import library_digest
from graph import diagnostics
from model import Mosaic
from recount import sha, check
from stats import METHODS, compare, cube, interval
from train import derived

SHAPES = [(64,8),(64,1),(64,2),(64,4),(64,16),(128,8),(256,8)]
SEEDS = (100,101,102)
REPS = (0,1,2)
TASKS = [12,13,14,15]


@lru_cache(maxsize=16)
def get_data(root,width,rep):
    parts = [data.load(root,'cifar',t,'val' if rep<0 else 'train',
                       None if rep<0 else 20,max(0,rep)) for t in TASKS]
    x = torch.stack([pixels(torch.from_numpy(v),width) for v,y,i in parts])
    y = torch.stack([torch.from_numpy(target) for v,target,i in parts])
    return x,y,[dict(ids_hash=data.idhash(i),n=len(i),labels=np.bincount(y).tolist())
                for v,y,i in parts]


def run(job):
    (w,l),method,seed,rep,root,libraries,folder,deadline = job
    ident = f'{w}x{l}_{method}_{seed}_{rep}'
    path = folder/(ident+'.json')
    if path.exists():
        return ident,'resume'
    if time.time()>deadline:
        return ident,'deferred'
    torch.set_num_threads(1)
    x,y,ids = get_data(root,w,rep)
    xq,yq,qids = get_data(root,w,-1)
    src = libraries/f'v08_cifar_hl_{seed}.json'
    lib = json.loads(src.read_bytes())
    tables = {k:torch.tensor(v) for k,v in lib.items()}
    net = Mosaic(W=w,L=l,K=16,M=8,T=len(TASKS),C=5,hier=method[0]=='h',
                 route='learned' if method[1]=='l' else 'fixed',seed=seed,
                 map_seed=[derived('map','cifar',t,seed,rep) for t in TASKS],
                 library=tables)
    opt = torch.optim.Adam([dict(params=[v],lr=.1 if k.endswith('logits') else .02)
                            for k,v in net.named_parameters()])
    start = time.monotonic()
    for step in range(200):
        if step%10==0 and time.time()>deadline:
            return ident,'deferred'
        opt.zero_grad(set_to_none=True)
        out = net(x,tau=.25**(step/199))
        loss = F.cross_entropy(out.flatten(0,1),y.flatten())*len(TASKS)
        loss.backward()
        opt.step()
    elapsed = time.monotonic()-start
    with torch.inference_mode():
        for k,v in net.library().items():
            if v is not None:
                check(torch.equal(v,tables[k]),'library modified')
        hard = net.compile_hard()
        score = hard(xq)
        check(torch.isfinite(score).all().item(),'nonfinite')
        check(torch.equal(score,net(xq,selection='hard')),'compile mismatch')
        pred = score.argmax(-1).numpy()
        diag = diagnostics(net)
    rows = []
    for i,t in enumerate(TASKS):
        raw = pred[i].astype('u1').tobytes()
        cm = np.bincount(yq[i].numpy()*5+pred[i],minlength=25).reshape(5,5)
        check(diag[i]['live_inputs']==w,'input coverage')
        rows.append(dict(id=ident+'_'+str(t),task=t,seed=seed,rep=rep,method=method,dataset='cifar',
                         phase='val',shot=20,steps=200,W=w,L=l,correct=int(cm.trace()),n=500,
                         acc=float(cm.trace()/500),cm=cm.tolist(),support=ids[i],query=qids[i],
                         pred_b64=base64.b64encode(raw).decode(),pred_hash=sha(raw),
                         library=src.name,file_hash=sha(src.read_bytes()),bank_hash=library_digest(lib,False),
                         active_hash=library_digest(lib,net.hier),train_s=elapsed,
                         diagnostics=diag[i],torch=str(torch.__version__)))
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(rows,allow_nan=False))
    temp.replace(path)
    return ident,round(elapsed,3)


def summarize(rows):
    by_shape = {}
    values = {}
    for w,l in SHAPES:
        key = f'{w}x{l}'
        group = [r for r in rows if (r['W'],r['L'])==(w,l)]
        stats = compare(group)
        check(stats['levels']==dict(task=TASKS,seed=list(SEEDS),rep=list(REPS)),'incomplete')
        values[key] = cube(group)[1]
        by_shape[key] = dict(accuracy={m:stats['accuracy'][m]['mean'] for m in METHODS},
                             hl_ff=stats['contrasts']['hl-ff']['mean'])
    for k,x in values.items():
        if k!='64x8':
            by_shape[k]['vs_64x8'] = {m:interval(x[...,i]-values['64x8'][...,i],24)
                                       for i,m in enumerate(METHODS)}
    for s in SEEDS:
        subset = [r for r in rows if r['seed']==s]
        for key in ('file_hash','bank_hash'):
            check(len({r[key] for r in subset})==1,key)
        check(len({r['active_hash'] for r in subset if r['method'][0]=='h'})==1,'definitions')
    for t,rep in itertools.product(TASKS,REPS):
        subset = [r for r in rows if r['task']==t and r['rep']==rep]
        for key in ('support','query'):
            check(len({r[key]['ids_hash'] for r in subset})==1,key)
    return dict(by_shape=by_shape,steps=sum(r['steps'] for r in rows if r['task']==12),
                train_cpu_worker_s=sum(r['train_s'] for r in rows if r['task']==12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('libraries',type=Path)
    p.add_argument('work',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seconds',type=int,default=3200)
    a = p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    deadline = time.time()+a.seconds
    jobs = [(shape,m,s,r,a.root,a.libraries,a.work,deadline)
            for shape,s,r,m in itertools.product(SHAPES,SEEDS,REPS,METHODS)]
    print('pid',os.getpid(),'deadline',deadline,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,result in enumerate(pool.map(run,jobs)):
            print(i+1,result,flush=True)
    paths = sorted(a.work.glob('*.json'))
    if len(paths)!=len(jobs):
        print('incomplete',len(paths),flush=True)
        return
    rows = [r for path in paths for r in json.loads(path.read_bytes())]
    summary = summarize(rows)
    a.out.mkdir(exist_ok=True,parents=True)
    text = ''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows)
    (a.out/'logs.jsonl.gz').write_bytes(gzip.compress(text.encode(),mtime=0))
    (a.out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
