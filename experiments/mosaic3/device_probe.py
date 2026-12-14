"""Trace one validation-only map adaptation on CPU or RTX. No official test."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import data
from controls import pixels
from model import Mosaic
from train import defaults, derived, groups


def sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def inputs(root,device,split):
    batches = [data.load(root,'cifar',t,split,20 if split=='train' else None,0)
               for t in range(12,16)]
    x = torch.stack([pixels(torch.from_numpy(a).to(device),64) for a,b,i in batches])
    y = torch.stack([torch.from_numpy(b) for a,b,i in batches]).to(device)
    return x,y,dict(ids=[data.idhash(i) for a,b,i in batches],labels=sha(y),pooled=sha(x))


def trace(args,mode,deadline):
    pool = 'cpu' if mode.startswith('host') else args.device
    x,y,meta = inputs(args.data,pool,'train')
    q,_,qmeta = inputs(args.data,pool,'val')
    x,y,q = x.to(args.device),y.to(args.device),q.to(args.device)
    table = {k:torch.tensor(v) for k,v in json.loads(args.library.read_bytes()).items()}
    net = Mosaic(W=64,L=8,K=16,M=8,T=4,C=5,seed=100,hier=True,route='learned',
                 map_seed=[derived('map','cifar',t,100,0) for t in range(12,16)],
                 library=table).to(args.device)
    cfg = defaults(dataset='cifar',method='hl')
    if mode.endswith('split'):
        opts = [dict(params=[p],lr=.1 if k.endswith('logits') else .02)
                for k,p in net.named_parameters()]
    else:
        opts = groups(net,cfg)
    fused = mode.endswith('fused')
    opt = torch.optim.Adam(opts,fused=fused,foreach=False)
    out = dict(support=meta,query=qmeta,bank=sha(net.bank),defs=sha(net.defs),fused=fused,
               rates=[p['lr'] for p in opt.param_groups],trace=[])
    def state():
        return dict(weights={k:sha(v) for k,v in net.named_parameters()},
                    addr=sha(net.addr_logits.argmax(-1)),routes=sha(net.route_logits.argmax(-1)))
    out['initial'] = state()
    for i in range(200):
        if time.time()>=deadline:
            raise TimeoutError('device trace exceeded deadline')
        opt.zero_grad(set_to_none=True)
        logits = net(x,tau=.25**(i/199))
        loss = F.cross_entropy(logits.flatten(0,1),y.flatten())*4
        loss.backward()
        row = dict(step=i+1,logits=sha(logits),loss=loss.item()/4,
                   grad={k:sha(v.grad) for k,v in net.named_parameters()})
        if i==0:
            row['grad_norm'] = {k:float(v.grad.norm()) for k,v in net.named_parameters()}
            row['sample'] = logits[0,0].detach().cpu().tolist()
        opt.step()
        row.update(state())
        out['trace'].append(row)
    with torch.inference_mode():
        out['pred'] = [sha(v) for v in net.compile_hard()(q).argmax(-1).byte()]
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('library',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--seconds',type=int,default=120)
    a = p.parse_args()
    deadline = time.time()+a.seconds
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    runs = dict(torch=str(torch.__version__),device=a.device)
    modes = ('native_fused','host_fused','host_split') if a.device=='cuda' else ('host_split','host_group','host_fused')
    for mode in modes:
        runs[mode] = trace(a,mode,deadline)
        print(mode,runs[mode]['pred'],flush=True)
        a.out.write_bytes(gzip.compress(json.dumps(runs).encode(),mtime=0))
