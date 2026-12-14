"""Rebuild the 400 groups of 4 primary graphs using exported deployment fields only."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from controls import pixels
from model import Mosaic
import data


def records(root,folder):
    packed = root/(folder+'.jsonl.gz')
    if packed.exists():
        with gzip.open(packed) as f:
            yield from map(json.loads,f)
    else:
        for p in sorted((root/folder).glob('*.json')):
            yield json.loads(p.read_bytes())


def unpack(nets,device):
    a = nets[0]
    for field in ['bank','defs','hier','W','L','K','M','C','route']:
        assert all(b[field]==a[field] for b in nets)
    library = dict(bank=torch.tensor(a['bank']))
    if a['hier']:
        library['defs'] = torch.tensor(a['defs'])
    net = Mosaic(**{k:a[k] for k in ('W','L','K','M','C','hier','route')},
                 T=len(nets),library=library)
    for name in ('head','bias'):
        getattr(net,name).copy_(torch.tensor([b[name] for b in nets]))
    for name,w in [('routes',net.route_logits),('indices',net.addr_logits)]:
        ids = torch.tensor([b[name] for b in nets])
        w.zero_().scatter_(-1,ids.unsqueeze(-1),1.)
    return net.to(device).compile_hard()


@torch.inference_mode()
def run(root,main,device):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    start = time.time()
    print('pid',os.getpid(),flush=True)
    by_group = defaultdict(dict)
    for r in records(main,'logs'):
        if r['phase']=='test' and r['shot']==20:
            by_group[r['config']['id']][r['task']] = r
    assert len(by_group)==400
    deploy = {b['id']:b for b in records(main,'models')}
    x,labels = [],[]
    for t in range(16,20):
        raw,y,ids = data.load(root,'cifar',t,'test')
        assert all(g[t]['query']['ids_hash']==data.idhash(ids) for g in by_group.values())
        x.append(pixels(torch.from_numpy(raw.copy()).to(device),64))
        labels.append(torch.from_numpy(y).to(device))
    x = torch.stack(x)
    y = torch.stack(labels)
    assert x.shape==(4,500,64)
    result = {}
    failures = []
    for name,group in sorted(by_group.items()):
        if time.time()-start>240:
            raise TimeoutError(name)
        rows = [group[t] for t in range(16,20)]
        static = unpack([deploy[r['id']] for r in rows],device)
        scores = static(x)
        pred = scores.argmax(-1)
        counts = (pred==y).sum(1).tolist()
        for i,r in enumerate(rows):
            sha = hashlib.sha256(pred[i].byte().cpu().numpy().tobytes()).hexdigest()
            if sha!=r['pred_hash'] or counts[i]!=r['correct']:
                failures.append(r['id'])
            result[r['id']] = sha
    assert len(result)==1600
    return dict(prediction_sha256=result,mismatch=failures,queries=len(result)*500,
                torch=str(torch.__version__),start=start,end=time.time(),device=device,
                pid=os.getpid())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('main',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    args=p.parse_args()
    result=run(args.data,args.main,args.device)
    tmp=args.output.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0))
    tmp.replace(args.output)
    print('queries',result['queries'],'mismatches',result['mismatch'][:10],flush=True)
