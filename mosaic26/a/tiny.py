"""Small LM dev-only contrast screen using B's Mid + Tree implementation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from mosaic26.b import model
from mosaic26.e import reuse
from .halves import Halves
from .policy import Specialize


def build(mode,seed):
    torch.manual_seed(seed)
    m = model.LM('full',d=64,layers=2,length=64,halves=mode!="v1")
    for i,b in enumerate(m.blocks):
        if mode=='v1':
            b.ff.spec = Specialize()
        else:
            b.ff.spec = Halves(mode='shared' if mode=='replay' else mode,seed=seed*100+i)
    return m


@torch.no_grad()
def evaluate(m,xy):
    m.eval()
    out = []
    for batch in xy.split(16):
        z,_ = m(batch[:,:-1])
        out.extend(F.cross_entropy(z.transpose(1,2),batch[:,1:],reduction='none').mean(1).tolist())
    m.train()
    return torch.tensor(out).reshape(-1,64).mean(1).tolist()


def train(seed,mode,trainset,cal,out):
    dest = out/f'{seed}-{mode}'
    m = build(mode,seed)
    if mode=='replay':
        ref = torch.load(out/f'{seed}-adaptive.pt',weights_only=True)
        for i,b in enumerate(m.blocks):
            b.ff.spec.mask.copy_(ref[f'blocks.{i}.ff.spec.mask'])
    opt = torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1)
    events,curve = [],[]
    clock = time.monotonic()
    for i,xy in enumerate(trainset,1):
        for g in opt.param_groups:
            g['lr'] = .001*min(i/16,1)*(.55+.45*math.cos(math.pi*max(i-16,0)/176))
        opt.zero_grad()
        z,aux = m(xy[:,:-1])
        loss = F.cross_entropy(z.transpose(1,2),xy[:,1:])
        (loss+.01*aux).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        events.extend(m.update(opt,i,192))
        if i in (32,64,96,128,160,192):
            curve.append(dict(step=i,nll=evaluate(m,cal)))
    seconds = time.monotonic()-clock
    torch.save(m.state_dict(),dest.with_suffix('.pt'))
    other = build(mode,seed)
    other.load_state_dict(torch.load(dest.with_suffix('.pt'),weights_only=True))
    assert evaluate(other,cal)==curve[-1]['nll']
    masks = []
    for b in other.blocks:
        masks.append(b.ff.spec.mask.flatten().nonzero().flatten().tolist())
        b.ff.spec.mask.zero_()
    disabled = evaluate(other,cal)
    row = dict(seed=seed,mode=mode,params=sum(p.numel() for p in m.parameters()),
               seconds=seconds,curve=curve,events=events,masks=masks,disabled=disabled,
               sha=digest(dest.with_suffix('.pt')))
    dest.with_suffix('.json').write_text(json.dumps(row,allow_nan=False))
    print(seed,mode,round(seconds,2),[round(sum(v['nll'])/len(v['nll']),7) for v in curve],flush=True)
    return m,opt


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('seeds',type=int,nargs='+')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    metadata = {'model':digest(model.__file__),'reuse':digest(reuse.__file__)}
    def read(name):
        p = args.data/(name+'.bin')
        metadata[name] = digest(p)
        assert metadata[name]==json.loads(p.with_suffix('.json').read_text())['sha256']
        return torch.from_file(str(p),size=p.stat().st_size,dtype=torch.uint8)
    x = read('train')
    order = torch.randperm((len(x)-1)//64,generator=torch.Generator().manual_seed(2500))[:192*8]
    trainset = x.unfold(0,65,64)[order].long().view(192,8,65)
    cal = read('cal').view(-1,4097)[:2].unfold(1,65,64).reshape(-1,65).long()
    manifest = args.out/'inputs.json'
    if manifest.exists():
        assert metadata==json.loads(manifest.read_text())
    else:
        manifest.write_text(json.dumps(metadata))
    for seed in args.seeds:
        for mode in ('adaptive','static','random','planned','shared','replay','v1'):
            receipt = args.out/f'{seed}-{mode}.json'
            if receipt.exists():
                entry = json.loads(receipt.read_text())
                assert entry['seed']==seed and entry['mode']==mode and entry['sha']==digest(receipt.with_suffix('.pt'))
                continue
            train(seed,mode,trainset,cal,args.out)
