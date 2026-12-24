"""Small paired Tree sweep on two old development articles. No test access."""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from mosaic26.a.tiny import evaluate
from .model import LM
from .train import digest

STEPS=192
BATCH=8
LENGTH=64


def train(seed,depth,link,dataset,cal,out):
    base=out/f'{seed}-{depth}-{link}'
    cfg=dict(kind='full',d=64,layers=2,length=LENGTH,depth=depth,link=link,
             transfer='shared_aligned',halves=True)
    file=base.with_suffix('.json')
    ckpt=base.with_suffix('.pt')
    if file.exists():
        r=json.loads(file.read_text())
        assert r['config']==cfg and r['sha256']==digest(ckpt)
        return
    torch.manual_seed(seed)
    m=LM(**cfg)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1)
    curve=[]
    start=time.monotonic()
    for i,xy in enumerate(dataset,1):
        for g in opt.param_groups:
            g['lr']=.001*min(i/16,1)*(.55+.45*math.cos(math.pi*max(i-16,0)/(STEPS-16)))
        opt.zero_grad(set_to_none=True)
        z,aux=m(xy[:,:-1])
        loss=F.cross_entropy(z.transpose(1,2),xy[:,1:])
        (loss+.01*aux).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
        m.update(opt,i,STEPS)
        if i%32==0:
            curve.append(dict(step=i,nll=evaluate(m,cal)))
        if time.monotonic()-start>120:
            raise TimeoutError(base)
    elapsed=time.monotonic()-start
    torch.save(dict(model=m.state_dict(),config=cfg,seed=seed,step=STEPS),ckpt)
    other=LM(**cfg)
    other.load_state_dict(torch.load(ckpt,weights_only=True)['model'])
    assert evaluate(other,cal)==curve[-1]['nll']
    for b in other.blocks:
        b.ff.depth=0
    disabled=evaluate(other,cal)
    row=dict(seed=seed,config=cfg,params=sum(p.numel() for p in m.parameters()),
             seconds=elapsed,curve=curve,disabled=disabled,sha256=digest(ckpt))
    file.write_text(json.dumps(row,allow_nan=False))
    print(base.name,round(elapsed,2),sum(curve[-1]['nll'])/2,flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[26,27,28])
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    def load(name,sha):
        path=a.data/(name+'.bin')
        assert digest(path)==sha
        return torch.from_file(str(path),size=path.stat().st_size,dtype=torch.uint8)
    x=load('train','b9beb9664dc7789e51849d8e2a7a015228ee55a7f341c3eeb7829181ebe54b26')
    y=load('cal','4108450c2a82244ca85de6b44f73d501cc7b98dd9b640bd11be33eda3c0a06b8')
    ids=torch.randperm((len(x)-1)//LENGTH,generator=torch.Generator().manual_seed(2500))[:STEPS*BATCH]
    dataset=x.unfold(0,LENGTH+1,LENGTH)[ids].long().view(STEPS,BATCH,LENGTH+1)
    cal=y.view(-1,4097)[:2].unfold(1,LENGTH+1,LENGTH).reshape(-1,LENGTH+1).long()
    configs=[(1,'sum'),(2,'residual'),(4,'gated')] if a.pilot else [
        (d,link) for d in (1,2,4) for link in ('sum','residual','gated')]
    for seed in a.seeds:
        for d,link in configs:
            train(seed,d,link,dataset,cal,a.out)


if __name__=='__main__':
    main()
