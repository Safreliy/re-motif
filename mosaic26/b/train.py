"""Scratch next-byte training. Reads train and cal only."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .model import LM

def digest(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
        return h.hexdigest()

def read(root,name,device):
    path=root/(name+'.bin')
    sha=digest(path)
    assert sha==json.loads((root/(name+'.json')).read_text())['sha256']
    return torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.uint8).to(device),sha

def stamp(device):
    if device=='cuda':
        torch.cuda.synchronize()
    return time.perf_counter()

@torch.no_grad()
def evaluate(model,docs,length,batch):
    model.eval()
    losses=[]
    loads=[]
    for part in docs.unfold(1,length+1,length).reshape(-1,length+1).split(batch):
        x=part.long()
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            z,_=model(x[:,:-1])
        losses.append(F.cross_entropy(z.float().transpose(1,2),x[:,1:],reduction='none'))
        if hasattr(model.blocks[0].ff,'load'):
            loads.append(torch.stack([b.ff.load for b in model.blocks])*len(x))
    model.train()
    val=torch.cat(losses).reshape(len(docs),-1)
    load=(sum(loads)/(val.numel()//length)).tolist() if loads else []
    return val.mean(1).tolist(),load

def train(a,kind,trainset,docs,meta):
    torch.manual_seed(a.seed)
    cuda=a.device=='cuda'
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    cfg=dict(kind=kind,d=a.d,layers=a.layers,length=a.length,scale=a.scale,halves=a.halves,depth=a.depth,link=a.link,transfer=a.transfer,reuse=not a.repeat)
    m=LM(**cfg).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.1,fused=cuda)
    count=sum(p.numel() for p in m.parameters())
    nt=a.batch*a.length
    windows=(len(trainset)-1)//a.length
    gen=torch.Generator().manual_seed(2500)
    order=torch.cat([torch.randperm(windows,generator=gen)
                     for _ in range(math.ceil(a.steps*a.batch/windows))])[:a.steps*a.batch]
    order=order.reshape(a.steps,a.batch).to(a.device)
    offsets=torch.arange(a.length+1,device=a.device)
    base=a.out/f'{kind}-{a.seed}'
    log=base.with_suffix('.jsonl')
    def emit(**kw):
        line=json.dumps(kw,allow_nan=False)
        with log.open('a') as f:
            print(line,file=f)
        print(line[:260],flush=True)
    path=base.with_suffix('.pt')
    resume=base.with_suffix('.resume')
    temp=base.with_suffix('.tmp')
    first=0
    elapsed=0.
    if a.resume:
        if path.exists():
            raise FileExistsError(path)
        state=torch.load(resume,map_location=a.device,weights_only=True)
        for k in ('config','train_sha','cal_sha','steps','seed','batch','lr','code'):
            if state[k]!=dict(config=cfg,steps=a.steps,seed=a.seed,batch=a.batch,lr=a.lr,**meta)[k]:
                raise ValueError(k)
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        first,elapsed=state['step'],state['seconds']
        del state
        emit(restart=first)
    elif log.exists() or path.exists() or resume.exists():
        raise FileExistsError(log)
    emit(config=cfg,params=count,**meta)
    start=anchor=stamp(a.device)
    old=first
    losses=[]
    for i,ids in enumerate(order[first:].unbind(),first+1):
        warm=min(100,max(2,a.steps//10))
        rate=a.lr*min(i/warm,1)*(.55+.45*math.cos(math.pi*max(0,i-warm)/max(1,a.steps-warm)))
        for g in opt.param_groups:
            g['lr']=rate
        xy=trainset[ids[:,None]*a.length+offsets].long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(a.device,dtype=torch.bfloat16,enabled=cuda):
            z,aux=m(xy[:,:-1])
            loss=F.cross_entropy(z.flatten(0,1),xy[:,1:].reshape(-1))
        (loss+.01*aux).backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        losses.append(loss.detach())
        for event in m.update(opt,i,a.steps):
            emit(edit=event)
        if i==5 or i%a.interval==0 or i==a.steps:
            stop=stamp(a.device)
            segment=stop-anchor
            elapsed+=segment
            if not torch.isfinite(norm):
                raise FloatingPointError(i)
            val,load=evaluate(m,docs,a.length,a.batch)
            emit(step=i,tokens=i*nt,seconds=elapsed,tps=(i-old)*nt/segment,
                 train=torch.stack(losses).mean().item(),cal=sum(val)/len(val),
                 wall=stamp(a.device)-start,norm=norm.item(),lr=rate,load=load,docs=val)
            if a.save and i%a.save==0 and i<a.steps:
                torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),config=cfg,
                                seed=a.seed,batch=a.batch,lr=a.lr,step=i,steps=a.steps,
                                seconds=elapsed,**meta),temp)
                temp.replace(resume)
            losses.clear()
            old=i
            anchor=stamp(a.device)
    peak=torch.cuda.max_memory_allocated() if cuda else 0
    torch.save(dict(model=m.state_dict(),config=cfg,seed=a.seed,step=a.steps,steps=a.steps),temp)
    temp.replace(path)
    state=torch.load(path,map_location='cpu',weights_only=True)
    check=LM(**state['config'])
    check.load_state_dict(state['model'])
    unique=sum(p.numel() for p in check.parameters())
    assert unique==count
    for k,v in m.state_dict().items():
        assert torch.equal(v.cpu(),check.state_dict()[k])
    emit(sha256=digest(path),disk=path.stat().st_size,unique=unique,peak=peak,
         total=stamp(a.device)-start)

if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--kinds',nargs='+',default=['mid','full'])
    p.add_argument('--link',default='sum')
    p.add_argument('--transfer',default=False,choices=['shared','shared_aligned','independent_aligned'])
    p.add_argument('--resume',action='store_true')
    p.add_argument('--halves',action='store_true')
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--cal',type=Path)
    for k,v in dict(scale=38,depth=2,save=0,steps=40,batch=32,length=256,d=512,layers=10,seed=25,interval=20,docs=4,lr=.0006).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a=p.parse_args()
    assert 4096%a.length==0 and 1<=a.docs<=64
    a.out.mkdir(exist_ok=True,parents=True)
    x,tx=read(a.root,'train',a.device)
    y,ty=read(a.cal or a.root,'cal',a.device)
    meta=dict(train_sha=tx,cal_sha=ty,torch_version=str(torch.__version__),
              args={k:str(v) for k,v in vars(a).items()},
              code={f:digest(Path(__file__).with_name(f)) for f in ('train.py','model.py')})
    import importlib
    for use,mod in [(a.halves,'mosaic26.a.halves'),(set(a.kinds)&{'mid','tree','spec','full'},'mosaic26.e.reuse'),(set(a.kinds)&{'spec','full'},'mosaic26.a.policy'),(a.transfer,'mosaic26.c.bank')]:
        if use:
            meta['code'][mod]=digest(Path(importlib.import_module(mod).__file__))
    for kind in a.kinds:
        train(a,kind,x,y.view(-1,4097)[:a.docs],meta)
