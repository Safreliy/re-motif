"""GPU runner. Run with python experiments/mosaic3/train.py jobs.json --data data --out logs."""
import argparse
import base64
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import data
from controls import Control, pixels
from bench import atomic, measure, Monitor, stamp


def digest(x):
    return hashlib.sha256(x).hexdigest()


def code_hashes():
    here = Path(__file__).parent
    return {f.name:digest(f.read_bytes()) for f in here.glob('*.py')
            if f.stem in ('data','train','model','controls','bench','graph')}


def derived(*keys):
    return int(digest(json.dumps(keys).encode())[:8],16)


@lru_cache(48)
def batch(root, dataset, task, split, shot, rep, width):
    x, y, ids = data.load(root,dataset,max(task,0),split,shot,rep)
    X = torch.cat([pixels(t.cuda(),width) for t in torch.from_numpy(x.copy()).split(2048)])
    Y = torch.from_numpy(y.copy()).cuda().long()
    assert X.shape == (len(Y),width) and ids.shape == (len(Y),)
    return X,Y,ids


def gather(root, cfg, split):
    support = split == "train"
    groups = [batch(root,cfg['dataset'],t,split,cfg['shot'] if support else None,
                    cfg['rep'] if support else 0,cfg['W']) for t in cfg['tasks']]
    X,Y,ids = zip(*groups)
    return torch.stack(X),torch.stack(Y),np.stack(ids)


def fit(net, cfg, x, y, limit):
    T,N,W = x.shape
    steps,B = cfg['steps'],min(N,cfg['batch'])
    rng = torch.Generator(device=x.device).manual_seed(derived(
        'batch',cfg['seed'],cfg['rep'],cfg['dataset'],cfg['tasks'],cfg['shot']))
    # Sample on device, with replacement. Full support when B=N.
    idx = None if N==B else torch.randint(N,(steps,T,B),generator=rng,device=x.device)
    t = torch.arange(T,device=x.device)[:,None]
    opt = torch.optim.Adam(groups(net,cfg),fused=True)
    trace = []
    start = stamp()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for i in range(steps):
        if i%20 == 0 and time.time() >= limit:
            raise TimeoutError("Queue wall limit")
        X,Y = (x,y) if idx is None else (x[t,idx[i]], y[t,idx[i]])
        opt.zero_grad(set_to_none=True)
        tau = cfg['tau']**(i/max(1,steps-1))
        logits = net(X,tau=tau)
        loss = F.cross_entropy(logits.flatten(0,1),Y.flatten())*T
        loss = penalize(net, cfg, loss)
        loss.backward()
        if i in (0,steps//2,steps-1):
            trace.append(dict(step=i+1,loss=loss.item()/T,tau=tau,
                              grad={n:p.grad.norm().item() for n,p in net.named_parameters()
                                    if p.grad is not None}))
        opt.step()
    elapsed = stamp()-start
    return dict(train_s=elapsed, peak_mb=torch.cuda.max_memory_allocated()/1e6,
                allocated_mb=base/1e6, batch_tasks=T, batch=B, trace=trace)


def cases(x,y,ids,p):
    pred = p.argmax(-1)
    indices = [int(j) for mask in (pred==y,pred!=y) for j in mask.nonzero().flatten()[:2]]
    return [dict(x=x[i].tolist(),y=int(y[i]),id=int(ids[i]),logits=p[i].tolist())
            for i in indices]


def describe(x,y,ids):
    return dict(n=len(ids),ids_hash=digest(ids.astype("<i8").tobytes()),
                first_id=int(ids[0]), labels=torch.bincount(y).tolist(),
                mean=x.mean().item(),std=x.std().item())


def scores(y,p,C,store):
    pred = p.argmax(-1)
    correct = int((pred==y).sum())
    cm = torch.bincount(y*C+pred,minlength=C*C).reshape(C,C)
    labels = pred.cpu().numpy().astype('u1').tobytes()
    return dict(correct=correct,n=len(y),acc=correct/len(y),cm=cm.tolist(),
                pred_hash=digest(labels),pred_b64=base64.b64encode(labels).decode('ascii') if store else None)


def defaults(**kwargs):
    cfg = dict(seed=100,rep=0,W=64,L=4,K=16,M=32,batch=128,tau=.25,
               lr=.02,addr_lr=.1,route_lr=.1,bank_lr=.01,train_head=True,
               steps=200,phase='pilot',export=False,bench=False)
    cfg.update(kwargs)
    cfg['C'] = 5 if cfg['dataset']=='cifar' else 10
    cfg.setdefault('tasks',list(range(12,16)) if cfg['C']==5 else [-1])
    return cfg


def groups(net,cfg):
    buckets = {}
    for n,p in net.named_parameters():
        if not p.requires_grad:
            continue
        lr = cfg[dict(route_logits="route_lr",bank="bank_lr",addr_logits="addr_lr",
                      def_logits="addr_lr").get(n,"lr")]
        buckets.setdefault(lr,[]).append(p)
    return [dict(lr=lr,params=params) for lr,params in buckets.items()]


def penalize(net,cfg,loss):
    return loss if isinstance(net,Control) else loss+net.T*net.penalty()


def make(cfg, out):
    seeds = [derived("map", cfg["dataset"],t,cfg["seed"],cfg["rep"]) for t in cfg["tasks"]]
    if cfg.get("common_init"):
        seeds = [derived("shared",cfg["seed"])]*len(seeds)
    seeds = cfg.get("map_seeds",seeds)
    m = cfg["method"]
    if m in ("mlp","cnn","head"):
        return Control(m,seeds,cfg["W"],cfg["C"])
    from model import Mosaic
    options = {k:cfg[k] for k in ("W","L","K","M","C","seed","gain","bit_weight",
                                  "diversity","route_bias") if k in cfg}
    hier = cfg.get("hier",m in ("hf","hl","random_graph","random_bank","rms","scratch",
                               "random_defs","rms_defs","cycled","frozen_map"))
    route = cfg.get("route","random" if m=="random_graph" else "fixed" if m in ("ff","hf") else "learned")
    args = dict(**options,T=len(seeds),map_seed=seeds,hier=hier,route=route,
                head=cfg["train_head"],free=m=="free")
    lib = None
    if cfg.get("source"):
        lib = json.loads((out.parent/"libraries"/(cfg["source"]+".json")).read_text())
        lib = {k:torch.tensor(v) if v is not None else v for k,v in lib.items()}
    if m in ("random_bank","rms","rms_defs","random_defs"):
        random = Mosaic(**args).library()
        if m in ("rms","rms_defs"):
            random["bank"] *= lib["bank"].norm(dim=-1,keepdim=True)/random["bank"].norm(
                dim=-1,keepdim=True).clamp_min(1e-8)
        else:
            random["bank"] *= cfg.get("scale",1.)
        if m=="rms_defs":
            random["defs"] = lib["defs"]
        if m=="random_defs":
            random["bank"] = lib["bank"]
        lib = random
    if m=="cycled":
        lib["defs"][:,1] = lib["defs"].roll(1,0)[:,1]
    assert lib is not None or cfg.get("pretrain") or m in ("free","scratch")
    net = Mosaic(**args,library=lib)
    if m=="frozen_map":
        net.addr_logits.requires_grad_(False)
        net.route_logits.requires_grad_(False)
    return net


@torch.inference_mode()
def evaluate(net,x,y,xq,yq,cfg):
    base = isinstance(net,Control)
    net.eval()
    t = stamp()
    hard = net if base else net.compile_hard()
    assembly = stamp()-t
    start = stamp()
    p = hard(xq)
    elapsed = stamp()-start
    assert torch.isfinite(p).all()
    ref = p if base else net(xq,selection='hard')
    err = (ref-p).abs().max().item()
    assert err < 1e-4
    stats = dict(assembly_s=assembly,compiled_err=err,**net.cost())
    if cfg.get("quantize"):
        # Independent symmetric post-training int8 scales for shared bank, head and bias.
        # Score after dequantization, using the same integer graph addresses.
        with torch.no_grad():
            before = []
            sizes = {}
            for n in ("bank","head","bias"):
                w = getattr(net,n)
                before.append((w,w.clone()))
                dims = tuple(range(w.ndim)) if n=="bank" else tuple(range(1,w.ndim))
                scale = w.abs().amax(dim=dims,keepdim=True).clamp_min(1e-12)/127
                w.copy_((w/scale).round().clamp(-127,127)*scale)
                sizes[n] = 8*w.numel()//scale.numel()+32
            q = net.compile_hard()(xq)
            stats.update(q8_bits=sizes,q8_agree=(q.argmax(-1)==p.argmax(-1)).sum(1).tolist(),
                         q8_correct=(q.argmax(-1)==yq).sum(1).tolist())
            for w,saved in before:
                w.copy_(saved)
    if cfg["bench"]:
        if not base:
            stats['assembly'] = measure(net.compile_hard,count=20)
        for n in (1,32,256):
            z = xq[:,:n].contiguous()
            stats[str(n)] = measure(lambda:hard(z))
    return p,(hard(x).argmax(-1)==y).float().mean(1).tolist(),elapsed,stats


def run(cfg,a,monitor):
    out = a.out
    key = cfg['id']
    test = cfg['phase']=='test'
    if cfg.get("pretrain") and test:
        raise ValueError("Source queries must use train holdouts")
    if test and not a.freeze:
        raise ValueError('supply the freeze commit before opening test')
    tasks = cfg['tasks']
    paths = [out/(key+'_'+str(t)+'.json') for t in tasks]
    if all(p.exists() for p in paths):
        for p in paths:
            old = json.loads(p.read_text())
            assert old['config']==cfg and old['code']==a.code
        print('resume',key)
        return
    if time.time()>=a.limit:
        raise TimeoutError(key)
    x,y,ids = gather(a.data,cfg,'train')
    xq,yq,qids = gather(a.data,cfg,'test' if test else 'val')
    torch.manual_seed(cfg['seed'])
    net = make(cfg,out).cuda()
    monitor.status.update(job=key)
    if cfg.get('source') and not isinstance(net,Control):
        original = net.library()
        assert not net.bank.requires_grad and not hasattr(net,'def_logits')
    fit_stats = fit(net,cfg,x,y,a.limit)
    if cfg.get('source') and not isinstance(net,Control):
        assert all(torch.equal(original[n],v) for n,v in net.library().items() if v is not None)
        fit_stats['library_hash'] = digest(b''.join(v.cpu().numpy().tobytes()
                                                   for v in original.values() if v is not None))

    if cfg.get('pretrain'):
        lib = {k:None if v is None else v.tolist() for k,v in net.library().items()}
        atomic(out.parent/'libraries'/(key+'.json'),lib)
    p,acc_train,elapsed,stats = evaluate(net,x,y,xq,yq,cfg)
    diag = [{} for _ in tasks]
    ablate = [{} for _ in tasks]
    if not isinstance(net,Control):
        from graph import diagnostics, ablations
        diag = diagnostics(net)
        if not cfg.get('pretrain') and (net.hier or net.route=='learned'):
            ablate = ablations(net,xq,yq)
    rows = []
    for i,(task,path) in enumerate(zip(tasks,paths)):
        name = None
        if cfg['export'] and not isinstance(net,Control):
            name = path.name
            obj = net.export(i)
            obj.update(id=path.stem)
            if cfg.get("examples",True):
                obj["examples"] = cases(xq[i],yq[i],qids[i],p[i])
            atomic(out.parent/'models'/name,obj)
        row = {k:cfg[k] for k in ('dataset','phase','method','seed','rep','shot','steps')}
        row.update(id=path.stem,task=task,model=name,config=cfg,code=a.code,
                   scores_train=acc_train[i],freeze=a.freeze,eval_s=elapsed,stats=stats,diagnostics=diag[i],ablations=ablate[i],
                   support=describe(x[i],y[i],ids[i]),query=describe(xq[i],yq[i],qids[i]),
                   **scores(yq[i],p[i],cfg['C'],test),**fit_stats)
        rows.append(row['acc'])
        atomic(path,row)
    print(key,'steps',cfg['steps'],'seconds',round(fit_stats['train_s'],3),'acc',rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('jobs',type=Path)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('logs'))
    parser.add_argument('--limit',type=float,default=time.time()+600,help="UTC Unix deadline")
    parser.add_argument('--freeze')
    a = parser.parse_args()
    a.code = code_hashes()
    print("pid",os.getpid(),a.code)
    for d in (a.out,a.out.parent/"models",a.out.parent/"libraries"):
        d.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    data.verify(a.data)
    with Monitor(a.out.parent/(a.jobs.stem+'.monitor.json'),a.limit) as monitor:
        for job in json.loads(a.jobs.read_text()):
            run(defaults(**job),a,monitor)


if __name__=='__main__':
    main()
