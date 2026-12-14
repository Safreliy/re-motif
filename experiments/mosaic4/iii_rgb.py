"""Mosaic III HL on all RGB values, with hard export to the IV graph IR."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
import data
import graph
import search


def load_iii():
    here = Path(__file__).resolve().parent
    path = here.parent/'mosaic3'/'model.py'
    if not path.exists():
        path = here/'iii_original.py'
    raw = path.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(raw).hexdigest()!='a9841b50b3136b3c2440054bb543199f9f91101aca1780d5ee218570869e6813':
        raise RuntimeError('unexpected Mosaic III model.py')
    spec = importlib.util.spec_from_file_location('mosaic_iii_original',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Mosaic


Mosaic = load_iii()


def make_net(seed,map_seeds,library=None):
    # Identity readout is used only for testing against Mosaic.forward.
    net = Mosaic(W=48,L=4,K=16,M=32,T=len(map_seeds),C=48,hier=True,
                 route='learned',seed=seed,map_seed=map_seeds,library=library,head=False)
    return net


def patches(x):
    t,b = x.shape[:2]
    return x.reshape(t,b,3,8,4,8,4).permute(0,1,3,5,2,4,6).reshape(t,b*64,48)


def feature(net,x,tau=1.,selection='hard'):
    t,b = x.shape[:2]
    z = patches(x)
    a,v = net.matrices(tau,selection)
    for aa,vv in zip(a.unbind(1),v.unbind(1)):
        z = z.bmm(aa).tanh().bmm(vv).tanh()
    return z.reshape(t,b,2,4,2,4,48).mean((3,5)).flatten(2)


@torch.enable_grad()
def fit(sets,seed,map_seeds,classes,steps,batch,library=None):
    device = sets[0][0].device
    net = make_net(seed,map_seeds,library).to(device)
    if library is not None:
        assert not net.bank.requires_grad and not net.defs.requires_grad
    gen = torch.Generator(device=device).manual_seed(seed+4199)
    t = len(sets)
    head = torch.nn.Parameter(torch.randn(t,192,classes,device=device,generator=gen)/math.sqrt(192))
    bias = torch.nn.Parameter(torch.zeros(t,1,classes,device=device))
    groups = [dict(params=[p],lr=.1 if 'logits' in n else .01) for n,p in net.named_parameters()]
    groups.append(dict(params=[head,bias],lr=.02))
    opt = torch.optim.Adam(groups)
    sizes = torch.tensor([len(x) for x,y in sets],device=device)
    idx = (torch.rand(steps,t,batch,device=device,generator=gen)*sizes[:,None]).long()
    idx += (sizes.cumsum(0)-sizes)[:,None]
    x,y = [torch.cat(z) for z in zip(*sets)]
    initial = net.addr_logits.detach().argmax(-1)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        f = feature(net,x[idx[i]],.25**(i/max(steps-1,1)),'ste')
        loss = F.cross_entropy((f.bmm(head)+bias).flatten(0,1),y[idx[i]].flatten())
        ((loss+net.penalty())*t).backward()
        opt.step()
    with torch.no_grad():
        stats = dict(steps=steps,batch=batch,images=steps*t*batch,loss=float(loss),
                     route_change=float((net.route_logits.argmax(-1)!=net.initial_routes).float().mean()),
                     address_change=float((net.addr_logits.argmax(-1)!=initial).float().mean()))
        assert math.isfinite(stats['loss'])
        if library is not None:
            for k,v in net.library().items():
                assert torch.equal(v.cpu(),library[k].cpu())
    return net,stats


@torch.no_grad()
def lower(net,task=0):
    """One 2->2 macro per placement, followed by one shared tanh per target."""
    source = net.library()
    bank = source['bank']
    w = bank.new_zeros(17,3)
    w[:16,:2] = bank
    w[-1,:2] = 1/math.sqrt(2)
    defs = source['defs'].tolist()
    lib = [dict(n=2,addr=rows[stage],act=[act,act],gen=0)
           for stage,act in enumerate(['tanh','id']) for rows in defs]
    lib.append(dict(n=2,addr=[16],act=['tanh'],gen=0))
    lib.extend(dict(n=2,nodes=[[i,[0,1]],[32+i,[2,3]]],out=[4,5],gen=1)
               for i in range(32))
    ids = net.addr_logits[task].argmax(-1).tolist()
    routes = net.route_logits[task].argmax(-1).tolist()
    sources = net.sources.tolist()
    targets = net.targets.tolist()
    first = 0
    nodes = []
    for level in range(4):
        inbound = [[] for _ in range(48)]
        for i,k in enumerate(ids[level]):
            j = sources[level][i][1+routes[level][i]]
            nodes.append([65+k,[first+i,first+j]])
            for port,dst in enumerate(targets[level][i]):
                inbound[dst].append(first+48+2*i+port)
        assert all(len(pair)==2 for pair in inbound)
        nodes.extend([64,pair] for pair in inbound)
        first += 144
    g = dict(n=48,nodes=nodes,out=list(range(first,first+48)))
    graph.validate(lib,w)
    return lib,w,g


@torch.no_grad()
def hard_model(net,x,y,classes):
    lib,w,g = lower(net)
    p = graph.Program(lib,[g]).to(x.device)
    f = torch.cat([p(z,w)[0] for z in x.split(128)])
    reference = feature(net,x[:32].unsqueeze(0))[0]
    error = float((reference-f[:32]).abs().max())
    if not error<2e-4:
        raise ValueError(f'III lowering error {error}')
    h = search.ridge(f,y,classes,.1)
    assert torch.isfinite(h).all()
    return dict(lib=lib,w=w.cpu(),map=g,head=h.cpu()),p,w,h,error


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete(path,row):
    if not path.exists() or not path.with_suffix('.pt').exists():
        return False
    saved = json.loads(path.read_text())
    if not all(saved.get(k)==v for k,v in row.items()):
        raise ValueError(f'configuration mismatch {path}')
    return saved.get('sha256')==digest(path.with_suffix('.pt'))


def save(root,index,state,row):
    import runner
    pt = root/f'{index:05}.pt'
    tmp = pt.with_suffix('.pt.tmp')
    torch.save(state,tmp)
    tmp.replace(pt)
    row.update(sha256=digest(pt),checkpoint=pt.as_posix())
    runner.save(pt.with_suffix('.json'),row)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def run(bank,manifest,take,config):
    root = Path(config['root'])
    stage = config['stage']
    assert stage in ('source','validation','test')
    count = 0
    for seed in config.get('seeds',range(5)):
        if stage=='source':
            steps = config.get('steps',1000)
            batch = config.get('batch',64)
            row = dict(method='iii_exact_source',seed=seed,steps=steps,batch=batch)
            if complete(root/f'{seed:05}.json',row):
                continue
            tasks = [manifest[f'c{i:02}'] for i in range(10)]
            sets = [take(bank,t,t['fit']) for t in tasks]
            torch.cuda.reset_peak_memory_stats()
            row['start'] = time.time()
            tic = stamp()
            net,log = fit(sets,seed,[seed*100000+i for i in range(10)],5,steps,batch)
            state = {k:v.cpu() for k,v in net.library().items()}
            # Verify the trained hard source map against the historical kernel.
            sample = sets[0][0][:16]
            lib,w,g = lower(net)
            z = graph.Program(lib,[g]).to(w.device)(sample,w)[0]
            original = net(patches(sample.unsqueeze(0).expand(10,-1,-1,-1,-1)),
                           selection='hard')[0].reshape(16,2,4,2,4,48).mean((2,4)).flatten(1)
            log['hard_error'] = float((z-original).abs().max())
            if not log['hard_error']<2e-4:
                raise ValueError('source mismatch with III')
            elapsed = stamp()-tic
            log.update(peak_bytes=torch.cuda.max_memory_allocated(),images_s=log['images']/elapsed)
            row.update(end=time.time(),seconds=elapsed,log=log)
            save(root,seed,state,row)
            del net
            count += 1
            continue
        source = Path(config['source'])/f'{seed:05}.pt'
        sha = digest(source)
        assert sha==json.loads(source.with_suffix('.json').read_text())['sha256']
        library = torch.load(source,map_location='cpu',weights_only=True)
        steps,batch = config.get('steps',200),config.get('batch',128)
        k = config.get('k',100)
        tasks = ['c10','c11'] if stage=='validation' else [f'c{i:02}' for i in range(12,20)]+['c10all']
        for rep in range(3):
            for position,name in enumerate(tasks):
                index = (seed*3+rep)*len(tasks)+position
                row = dict(method='iii_exact',seed=seed,support=rep,k=k,task=name,
                           source=source.as_posix(),source_sha=sha,steps=steps,batch=batch,split=stage)
                if complete(root/f'{index:05}.json',row):
                    continue
                t = manifest[name]
                x,y = take(bank,t,[v[:k] for v in t['support'][str(rep)]])
                classes = len(t['classes'])
                key = data.adapt_seed(name,seed,rep)
                torch.cuda.reset_peak_memory_stats()
                row['start'] = time.time()
                tic = stamp()
                net,log = fit([(x,y)],key,[key],classes,steps,batch,library)
                state,p,w,h,error = hard_model(net,x,y,classes)
                seconds = stamp()-tic
                log.update(fit_s=seconds,images_s=log['images']/seconds,hard_error=error)
                xt,yt = (take(bank,t,t['test'],'test') if stage=='test'
                         else take(bank,t,t['hold']))
                tic = stamp()
                pred = torch.cat([graph.predict(p(chunk,w)[0],h).argmax(-1) for chunk in xt.split(128)])
                eval_s = stamp()-tic
                log.update(eval_s=eval_s,peak_bytes=torch.cuda.max_memory_allocated())
                row.update(seconds=seconds+eval_s,end=time.time(),correct=int((pred==yt).sum()),
                           pred=pred.tolist(),n=len(yt),log=log)
                save(root,index,state,row)
                del net,p,w,h,xt,yt
                count += 1
    return dict(count=count,stage=stage)

