"""Q11 A. Executed from run root via cache_bootstrap.py."""
import argparse, base64, copy, hashlib, json, math, sys, zlib
from pathlib import Path
from time import perf_counter as clock, time
started = clock()
import numpy as np
import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
pilot = here.parent/'pilot'
sys.path.insert(0,str(pilot))
from causal import (T, Net, Bank, init_ids, usage, export, reload, evaluate,
                    data, encode, layout, sha)
import causal

PANEL = '769d296e51abaff4e07cda9a87b2a51c0c11941993cf3bd2d38eaaea3b46601a'
SOURCE = '883ed1ee7661f39b1b4a88e13eaa370e77206d79de262e5192fa2fc05b49b05e'
RECIPE = 'e39b5a192062792e1dbe8d0414125918a0b99912cbca98b1937d2564467216cd'

def make_panel(records,top,device):
    panels,info = [],[]
    for i,a in records:
        z = encode(a,top)
        skip = 0 if z[0]<447 else 3
        n = math.ceil((len(z)-1)/T)
        b = np.full(n*T+1,-100,np.int32)
        b[:len(z)] = z
        panels.append(np.lib.stride_tricks.sliding_window_view(b,T+1)[::T])
        info.append((i,n,len(a)-1,len(z)-1-skip,skip))
    return torch.tensor(np.concatenate(panels),dtype=torch.long,device=device),info

def reserve(top,device):
    meta = (here/'panel.json').read_bytes()
    assert sha(meta)==PANEL
    p = json.loads(meta)
    raw = (here/'panel.i32').read_bytes()
    assert sha(raw)==p['sha']
    pos,records = 0,[]
    for d in p['docs']:
        a = np.frombuffer(raw,'<i4',d['tokens'],pos)
        assert sha(a.tobytes())==d['sha']
        records.append((d['id'],a))
        pos += a.nbytes
    assert pos==len(raw) and len(records)==128
    return make_panel(records,top,device)

def digest_order(pool,cfg,steps):
    # Count starts of original tokens among training labels (incl. escapes).
    counts = (pool[:,1:]<=447).sum(1).cpu().numpy()
    rng = np.random.default_rng(cfg.seed)
    remaining = steps*cfg.batch
    digest,total = hashlib.sha256(),0
    while remaining:
        idx = rng.permutation(len(pool))[:remaining]
        remaining -= len(idx)
        total += int(counts[idx].sum())
        digest.update(idx.astype('<i8').tobytes())
    return digest.hexdigest(),total

# Q10 causal.train, identical optimization through train_s. Retain two
# extra late states in memory, then serialize and select off the train clock.
def train(cfg, arm, dataset, capture=None):
    top,pool,panel,info,_ = dataset
    gpu = pool.is_cuda
    device = pool.device
    def now():
        if gpu:
            torch.cuda.synchronize()
        return clock()
    torch.manual_seed(cfg.seed)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t0 = now()
    rng = np.random.default_rng(cfg.seed)
    net = Net(cfg.depth,cfg.drop).to(device)
    bank = Bank(arm,cfg.depth,grid=cfg.grid,rms=cfg.rms).to(device)
    def opt(b):
        groups = [dict(params=net.parameters(),mult=1.,weight_decay=.05)]
        for k,v in b.named_parameters():
            mult = dict(addr=cfg.addr, maps=2., step=cfg.scale, bias=cfg.scale).get(k,1.)
            if cfg.grid:
                mult = dict(coord=cfg.addr,book=cfg.scale,delta=cfg.scale).get(k,mult)
            groups.append(dict(params=[v],mult=mult,weight_decay=.05 if k in ('w','coord') else 0.))
        return torch.optim.AdamW(groups,lr=cfg.lr,betas=(.9,.98),fused=gpu)
    adam = opt(bank)
    before = init_ids(bank)
    order = np.empty(0,np.int64)
    trace, cost, step = [], 0., 0
    frac = 0.
    history = []
    probe_times = iter((.125,.25,.5,.75,2.))
    probe_at = next(probe_times)
    sample = panel[:32]
    loss_sum = pool.new_zeros((),dtype=torch.float)
    recent = 0
    prefix = hashlib.sha256()
    dense_steps = 0
    checkpoints = []
    initial_params = sum(p.numel() for p in [*net.parameters(),*bank.parameters()])
    while frac < 1:
        if bank.kind in ('post','postvq') and frac >= cfg.convert:
            tc = now()
            dense_steps = step
            if arm == 'post':
                bank = Bank('scalar',cfg.depth,bank.w)
            else:
                if cfg.grid:
                    bank = Bank('private',cfg.depth,bank.w,grid=True,rms=cfg.rms).to(device)
                else:
                    raise ValueError('grid required')
            before = init_ids(bank)
            adam = opt(bank)
            cost = now()-tc
        if len(order) < cfg.batch:
            order = np.concatenate((order,rng.permutation(len(pool))))
        idx,order = order[:cfg.batch],order[cfg.batch:]
        prefix.update(idx.astype('<i8').tobytes())
        z = pool[torch.as_tensor(idx,device=device)]
        lr = cfg.lr*min((frac+.005)/.08,1)*(.55+.45*math.cos(math.pi*frac))
        for group in adam.param_groups:
            group['lr'] = lr*group['mult']
        adam.zero_grad(set_to_none=True)
        w = bank(.06-.045*frac)
        with torch.autocast(device_type=device.type,enabled=gpu,dtype=torch.bfloat16):
            logits = net(z[:,:-1],w)
            loss = F.cross_entropy(logits.flatten(0,1),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*net.parameters(),*bank.parameters()],1.)
        adam.step()
        step += 1
        recent += 1
        loss_sum += loss.detach()
        if step <= 2 or step%4 == 0 or step == cfg.steps or (not cfg.seconds and step == math.ceil(cfg.convert*cfg.steps)):
            elapsed = now()-t0
            frac = elapsed/cfg.seconds if cfg.seconds else step/cfg.steps
            if len(checkpoints)<2 and frac >= (.8,.9)[len(checkpoints)]:
                assert bank.kind in ("private","scalar")
                checkpoints.append((step,elapsed,copy.deepcopy(net.state_dict()),copy.deepcopy(bank.state_dict())))
            if frac >= probe_at and frac < .99:
                with torch.no_grad():
                    net.eval()
                    y = net(sample[:,:-1].clamp_min(0),bank())
                    dev = F.cross_entropy(y.flatten(0,1),sample[:,1:].flatten())
                    net.train()
                    history.append([step,elapsed,float(dev),bank.kind])
                    probe_at = next(probe_times)
            if len(trace) <= frac*20 or frac >= 1 or step == 1:
                trace.append([step,elapsed,float(loss_sum)/recent,lr,bank.kind])
                recent = 0
                loss_sum.zero_()
    train_s = now()-t0
    assert bank.kind in ('private','scalar') and len(checkpoints)==2
    assert checkpoints[0][0]<checkpoints[1][0]<step
    checkpoints.append((step,train_s,None,None))
    order_sha,original = digest_order(pool,cfg,step)
    assert order_sha==prefix.hexdigest()
    curve,blobs = [],[]
    prev = before
    base_w = None
    with torch.no_grad():
        for j in (2,0,1):
            st,elapsed,ns,bs = checkpoints[j]
            if ns is not None:
                net.load_state_dict(ns)
                bank.load_state_dict(bs)
            t = now()
            blob,ledger,ref = export(net,bank,top)
            te = now()
            audit = []
            top2,student,w2 = reload(blob,device,audit)
            tl = now()
            def check(a,b):
                if not a.numel() and not b.numel():
                    return  # Unused delta, [] vs [0,4,2] in Q10.
                assert a.shape==b.shape and a.dtype==b.dtype
                a,b = a.cpu().contiguous(),b.cpu().contiguous()
                assert torch.equal(a.view(torch.uint8),b.view(torch.uint8)) and torch.isfinite(b).all()
            src = bank(export=True)
            assert np.array_equal(top,top2) and len(src)==len(audit)
            check(ref,w2)
            for a,b in zip(src,audit):
                check(a,b)
            for a,b in zip(net.parameters(),student.parameters()):
                check(a.half().float(),b)
            assert len(blob)==sum(ledger.values())==5479167
            tv = now()
            docs = evaluate(student.eval(),w2,panel,info)
            nll = sum(d[3] for d in docs)/sum(d[1] for d in docs)
            assert math.isfinite(nll)
            row = dict(step=st,elapsed=elapsed,export_s=te-t,load_s=tl-te,verify_s=tv-tl,
                       eval_s=now()-tv,nll=nll,sha=sha(blob),hard_equal=True,
                       hist=usage(bank,before))
            curve.append(row)
            blobs.append(blob)
            decoded_bytes = (w2.numel()+sum(p.numel() for p in student.parameters()))*4
        curve = curve[1:]+curve[:1]
        blobs = blobs[1:]+blobs[:1]
        best = min(range(3),key=lambda i: curve[i]['nll'])
        selected_s = now()-t0
        for row,blob in zip(curve,blobs):
            parts = []
            _,_,w = reload(blob,device,parts)
            ids = parts[0].reshape_as(before)
            row['churn'] = (ids!=prev).float().mean((0,2)).tolist()
            if base_w is not None:
                row['relative_update'] = float((w-base_w).norm()/base_w.norm())
            base_w,prev = w,ids
        params = sum(p.numel() for p in [*net.parameters(),*bank.parameters()])
        result = dict(arm=arm,train_s=train_s,convert_s=cost,selected_s=selected_s,
            steps=step,labels=step*cfg.batch*T,original_starts=original,
            trace=trace,history=history,dense_steps=dense_steps,order_sha=order_sha,
            decoded_bytes=decoded_bytes,params_initial=initial_params,
            opt_state_bytes=sum(v.numel()*v.element_size() for state in adam.state.values()
                                for v in state.values() if isinstance(v,torch.Tensor)),
            ledger=ledger,bytes=len(blob),curve=curve,best=best,params=params)
        if capture is not None:
            for i in sorted({best,2}):
                capture[curve[i]['sha']] = blobs[i]
        result.update(total_s=now()-t0,peak_alloc=torch.cuda.max_memory_allocated() if gpu else None)
        return result

@torch.no_grad()
def seal(capture,panel,info,device):
    scores = {}
    for h,blob in capture.items():
        assert sha(blob)==h
        _,student,w = reload(blob,device)
        docs = evaluate(student.eval(),w,panel,info)
        scores[h] = docs
    raw = json.dumps(scores,allow_nan=False,separators=(',',':')).encode()
    return dict(sha=sha(raw),payload=base64.b64encode(zlib.compress(raw)).decode())

def execute(job,out):
    assert not Path(out).exists()
    assert sha(Path(causal.__file__).read_bytes())==SOURCE
    raw = (pilot/'a-32001.json').read_bytes()
    assert sha(raw)==RECIPE
    recipe = json.loads(raw)
    jobs = (here/'jobs5.json').read_bytes()
    spec = json.loads(jobs)[job]
    assert out==job+'.json'
    layout(256)
    torch.set_num_threads(2)
    dataset = data('.','cuda')
    dev = dataset[1].device
    x = torch.nn.Parameter(torch.zeros(8,device=dev))
    x.sum().backward()
    torch.optim.AdamW([x],fused=True).step()
    with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        net = Net(6).to(dev)
        bank = Bank('private',6,grid=True,rms=False).to(dev)
        net(dataset[1][:128,:-1],bank())
    torch.cuda.synchronize()
    del net,bank
    r = dict(job=job,spec=spec,source=SOURCE,recipe=RECIPE,data=dataset[-1],jobs=sha(jobs),
             setup_s=clock()-started,torch=torch.__version__,runner=sha(Path(__file__).read_bytes()),runs=[])
    for arm in spec['arms']:
        cfg = argparse.Namespace(**{k:spec[k] for k in ('seconds','steps','seed')},
                                 **{k:recipe[k] for k in ('batch','depth','dim')},**recipe['settings'][arm])
        capture = {}
        a = train(cfg,arm,dataset,capture)
        print(arm,a['steps'],a['train_s'],a['curve'][-1]['nll'],a['bytes'],flush=True)
        t = clock()
        if spec['confirm']:
            a['panel'] = PANEL
            a['sealed'] = seal(capture,*reserve(dataset[0],dev),dev)
        else:
            # Exercise serializer only on a subset of fit-dev.
            a['mock'] = seal(capture,dataset[2][:dataset[3][0][1]],dataset[3][:1],dev)
        a['score_s'] = clock()-t
        r['runs'].append(a)
    r.update(elapsed_s=clock()-started,end_utc=time())
    payload = json.dumps(r,allow_nan=False)
    with open(out,'x') as f:
        f.write(payload)

if __name__=='__main__':
    execute(*sys.argv[1:])
