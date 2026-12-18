"""Train from scratch. JSON config, deterministic packed train stream, isolated eval docs."""
import argparse
import importlib
import random
import shutil
import hashlib
import json
import math
import time
from pathlib import Path

import os
import sys
if __name__ == '__main__' and {'--graph','--deterministic'}.intersection(sys.argv[1:]):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F

def batch_at(train, step, b, t):
    size = b*t
    start = ((step-1)*size) % len(train)
    window = train[start:start+size+1]
    if window.numel() <= size:
        window = torch.cat((window, train[:size+1-window.numel()]))
    return window[:-1].view(b, t), window[1:].view(b, t)


def loss(model, x, y, amp, reduction="mean"):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction=reduction)


def stats(total, count):
    return dict(nll_sum=total, tokens=count, ppl=math.exp(total/count))


@torch.no_grad()
def evaluate(model, root, split, b, t, device, amp, limit=0):
    model.eval()
    data = np.fromfile(root / (split+".bin"), dtype="<u2")
    offsets = np.fromfile(root / (split+".idx"), dtype="<i8")
    rows, ids, sizes = [], [], []
    for i, (a, z) in enumerate(zip(offsets, offsets[1:])):
        if limit and i >= limit:
            break
        for j in range(a, z-1, t):
            part = data[j:min(j+t+1, z)]
            rows.append(np.pad(part, (0, t+1-len(part))))
            ids.append(i)
            sizes.append(len(part)-1)
    data = torch.as_tensor(np.stack(rows), dtype=torch.long, device=device)
    losses = []
    for batch in data.split(b):
        losses.append(loss(model, batch[:, :-1], batch[:, 1:], amp, "none").view(-1, t))
    vals = torch.cat(losses).float().cpu().numpy()
    sums = np.bincount(ids, np.where(np.arange(t) < np.array(sizes)[:, None], vals, 0).sum(1, dtype=float))
    counts = np.bincount(ids, sizes)
    docs = [dict(doc_id=i, nll_sum=float(s), tokens=int(n)) for i, (s,n) in enumerate(zip(sums, counts))]
    model.train()
    return dict(**stats(float(sums.sum()), int(counts.sum())), docs=docs)



def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, default=str, allow_nan=False), encoding='utf8')
    tmp.replace(p)


from core.model import Decoder, Primitive


def paired_hashes(model, train_cpu, b, t, train_sha):
    init = hashlib.sha256()
    for name, param in model.named_parameters():
        if not name.startswith('ffn.'):
            init.update(name.encode()+b'\0')
            init.update(param.detach().contiguous().numpy())
    stream = hashlib.sha256(f'{train_sha}:{b}:{t}'.encode())
    for step in range(1,1025):
        for batch in batch_at(train_cpu,step,b,t):
            stream.update(batch.numpy())
    return dict(init_rest_sha256=init.hexdigest(),stream_sha256=stream.hexdigest())


def save_weights(model, path):
    state = model.state_dict()
    payload = sum(t.numel()*t.element_size() for t in state.values())
    required = 10 * 2**30 + payload + 64 * 2**20
    free = shutil.disk_usage(path.parent).free
    if free <= required:
        raise OSError(f"DISK_RESERVE: checkpoint skipped at {path}, free={free}, need >{required} bytes")
    if path.exists():
        raise FileExistsError(path)
    torch.save(state,path)
    return dict(free_before=free, payload=payload, required_exclusive=required,
                file_bytes=path.stat().st_size)


def run(a):
    wall_start=time.perf_counter()
    out, data, device = a.out, a.data, a.device
    if a.graph or a.deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        a.deterministic = True
    gpu = device == 'cuda'
    sync = torch.cuda.synchronize if gpu else lambda: None
    b,t = a.batch,a.context
    out.mkdir(parents=True, exist_ok=True)
    if (out/'args.json').exists():
        raise FileExistsError(out)
    if not 0 <= a.stop_at <= a.steps or a.steps < 1 or not 0 <= a.seconds < math.inf:
        raise ValueError("Invalid training budget")
    if a.variant.startswith("conflict_a:") and (a.graph or a.probe_a):
        raise ValueError("Conflict ablation requires eager training without probe")
    if a.probe_a and (a.graph or a.seconds):
        raise ValueError("Diagnostic pilots only")
    write(out/'args.json',vars(a))
    files = {n:sha(data/n) for n in ('train.bin','dev.bin','dev.idx','tokenizer.json')}
    train = torch.from_numpy(np.fromfile(data/'train.bin','<u2').astype('int32'))
    assert len(train)>b*t
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    model = build_model(a.variant, a.seed, **{k:getattr(a,k) for k in ('d','layers','heads','hidden','context')})
    fingerprints = paired_hashes(model,train,b,t,files['train.bin'])
    train = train.to(device)
    model.to(device)
    from optim_a import make_optimizer, set_lr, group_summary
    opt = make_optimizer(model,a.lr,gpu,a.ffn_lr,a.local_lr)
    meta = dict(**fingerprints,graph=a.graph,deterministic=torch.are_deterministic_algorithms_enabled(),
                workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),groups=group_summary(opt),files=files,params=sum(p.numel() for p in model.parameters()),variant=a.variant,seed=a.seed)
    if hasattr(model.ffn,'stats'):
        write(out/'ffn.json',model.ffn.stats())
    print(meta,flush=True)
    write(out/'meta.json',meta)
    step = 0
    elapsed = 0.
    stop = a.stop_at or a.steps
    sync()
    prepare_start=time.perf_counter()
    graph = None
    if a.graph:
        from accelerate18 import TrainGraph
        graph = TrainGraph(model,*batch_at(train,1,b,t),amp=gpu)
        print('graph preparation s',graph.prepare_s,flush=True)
    elif a.seconds:
        # Prime kernels without changing the model or optimizer.
        for _ in range(3):
            x,y=batch_at(train,1,b,t)
            loss(model,x,y.long(),gpu).backward()
            opt.zero_grad(set_to_none=True)
    sync()
    start=time.perf_counter()
    prepare_s=start-prepare_start
    with (out/'metrics.jsonl').open('x',encoding='utf8') as log:
        while step<stop:
            f = elapsed/a.seconds if a.seconds else step/a.steps
            lr = a.lr*(min(1,(f+1/a.steps)/.05) if f<.05 else .55+.45*math.cos(math.pi*(f-.05)/.95))
            set_lr(opt,lr)
            step += 1
            x,y=batch_at(train,step,b,t)
            if graph is None:
                opt.zero_grad(set_to_none=True)
                v=loss(model,x,y.long(),gpu)
                v.backward()
            else:
                v=graph(x,y)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if a.probe_a and step in (1,256,stop):
                sync()
                ts=time.perf_counter()
                from probe_a import probe_step
                write(out/f'probe_{step}.json',probe_step(model,opt,*batch_at(train,1,b,t),gpu,loss))
                sync()
                start+=time.perf_counter()-ts
            else:
                opt.step()
            if a.seconds:
                sync()
                elapsed=time.perf_counter()-start
                if elapsed >= a.seconds:
                    stop=step
            if step==1 or step%a.log_every==0 or step==stop:
                if not a.seconds:
                    sync()
                    elapsed=time.perf_counter()-start
                row=json.dumps(dict(step=step,seconds=elapsed,lr=lr,loss=v.item(),tok_s=step*b*t/elapsed,
                                    peak_bytes=torch.cuda.max_memory_allocated() if gpu else 0),allow_nan=False)
                print(row,file=log,flush=True)
                print(row,flush=True)
            if step<stop and a.eval_every and step%a.eval_every==0:
                ts=time.perf_counter()
                write(out/f'dev_{step}.json',evaluate(model,data,'dev',b,t,device,gpu,a.dev_docs))
                sync()
                start+=time.perf_counter()-ts
    result=dict(**meta,prepare_s=prepare_s,graph_prepare_s=graph.prepare_s if graph else 0.,step=step,seconds=elapsed,tokens=step*b*t)
    if a.save:
        path=out/'weights.pt'
        result['checkpoint_space']=save_weights(model,path)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        result['sha256']=sha(path)
    result['dev']=evaluate(model,data,'dev',b,t,device,gpu,a.dev_docs)
    result['wall_seconds']=time.perf_counter()-wall_start
    result['budget_met']=elapsed>=a.seconds
    write(out/'result.json',result)
    print('dev',result['dev']['ppl'],flush=True)


class Narrow(torch.nn.ModuleList):
    def forward(self,x,i):
        return self[i](x)


def build_model(variant='narrow',seed=180701,d=1024,layers=12,heads=16,hidden=3072,context=512):
    torch.manual_seed(seed)
    model=Decoder(None,d=d,layers=layers,heads=heads,hidden=hidden,context=context)
    if variant=='narrow':
        model.ffn=Narrow()
        width=hidden//6
        for _ in range(layers):
            p=Primitive(d,width)
            torch.nn.init.normal_(p.up.weight,std=d**-.5)
            torch.nn.init.normal_(p.down.weight,std=(2*layers*width)**-.5)
            model.ffn.append(p)
    else:
        mod,name=variant.split(':',1)
        model.ffn=importlib.import_module(mod).build(name,d=d,layers=layers,hidden=hidden)
    return model


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variant',default='narrow')
    p.add_argument('--data',type=Path,default=Path(r'D:\MosaicXV\extended'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--save',action='store_true')
    p.add_argument('--seconds',type=float,default=0.,help='Synced train seconds excluding dev, capped by --steps')
    p.add_argument('--probe-a',action='store_true')
    p.add_argument('--graph',action='store_true',help='CUDA graph with deterministic algorithms')
    p.add_argument('--deterministic',action='store_true',help='Deterministic kernels even without graph')
    p.add_argument('--ffn-lr',type=float)
    p.add_argument('--local-lr',type=float)
    p.add_argument('--device',default='cuda')
    p.add_argument('--lr',type=float,default=.00075)
    for k,v in dict(seed=180701,steps=8192,batch=16,context=512,d=1024,layers=12,heads=16,
                    hidden=3072,log_every=32,eval_every=1024,stop_at=0,dev_docs=0).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    run(p.parse_args())
