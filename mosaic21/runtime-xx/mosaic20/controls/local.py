"""DP6 matched controls on XX train/dev. Reuse only XIX library functions."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from mosaic19.controls import predict, quant_budget, metrics
from mosaic19.controls.allocate import allocate, cost
from mosaic19.controls.packed import DPExperts, STEPS

SOURCE = 805502976
M8 = 'b3555401b6b01f61c1b826e1a761cda4ddf457d667ed4e2b83cf55e4a2ab622e'


def load(file):
    with file.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    data = torch.load(file, map_location='cpu', weights_only=True)
    docs = [str(i.item() if torch.is_tensor(i) else i) for i in data['doc']]
    assert len(docs) == len(data['x'])
    return (data['x'].bfloat16(), data['ids'].long(), data['p'], data['y']), docs, sha


def slices(data):
    for i in range(0, len(data[0]), 2048):
        yield tuple(t[i:i+2048].cuda() for t in data)


def plans(weights, train, budget):
    return solve(calibrate(weights, train), budget)


def calibrate(weights, train):
    losses = {}
    for q in (0, *STEPS):
        ws = quant_budget(weights, 256*49152*cost(q), 128, STEPS[q])[0] if q else None
        total = torch.zeros(256, dtype=torch.float64)
        for x, ids, p, y in slices(train):
            yp = predict(ws, x, ids) if q else torch.zeros_like(y)
            err = (yp.float()-y.float()).square().sum(-1)*p.float().square()
            total.scatter_add_(0, ids.flatten().cpu(), err.flatten().cpu().double())
        losses[q] = total
        del ws
    return losses


def solve(losses, budget):
    limit = (budget-256)//49152
    yield 'dp6', allocate(losses, limit)
    yield 'dp4', allocate({q:v for q,v in losses.items() if q<=4}, limit)
    n = (limit-256*cost(2))//8
    if 0 <= n <= 256:
        bits = torch.full((256,), 2)
        bits[(losses[2]-losses[3]).argsort(descending=True, stable=True)[:n]] = 3
        yield 'gain23', bits.tolist()


def work(bits, ids):
    counts = ids.flatten().cpu().bincount(minlength=len(bits))
    active = padded = unpacked = 0
    for q in STEPS:
        c = counts[torch.tensor(bits)==q].sort(descending=True).values.tolist()
        active += sum(c)
        for j in range(0,len(c),8):
            n = len(c[j:j+8])
            padded += n*c[j]
            unpacked += n*int(c[j]>0)
    return dict(assignments=ids.numel(), live=active, unpacked=unpacked,
                useful_mac=active*3145728, executed_mac=padded*3145728)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def evaluate(weights, bits, dev, docs):
    g,u,d = weights
    chunks = ((torch.cat((g[i:i+8],u[i:i+8]),1),d[i:i+8]) for i in range(0,256,8))
    start = now()
    model = DPExperts(chunks,bits)
    size = sum(t.nbytes for t in model.buffers())
    assert size == sum(49152*cost(b)+int(b>0) for b in bits)
    pack_s = now()-start
    records = {}
    num = den = 0.
    for i,(x,ids,p,y) in enumerate(slices(dev)):
        if i==0:
            for n in (1,min(256,len(x))):
                args = x[:n],ids[:n],p[:n]
                model(*args)
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                times = []
                for _ in range(5):
                    start = now()
                    model(*args)
                    times.append(1000*(now()-start))
                records[n] = dict(ms=times, extra_peak=torch.cuda.max_memory_allocated()-base,
                                  **work(bits,args[1]))
        z = model(x,ids,p).float()
        ref = (p.float().unsqueeze(-1)*y.float()).sum(1)
        num += float((z-ref).square().sum())
        den += float(ref.square().sum())
    # Independent dense reconstruction to check the packed path.
    ws = tuple(torch.zeros_like(w) for w in weights)
    for q in sorted(set(bits)-{0}):
        idx = [j for j,b in enumerate(bits) if b==q]
        for i in range(0,len(idx),8):
            a = idx[i:i+8]
            part,_ = quant_budget(tuple(w[a] for w in weights),len(a)*49152*cost(q),128,STEPS[q])
            for w,v in zip(ws,part):
                w[a] = v
    per_doc = {}
    for i,(x,ids,p,y) in enumerate(slices(dev)):
        r = metrics(predict(ws,x,ids),y,p,docs[i*2048:(i+1)*2048],ids)
        for key,row in r['docs'].items():
            old = per_doc.setdefault(key,[0.]*4)
            per_doc[key] = [a+b for a,b in zip(old,row)]
    a,b,c,e = map(sum,zip(*per_doc.values()))
    assert abs(c/e-num/den)<.001, (c/e,num/den)
    return dict(bits=bits, bytes=size, compression=SOURCE/size, pack_s=pack_s,
                bench=records, packed_moe_nmse=num/den, moe_nmse=c/e, expert_nmse=a/b, docs=per_doc)


@torch.inference_mode()
def main():
    from mosaic19.model19 import load_experts
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,required=True)
    parser.add_argument('--model',type=Path,default=Path('E:/MosaicXIX/model'))
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--budget',type=int,default=SOURCE//3)
    parser.add_argument('--m8',type=Path,default=Path('E:/MosaicXIX/summaries/dp_plan_m8.json'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2007)
    name = f'L{args.layer:02}'
    train,td,ts = load(args.data/f'{name}_train.pt')
    dev,dd,ds = load(args.data/f'{name}_dev.pt')
    assert set(td).isdisjoint(dd)
    start = now()
    weights = load_experts(str(args.model),args.layer,device='cuda')
    out = Path(f'summaries/control_{name}_{args.budget}.json')
    result = dict(train_sha=ts, dev_sha=ds, train_n=len(td), dev_n=len(dd), seed=2007,
                  budget=args.budget, load_s=now()-start, rows={})
    def add(tag,bits):
        row = evaluate(weights,bits,dev,dd)
        if tag!='legacy_m8':
            assert row['bytes']<=args.budget
        result['rows'][tag] = row
        out.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
        out.with_suffix('.tmp').replace(out)
        print(name,tag,row['bytes'],row['packed_moe_nmse'],flush=True)
    if args.m8.exists():
        raw = args.m8.read_bytes()
        result['legacy_sha'] = hashlib.sha256(raw).hexdigest()
        if result['legacy_sha']==M8:
            add('legacy_m8',json.loads(raw)[str(args.layer)])
    start = now()
    candidates = list(plans(weights,train,args.budget))
    result['solve_s'] = now()-start
    for tag,bits in candidates:
        add(tag,bits)


if __name__=='__main__':
    main()


@torch.inference_mode()
def factory(change,i,source):
    budget = int(change['budget'])
    path = Path(change.get('record',f'summaries/control_L{i:02}_{budget}.json'))
    data = json.loads(path.read_bytes())
    if 'train_sha' in change:
        assert data['train_sha']==change['train_sha']
    assert data['budget']==budget
    row = data['rows'][change['control']]
    gu,d = source.gate_up_proj,source.down_proj
    assert gu.shape==(256,1024,2048) and d.shape==(256,2048,512)
    assert gu.dtype==d.dtype==torch.bfloat16
    model = DPExperts(zip(gu.split(8),d.split(8)),row['bits'])
    assert sum(t.nbytes for t in model.buffers())==row['bytes']
    return model
