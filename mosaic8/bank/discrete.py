"""Greedy exact full-model ranking loss search over hard FFN calls (train only)."""
import json
import random
import time
import copy
import torch
import torch.nn.functional as F

from .bench import (base, datasets, dump, encode, evaluate, key, load_map,
                    ordered, parser, read, tokenize)
from .packed import pack,storage


@torch.no_grad()
def prepare(args, teacher, tok, data):
    rng = random.Random(args.seed)
    ids,texts,domains = [],[],[]
    caches = {}
    for domain in args.domains:
        rows = read(args.data/domain/'train.jsonl')
        rng.shuffle(rows)
        rows = rows[:args.per_domain]
        docs,_,D,*_ = data[domain]
        by_page = {}
        for i,d in enumerate(docs):
            by_page.setdefault(d['page'],[]).append(i)
        caches[domain] = (rows, torch.as_tensor(D,device='cuda'),by_page)
        ids.extend(r['id'] for r in rows)
        domains.extend([domain]*len(rows))
        texts.extend(r['text'] for r in rows)
    batch = tokenize(tok,texts)
    z0 = encode(teacher,batch)
    start,targets = 0,[]
    for domain in args.domains:
        rows,D,by_page = caches[domain]
        scores = z0[start:start+len(rows)] @ D.T
        nearest = scores.topk(args.neg+16,dim=1).indices.tolist()
        for j,(row,neighbors) in enumerate(zip(rows,nearest)):
            pos = [i for page in row['pos'] for i in by_page[page]]
            # Train-time page representative chosen by the teacher, all positives excluded from negatives.
            best = max(pos,key=lambda k:float(scores[j,k]))
            neg = [i for i in neighbors if i not in pos][:args.neg]
            if len(neg)<args.neg:
                fallback = scores[j].argsort(descending=True).tolist()
                neg = [i for i in fallback if i not in pos][:args.neg]
            targets.append(D[[best]+neg])
        start += len(rows)
    docs = torch.stack(targets)
    p0 = ((docs @ z0.unsqueeze(-1)).squeeze(-1)/args.temp).softmax(-1)
    return batch, z0, docs, p0, list(zip(domains,ids))


@torch.no_grad()
def optimize(model,mapping,prepared,args):
    """Accept only strict decreases on the fixed sampled training queries."""
    batch,z0,docs,p0,_ = prepared
    routes = torch.tensor(mapping['routes'])
    unique = routes.unique(sorted=True)
    inverse = torch.full((routes.numel(),),-1)
    inverse[unique] = torch.arange(len(unique))
    addresses = model.bank.addresses.flatten()
    rng = random.Random(args.seed)
    trace = []
    def loss():
        z = encode(model,batch)
        logp = ((docs@z.unsqueeze(-1)).squeeze(-1)/args.temp).log_softmax(-1)
        ce = -logp[:,0].mean()
        kl = F.kl_div(logp,p0,reduction='batchmean')
        anchor = (z-z0).square().sum(1).mean()
        return float(kl+args.anchor*anchor+args.supervised*ce)
    initial = current = loss()
    selected = mapping['selected']
    candidates = mapping['candidates']
    order = list(range(len(selected)))
    for sweep in range(args.sweeps):
        rng.shuffle(order)
        for j in order:
            dst = selected[j]
            best = int(routes.flatten()[dst])
            trials = []
            for src in candidates[j]:
                if src == routes.flatten()[dst]:
                    continue
                assert int(inverse[src])>=0
                addresses[dst] = int(inverse[src])
                candidate = loss()
                trials.append([src,candidate])
                if candidate < current:
                    best = src
                    current = candidate
            addresses[dst] = int(inverse[best])
            routes.flatten()[dst] = best
            trace.append(dict(sweep=sweep,dst=dst,winner=best,loss=current,trials=trials))
    changed = int((routes!=torch.tensor(mapping['routes'])).sum())
    assert torch.equal(unique,routes.unique(sorted=True))
    return routes, dict(initial=initial,final=current,changed=changed,
                        evaluations=1+sum(len(t['trials']) for t in trace),trace=trace)


def main():
    p = parser()
    p.add_argument('--sweeps',type=int,default=1)
    p.add_argument('--per-domain',type=int,default=24)
    p.add_argument('--temp',type=float,default=.03)
    p.add_argument('--neg',type=int,default=32)
    p.add_argument('--anchor',type=float,default=.5)
    p.add_argument('--supervised',type=float,default=.05)
    p.add_argument('--top',type=int,default=2)
    args = p.parse_args()
    if args.split!='dev':
        p.error('only train/dev')
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    root = args.out
    dest = root/f'discrete{args.seed}_{args.supervised:g}'
    teacher,tok = base(args)
    data = dict(datasets(args,tok))
    prepared = prepare(args,teacher,tok,data)
    dump(dest/'fit.json',dict(ids=prepared[-1],config={k:str(v) for k,v in vars(args).items()}))
    chosen = [args.variant] if args.variant else json.loads((root/'selected.json').read_text())[:args.top]
    results = {}
    for name in chosen:
        mapping = load_map(root,name)
        m = ordered(copy.deepcopy(teacher),root,mapping)
        pack(m,mapping['routes'])
        begin = time.perf_counter()
        routes,info = optimize(m,mapping,prepared,args)
        sec = time.perf_counter()-begin
        dump(dest/f'{name}.trace.json',info.pop('trace'))
        dump(dest/'maps'/f'{name}.json',dict(mapping,routes=routes.tolist(),training='discrete'))
        metrics = evaluate(m,data,dest/'ranks',name)
        results[name] = dict(metrics=metrics,storage=storage(m),train=info,seconds=sec,
                             elapsed=time.perf_counter()-start)
        dump(dest/'results.json',results)
        del m
    ranked = sorted(results,key=lambda n:key(results[n]['metrics'],results[n]['storage']['packed']),reverse=True)
    dump(dest/'selected.json',ranked)
    print('dev sorted',ranked,'seconds',time.perf_counter()-start,flush=True)


if __name__=='__main__':
    main()
