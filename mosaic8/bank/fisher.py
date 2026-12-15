"""B4. Match complete donor functions in the local metric of the final document distribution."""
import copy
import random
import time
import numpy as np
import torch
from torch.nn import functional as F

from . import triplet
from .bench import (base, datasets, dump, encode, evaluate, key, parser, read, tokenize)
from .packed import storage
from .select import reorder
from .residual import adapt,apply


def probe(model,batch,docs,gen,temp=.03,neighbors=48):
    """VJP of sqrt-probability-weighted centered logits on retrieved train-query lists."""
    hidden,outputs = [],[]
    hooks = []
    def grab_x(_,args):
        hidden.append(args[0])
    def grab_y(_,args,y):
        outputs.append(y)
    def leaf(_,args,x):
        return x.detach().requires_grad_(True)
    try:
        hooks.append(model.embeddings.register_forward_hook(leaf))
        for l in model.encoder.layer:
            hooks.append(l.intermediate.register_forward_pre_hook(grab_x))
            hooks.append(l.output.dense.register_forward_hook(grab_y))
        z = encode(model,batch)
    finally:
        for h in hooks:
            h.remove()
    with torch.no_grad():
        s,idx = (z@docs.T).topk(neighbors)
        p = (s/temp).softmax(-1)
        signs = torch.randint(2,p.shape,generator=gen).to(p)*2-1
        r = signs*p.sqrt()
        weights = r-p*r.sum(1,keepdim=True)
        # Global 1/temp is immaterial for the ordering; scale to avoid FP16 underflow.
        direction = ((weights[:,None,:]@docs[idx]).squeeze(1))*256
    dy = torch.autograd.grad(z,outputs,direction)
    return [x.detach() for x in hidden],dy


@torch.no_grad()
def response(layer,x,dy):
    """Per-query, per-neuron scalar directional derivatives; sum equals the block VJP."""
    c = triplet(layer)[2]
    return (layer.intermediate(x).float()*F.linear(dy,c).float()).sum(1)


def calibrate(model,tok,data,args):
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    layers = model.encoder.layer
    L = len(layers)
    # Store activation/adjoint pairs on CPU once, replay after building neuron permutations.
    stored, ids = [],[]
    squared = None
    for domain in args.domains:
        train = read(args.data/domain/'train.jsonl')
        rng.shuffle(train)
        subset = sorted(train[:args.fit],key=lambda r:len(r['text']))
        docs = torch.as_tensor(data[domain][2],device='cuda')
        ids.extend((domain,r['id']) for r in subset)
        for j in range(0,len(subset),args.train_bs):
            rows = subset[j:j+args.train_bs]
            batch = tokenize(tok,[r['text'] for r in rows])
            x,dy = probe(model,batch,docs,gen)
            contrib = torch.stack([response(l,a,g).square().sum(0)
                                   for l,a,g in zip(layers,x,dy)])
            squared = contrib if squared is None else squared+contrib
            stored.append((torch.stack(x).cpu(),torch.stack(dy).cpu()))
    if not torch.isfinite(squared).all():
        raise FloatingPointError('nonfinite Fisher scores')
    permutation = squared.argsort(dim=1,stable=True)
    reorder(model,permutation)
    scores = squared.gather(1,permutation).unflatten(1,(-1,args.width)).sum(2)
    terms = [[] for _ in layers]
    for a,g in stored:
        x,dy = a.cuda(),g.cuda()
        for i in range(L):
            zone = range(max(0,i-1),min(i+2,L))
            vec = torch.cat([response(layers[k],x[i],dy[i]) for k in zone],1)
            terms[i].append(vec.unflatten(1,(-1,args.width)).sum(2))
    stats = []
    for i,blocks in enumerate(terms):
        sig = torch.cat(blocks,0)
        stats.append((max(0,i-1),(sig.T@sig).cpu().double()))
    return ids,permutation.cpu().short(),scores.cpu(),stats


def propose(scores,stats,rate,width,uniform=False):
    """Hold deletion budget constant. Protect at least half the groups in each layer."""
    L,G = scores.shape
    k = round(L*G*rate/100)
    if k<=0 or k>L*(G//2):
        raise ValueError('rate must delete between one group and half the bank')
    if uniform:
        counts = [round(k*(i+1)/L)-round(k*i/L) for i in range(L)]
    else:
        lowest = scores[:,:G//2].flatten().argsort(stable=True)[:k]
        counts = torch.bincount(lowest//(G//2),minlength=L).tolist()
    active = torch.arange(G)[None,:]>=torch.tensor(counts)[:,None]
    routes = torch.arange(L*G).view(L,G)
    candidates = []
    for i,((first,gram),count) in enumerate(zip(stats,counts)):
        start = first*G
        valid = active.flatten()[start:start+len(gram)]
        row = (i-first)*G
        d = gram.diag()
        distance = d[row:row+count,None]+d-2*gram[row:row+count]
        shortlist = distance.masked_fill(~valid,float('inf')).argsort(dim=1,stable=True)[:,:4]+start
        candidates.extend(shortlist.tolist())
        routes[i,:count] = shortlist[:,0]
    assert routes.unique().numel()==L*G-k
    return dict(routes=routes.tolist(),mode='rank',percent=rate,width=width,
                grouping='rank',selected=(~active).flatten().nonzero().flatten().tolist(),
                candidates=candidates,budget_by_layer=counts,
                gains=torch.ones_like(routes).tolist())


def main():
    p = parser(rate_type=float)
    p.add_argument('--train-bs',type=int,default=16)
    p.add_argument('--penalty',type=float,default=2.)
    p.add_argument('--uniform',action='store_true')
    p.set_defaults(methods=['rank','cap','quarter','omp_refit','prune','private_refit'],
                   rates=[5.,10.,20.,30.,37.5],fit=192)
    args = p.parse_args()
    if args.split!='dev':
        p.error('dev only')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    root = args.out/('fisher'+str(args.seed)+('_uniform' if args.uniform else ''))
    start = time.perf_counter()
    teacher,tok = base(args)
    data = dict(datasets(args,tok))
    ids,order,scores,stats = calibrate(teacher,tok,data,args)
    root.mkdir(exist_ok=True,parents=True)
    np.save(root/'order.npy',order.numpy())
    dump(root/'fit.json',dict(ids=ids,seed=args.seed,seconds=time.perf_counter()-start,
                              width=args.width,uniform=args.uniform,scores=scores.tolist()))
    print('fit sec',time.perf_counter()-start,flush=True)
    results = {}
    for rate in args.rates:
        original = propose(scores,stats,rate,args.width,args.uniform)
        for method in args.methods:
            name = f'rank_{method}_{rate:g}'
            if method in ('rank','prune'):
                mapping = dict(original,mode=method)
            else:
                mapping = adapt(original,stats,method,args.penalty)
            dump(root/'maps'/f'{name}.json',mapping)
            m = apply(copy.deepcopy(teacher),mapping)
            metrics = evaluate(m,data,root/'ranks',name)
            size = storage(m) if hasattr(m,'bank') else dict(
                packed=sum(t.nbytes for t in m.state_dict().values()))
            results[name] = dict(metrics=metrics,storage=size,elapsed=time.perf_counter()-start)
            dump(root/'results.json',results)
            del m
    names = [n for n in results if '_prune_' not in n and '_private_refit_' not in n]
    ranked = sorted(names,key=lambda n:key(results[n]['metrics'],results[n]['storage']['packed']),reverse=True)
    dump(root/'selected.json',ranked)
    print('dev sorted',ranked,'seconds',time.perf_counter()-start,flush=True)


if __name__=='__main__':
    main()
