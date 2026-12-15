"""Exploratory B2. Fit the *sum* of omitted functions in post-normalization coordinates."""
import copy
import time
import torch
from .bench import (base, datasets, dump, evaluate, key, load_map,
                    ordered, parser, tokenize, train_rows)
from .select import capture, calls, prune
from .packed import storage,pack


@torch.no_grad()
def grams(model,samples,width):
    """Gram of J_LN(residual + full FFN) times each donor contribution."""
    layers = model.encoder.layer
    result = []
    for i,(l,x) in enumerate(zip(layers,samples)):
        first,stop = max(i-1,0),min(i+2,len(layers))
        y = x.float() + l.output.dense(l.intermediate(x)).float()
        ln = l.output.LayerNorm
        c = y-y.mean(-1,keepdim=True)
        inv = torch.rsqrt(c.square().mean(-1,keepdim=True)+ln.eps)
        v = c*inv
        f = torch.cat([calls(d,x,width) for d in layers[first:stop]]).float()
        f -= f.mean(-1,keepdim=True)
        f -= v*(f*v).mean(-1,keepdim=True)
        f *= inv*ln.weight.float()
        z = f.flatten(1)
        result.append((first, (z@z.T).double().cpu()))
    return result


def adapt(mapping, stats, method, penalty=.5):
    """A fixed number of replacements. Every replacement targets a retained donor."""
    routes = torch.tensor(mapping['routes'])
    L,G = routes.shape
    active = routes.flatten()==torch.arange(routes.numel())
    gains = torch.ones_like(routes,dtype=torch.float64)
    diagnostics = []
    for i,(first,gram) in enumerate(stats):
        start = first*G
        zone = active[start:start+len(gram)]
        local = torch.arange(i*G,(i+1)*G)
        missing = (~active[local]).nonzero().flatten()
        target = torch.zeros(len(gram),dtype=gram.dtype)
        target[local[missing]-start] = 1.
        energy = gram.diag().clamp_min(1e-12)
        def norm(x):
            return float(x@gram@x)
        initial = norm(target)
        residual = target.clone()
        if method=='quarter':
            gains[i,missing] = .25
        elif method=='sqrt':
            ids = routes[i,missing]
            counts = torch.bincount(ids,minlength=L*G)
            gains[i,missing] = counts[ids].double().rsqrt()
        elif method in ('cap','omp','omp_refit'):
            # Different donors for every new call in a recipient layer.
            allowed = zone.clone()
            if method!='cap':
                # Do not duplicate a local call which can be merged into its coefficient.
                allowed[local-start] = False
            for j in missing:
                corr = gram@residual
                if method=='cap':
                    value = torch.ones_like(energy)
                else:
                    value = (corr/(energy*(1+penalty))).clamp(-1.,1.)
                score = value*(2*corr-energy*value)
                donor = int(score.masked_fill(~allowed,-torch.inf).argmax())
                if not allowed[donor]:
                    raise ValueError('insufficient candidates')
                allowed[donor] = False
                residual[donor] -= value[donor]
                routes[i,j] = donor+start
                gains[i,j] = value[donor]
        elif method!='private_refit':
            raise ValueError(method)
        if method.endswith('refit'):
            # Fit retained-call deltas jointly with extra donor coefficients.
            keep = active[local] if method=='private_refit' else torch.ones(G,dtype=torch.bool)
            idx = routes[i,keep]-start
            mat = gram[idx][:,idx]+torch.diag(penalty*energy[idx])
            rhs = gram[idx]@target
            delta = torch.linalg.solve(mat,rhs).clamp(-1.,1.)
            gains[i,keep] = active[local][keep].double()+delta
            gains[i,~keep] = 0.
        residual.zero_()
        residual[local-start] = 1.
        residual.index_add_(0,routes[i]-start,-gains[i])
        diagnostics.append(dict(pruned=initial,fitted=norm(residual)))
    assert len(routes.unique())==int(active.sum())
    return dict(mode=method, width=mapping['width'],grouping=mapping['grouping'],
                percent=mapping['percent'],routes=routes.tolist(),gains=gains.half().tolist(),
                selected=mapping['selected'],penalty=penalty,tangent=diagnostics)


@torch.no_grad()
def apply(model,mapping):
    r = mapping['routes']
    if mapping['mode']=='prune':
        return prune(model,r)
    if mapping['mode']=='private_refit':
        g = torch.tensor(mapping['gains'])
        for layer,row in zip(model.encoder.layer,g):
            m = layer.output.dense.weight
            m.mul_(row.to(m).repeat_interleave(mapping['width']))
        return prune(model,r)
    return pack(model,r,mapping['gains'] if mapping['mode'] not in ('cap','rank') else None)


def main():
    p = parser()
    p.add_argument('--penalty',type=float,default=.5)
    p.set_defaults(methods=['quarter','sqrt','cap','omp','omp_refit','private_refit'],
                   grouping=['activity'],tokens=256,fit=128)
    args = p.parse_args()
    if args.split!='dev':
        p.error('dev only')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    root,dest = args.out,args.out/'residual'
    start = time.perf_counter()
    teacher,tok = base(args)
    data = dict(datasets(args,tok))
    rows = train_rows(args)
    samples = capture(teacher,tokenize(tok,[r['text'] for r in rows]),args.tokens,args.seed)
    dump(dest/'fit.json',dict(seed=args.seed,tokens=args.tokens,ids=[r['id'] for r in rows]))
    results = {}
    for grouping in args.grouping:
        m = ordered(copy.deepcopy(teacher),root,dict(grouping=grouping))
        stats = grams(m,samples,args.width)
        for rate in args.rates:
            original = load_map(root,f'{grouping}_function_{rate}')
            if original['width']!=args.width:
                raise ValueError('mismatched grouping')
            for method in args.methods:
                name = f'{grouping}_{method}_{rate}'
                mapping = adapt(original,stats,method,args.penalty)
                dump(dest/'maps'/f'{name}.json',mapping)
                model = apply(copy.deepcopy(m),mapping)
                metrics = evaluate(model,data,dest/'ranks',name)
                size = storage(model) if hasattr(model,'bank') else dict(
                    packed=sum(t.nbytes for t in model.state_dict().values()))
                results[name] = dict(storage=size,metrics=metrics,elapsed=time.perf_counter()-start)
                dump(dest/'results.json',results)
                del model
        del m
    names = [k for k in results if 'private_refit' not in k]
    ranked = sorted(names,key=lambda n:key(results[n]['metrics'],results[n]['storage']['packed']),reverse=True)
    dump(dest/'selected.json',ranked)
    print('dev sorted',ranked,'seconds',time.perf_counter()-start,flush=True)


if __name__=='__main__':
    main()
