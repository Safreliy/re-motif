"""B5: same teacher batches, frozen compact bank, train one scalar per live call."""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F

from .bench import (base, datasets, dump, encode, evaluate, key, load_map,
                    ordered, parser)
from .kd import teacher_batches
from .packed import pack,storage
from .residual import apply


def randomize(mapping,seed):
    """Change cross-layer donors without changing the retained private functions."""
    g = torch.Generator().manual_seed(seed)
    r = torch.tensor(mapping['routes'])
    L,G = r.shape
    ids = torch.arange(L*G).view_as(r)
    retained = r==ids
    for i in range(L):
        missing = ~retained[i]
        donors = ids[retained & ((ids//G-i).abs()==1)]
        if len(donors)<int(missing.sum()):
            raise ValueError('too few adjacent donors')
        r[i,missing] = donors[torch.randperm(len(donors),generator=g)[:int(missing.sum())]]
    return dict(mapping,routes=r.tolist())


def train(model,mapping,batches,mode,lr,kl_weight,temp):
    """At step zero, cross and random calls are silent and reproduce deletion."""
    b = model.bank
    routes = torch.tensor(mapping['routes'])
    retained = routes==torch.arange(routes.numel()).view_as(routes)
    mask = retained.to(device=b.wi.device,dtype=torch.float32)
    if mode=='cross_only':
        free = 1-mask
    elif mode=='private':
        free = mask
    else:
        free = torch.ones_like(mask)
    initial = torch.tensor(mapping['gains'],device=mask.device) if mode=='refit' else mask
    delta = torch.nn.Parameter(torch.zeros_like(mask))
    opt = torch.optim.AdamW([delta],lr=lr,weight_decay=0.)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(batches),eta_min=lr/10)
    def hook(i):
        def gate(_,inputs,result):
            g = initial[i]+free[i]*delta[i]
            return (result.unflatten(-1,(len(g),-1))*g.to(result.dtype)[:,None]).flatten(-2)
        return gate
    hooks = [l.intermediate.register_forward_hook(hook(i)) for i,l in enumerate(model.encoder.layer)]
    history = []
    try:
        for step,(batch,z0,docs) in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            z = encode(model,batch)
            def logits(q):
                return (docs@q.unsqueeze(2)).squeeze(2)/temp
            kl = F.kl_div(logits(z).log_softmax(1),logits(z0).softmax(1),reduction='batchmean')
            err = (z-z0).square().sum(-1).mean()
            loss = err+kl*kl_weight
            (loss*64).backward()
            torch.nn.utils.clip_grad_norm_([delta],64,error_if_nonfinite=True)
            opt.step()
            sched.step()
            if step%10==0 or step+1==len(batches):
                history.append(dict(step=step+1,kl=float(kl.detach()),mse=float(err.detach())))
    finally:
        for h in hooks:
            h.remove()
    g = (initial+free*delta.detach()).to(b.wi.dtype).cpu()
    return dict(mapping,mode='private_refit' if mode=='private' else 'gates',
                gains=g.tolist(),training=mode,trainable=int(free.sum()),
                mean_cross_abs=float(g[~retained].float().abs().mean())),history


def main():
    p = parser(rate_type=float)
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--train-bs',type=int,default=16)
    p.add_argument('--neg',type=int,default=48)
    p.add_argument('--temp',type=float,default=.03)
    p.add_argument('--kl',type=float,default=.25)
    p.add_argument('--lr',type=float,default=.005)
    p.set_defaults(rates=[20.,30.,37.5],source='fisher808',
                   methods=['private','cross','cross_only','random','refit'])
    args = p.parse_args()
    if args.split!='dev':
        p.error('dev only')
    torch.manual_seed(args.seed)
    root = args.out/args.source
    dest = root/f'gates{args.seed}'
    t0 = time.perf_counter()
    teacher,tok = base(args)
    data = dict(datasets(args,tok))
    batches,trace = teacher_batches(args,teacher,tok,data)
    dump(dest/'fit.json',dict(history=trace,config={k:str(v) for k,v in vars(args).items()}))
    np.save(dest/'order.npy',np.load(root/'order.npy'))
    ordered(teacher,root,dict(grouping='rank'))
    results = {}
    for rate in args.rates:
        source = load_map(root,f'rank_omp_refit_{rate:g}')
        for mode in args.methods:
            if mode not in ('private','cross','cross_only','random','refit'):
                raise ValueError(mode)
            name = f'{mode}_{rate:g}'
            mapping = randomize(source,args.seed) if mode=='random' else source
            m = pack(copy.deepcopy(teacher),mapping['routes'])
            begin = time.perf_counter()
            tuned,history = train(m,mapping,batches,mode,args.lr,args.kl,args.temp)
            seconds = time.perf_counter()-begin
            del m
            dump(dest/'maps'/f'{name}.json',tuned)
            compiled = apply(copy.deepcopy(teacher),tuned)
            metrics = evaluate(compiled,data,dest/'ranks',name)
            size = storage(compiled) if hasattr(compiled,'bank') else dict(
                packed=sum(t.nbytes for t in compiled.state_dict().values()))
            results[name] = dict(metrics=metrics,storage=size,history=history,seconds=seconds,
                                 mean_cross_abs=tuned['mean_cross_abs'],trainable=tuned['trainable'],
                                 elapsed=time.perf_counter()-t0)
            dump(dest/'results.json',results)
            del compiled
    names = [n for n in results if not n.startswith('private_')]
    ranked = sorted(names,key=lambda n:key(results[n]['metrics'],results[n]['storage']['packed']),reverse=True)
    dump(dest/'selected.json',ranked)
    print('dev sorted',ranked,'seconds',time.perf_counter()-t0,flush=True)


if __name__=='__main__':
    main()
