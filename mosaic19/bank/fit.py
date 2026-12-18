"""Pilot. Calibration chooses supports, train updates functions, dev evaluates."""
import torch
from torch.nn.functional import silu
from . import predict


def aggregate(y, p):
    return (y.float() * p.float().unsqueeze(-1)).sum(1)


@torch.no_grad()
def initialize(weights, sample, k, slots, centers=None):
    x, route, p, y = sample
    e = len(weights['gate'])
    score = x.new_zeros(e, dtype=torch.float)
    score.scatter_add_(0, route.flatten(), (p.square()*y.float().square().sum(-1)).flatten())
    if centers is None:
        centers = score.argsort(descending=True, stable=True)[:k]
    b = {key: weights[key][centers] for key in ('gate','up','down')}
    cross = score.new_zeros(e,k)
    norm = torch.zeros_like(cross)
    for t in range(0,len(x),128):
        sl = slice(t,t+128)
        a = x[sl].to(b['gate'].dtype)
        h = silu(a @ b['gate'].mT) * (a @ b['up'].mT)
        z = (h @ b['down'].mT).transpose(0,1).float()
        cross.index_add_(0,route[sl].flatten(),y[sl].float().bmm(z.mT).flatten(0,1))
        norm.index_add_(0,route[sl].flatten(),z.square().sum(-1).repeat_interleave(route.size(1),0))
    gain = cross.square()/norm.clamp_min(1e-20)
    gain[centers,torch.arange(k,device=x.device)] = torch.inf
    b['ids'] = gain.topk(slots).indices
    b['coef'] = (cross/norm.clamp_min(1e-20)).gather(1,b['ids']).clamp(-3,3)
    b['coef'][centers] = 0
    b['coef'][centers,0] = 1
    return b, centers


def fit(bank, sample, steps, batch, rank, seed, lr):
    x, route, p, y = sample
    torch.manual_seed(seed)
    e = len(bank['coef'])
    h = x.size(-1)
    if rank and 'left' not in bank:
        bank['left'] = torch.randn(e,rank,h,device=x.device) / h**.5
        bank['right'] = torch.zeros(e,h,rank,device=x.device)
    params = {n: v.float().detach().clone().requires_grad_()
              for n,v in bank.items() if n != 'ids'}
    opt = torch.optim.AdamW([{'params':[v for n,v in params.items() if n!='coef']},
                             {'params':[params['coef']], 'lr':.01}],
                            lr=lr,eps=1e-8,weight_decay=0,fused=x.is_cuda)
    freq = route.flatten().bincount(minlength=e).float()
    rare = (freq.mean()/freq.clamp_min(1)).sqrt().clamp(.25,4)
    floor = y.float().square().sum(-1).mean()*.01
    history = []
    for i in range(steps):
        ix = torch.randint(len(x),(batch,),device=x.device)
        r, target, prob = route[ix], y[ix].float(), p[ix]
        opt.zero_grad(set_to_none=True)
        active = {}
        for n,v in params.items():
            # First coordinate steps: maps only, then functions, then joint training.
            if (i < steps//8 and n!='coef') or (steps//8 <= i < steps//4 and n=='coef'):
                v = v.detach()
            active[n] = v if n=='coef' else v.to(x.dtype)
        pred = predict(dict(active,ids=bank['ids']),x[ix],r)
        diff = pred-target
        local = (diff.square().sum(-1)/(target.square().sum(-1)+floor)*rare[r]).mean()
        mix = aggregate(diff,prob).square().sum()/aggregate(target,prob).square().sum().clamp_min(1e-20)
        loss = local + mix
        loss.backward()
        opt.step()
        if i % max(1,steps//10)==0 or i==steps-1:
            if not torch.isfinite(loss):
                raise ArithmeticError('nonfinite loss')
            history.append([i,local.item(),mix.item()])
    return dict(ids=bank['ids'], **{n:v.detach().to(x.dtype if n!='coef' else torch.float)
                                   for n,v in params.items()}), history


@torch.no_grad()
def evaluate(b, sample, doc, freq=None):
    x,r,p,y = sample
    pred = torch.cat([predict(b,a,c) for a,c in zip(x.split(256),r.split(256))])
    diff = pred-y.float()
    def energy(v):
        return v.float().square().sum(-1)
    a,d = energy(diff),energy(y)
    u,v = energy(aggregate(diff,p)),energy(aggregate(y,p))
    docids, idx = doc.unique(return_inverse=True)
    stats = a.new_zeros(len(docids),4).index_add_(0,idx,torch.stack([a.sum(1),d.sum(1),u,v],1))
    extra = {}
    if freq is not None:
        for tag,mask in [('unseen',freq[r]==0),('rare',(freq[r]>0)&(freq[r]<=freq.median())),
                         ('frequent',freq[r]>freq.median())]:
            extra[tag] = [int(mask.sum()), float(a[mask].sum()), float(d[mask].sum())]
    return dict(strata=extra, expert_nmse=(a.sum()/d.sum()).item(), moe_nmse=(u.sum()/v.sum()).item(),
                p99_expert_nmse=(a/d.clamp_min(1e-20)).quantile(.99).item(),
                docs=dict(zip(map(str,docids.tolist()),stats.tolist())))
