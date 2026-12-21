"""Greedy support updates on the exact routed training objective, C=1."""
import torch
from torch.nn.functional import silu


@torch.no_grad()
def quadratic(bank,data,freq,bs=256):
    """Return half-gradients and diagonal half-Hessians of natural+mixture loss.

    All potential (expert, atom) pairs are scored. Labels are from train
    only. Existing coefficients need not be near their optimum.
    """
    assert bank.gate.shape[1]==1 and not hasattr(bank,'left')
    e = len(bank.idx)
    j = len(bank.gate)
    g,u,d = (v[:,0] for v in (bank.gate,bank.up,bank.down))
    x,ids,p,y = data
    assert ids.shape==p.shape
    moments = x.new_zeros(4,e,j,dtype=torch.float)
    norm = moments.new_zeros(2)
    for xx,ii,pp,yy in zip(*(v.split(bs) for v in data)):
        z = silu(xx.float()@g.T)*(xx.float()@u.T)
        residual = bank.experts(xx,ii)-yy
        mix = (pp[...,None]*residual).sum(1)
        target = (pp[...,None]*yy).sum(1)
        weight = freq[ii]
        norm[0] += (yy.square().sum(-1)*weight).sum()
        norm[1] += target.square().sum()
        for dst,delta in zip(moments,(
            (residual@d.T)*weight[...,None]*z[:,None],
            (mix@d.T*z)[:,None]*pp[...,None],
            z.square()[:,None]*weight[...,None],
            z.square()[:,None]*pp.square()[...,None])):
            dst.index_add_(0,ii.flatten(),delta.flatten(0,1))
    norm.clamp_min_(1e-18)
    grad = moments[0]/norm[0]+moments[1]/norm[1]
    curv = (moments[2]/norm[0]+moments[3]/norm[1])*d.square().sum(1)
    return grad,curv


@torch.no_grad()
def update(bank,data,freq,optimizer,cap,probe):
    """Swap at most one foreign atom per expert. Never drop probe or home."""
    grad,curv = quadratic(bank,data,freq)
    old = bank.idx
    e,s = old.shape
    j = len(bank.gate)
    home = j//e
    a = bank.coeff
    drop_cost = a.square()*curv.gather(1,old)-2*a*grad.gather(1,old)
    drop_cost[:,:home] = float('inf')
    if probe:
        drop_cost[probe['experts'][1]].masked_fill_(old[probe['experts'][1]]==probe['block'],float('inf'))
    cost,slots = drop_cost.min(1)
    damp = .05*curv.mean(1,keepdim=True)
    new = (-grad/(curv+damp).clamp_min(1e-18)).clamp(-.5,.5)
    gain = -(2*new*grad+curv*new.square())
    gain.scatter_(1,old,-1.)
    # Ignore the cross-term between old and new only during candidate
    # selection. Validate the joint proposal on all train rows afterwards.
    candidates = gain.topk(min(8,j),1).indices
    values = gain.gather(1,candidates)
    before = old.clone()
    coeff = a.clone()
    counts = torch.bincount(old[:,home:].flatten(),minlength=j).tolist()
    changes = []
    for row,slot,remove,ids,scores,previous in zip(range(e),slots.tolist(),cost.tolist(),
            candidates.tolist(),values.tolist(),old.gather(1,slots[:,None]).flatten().tolist()):
        for block,benefit in zip(ids,scores):
            if benefit>max(0.,remove) and (not cap or counts[block]<cap):
                changes.append([row,slot,block])
                counts[block]+=1
                counts[previous]-=1
                break
    if not changes:
        return dict(proposed=0,accepted=0)
    from .train import stats
    def loss():
        sums = sum(stats(bank,b,freq) for b in zip(*(v.split(256) for v in data)))
        return float((sums[::2]/sums[1::2].clamp_min(1e-16)).sum())
    initial = loss()
    row,slot,block = torch.tensor(changes,device=old.device).T
    old[row,slot] = block
    a[row,slot] = new[row,block]
    final = loss()
    keep = final<initial
    if not keep:
        old.copy_(before)
        a.copy_(coeff)
    else:
        for tensor in optimizer.state[a].values():
            if tensor.shape==a.shape:
                tensor[row,slot] = 0
    return dict(proposed=len(changes),accepted=len(changes) if keep else 0,
                before=initial,after=final)
