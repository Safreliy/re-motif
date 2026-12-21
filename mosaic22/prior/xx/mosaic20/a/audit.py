"""Dev route contribution diagnostics. Accumulate energy before summing blocks."""
import torch
from torch.nn.functional import silu


@torch.no_grad()
def edges(bank,dv):
    x,ids,p,_ = dv
    n,k = ids.shape
    j,c,h = bank.down.shape
    e,s = bank.idx.shape
    gram = bank.down@bank.down.mT
    sums = bank.coeff.new_zeros(e,s)
    weighted = torch.zeros_like(sums)
    for xx,ii,pp in zip(x.split(128),ids.split(128),p.split(128)):
        xx = xx.float()
        a = silu(xx@bank.gate.flatten(0,1).T)*(xx@bank.up.flatten(0,1).T)
        z = a.view(-1,j,c).transpose(0,1)
        norm = ((z@gram)*z).sum(-1).T.clamp_min(0)
        values = norm.gather(1,bank.idx[ii].flatten(1)).view(-1,k,s)*bank.coeff[ii].square()
        sums.index_add_(0,ii.flatten(),values.flatten(0,1))
        weighted.index_add_(0,ii.flatten(),(values*pp[...,None].square()).flatten(0,1))
    count = torch.bincount(ids.flatten(),minlength=e)
    live = (bank.coeff.abs()>.01)&(count[:,None]>0)
    degree = torch.bincount(bank.idx[live],minlength=j)
    shared = degree[bank.idx]>=2
    traffic = count[:,None]*live
    from .compact import foreign
    return dict(dev_count=count.tolist(),block=bank.idx.tolist(),coeff=bank.coeff.tolist(),
                dev_rms=(sums/count[:,None].clamp_min(1)).sqrt().tolist(),
                dev_routed_l2=weighted.sqrt().tolist(),
                shared_traffic=float(traffic[shared].sum()/traffic.sum().clamp_min(1)),
                foreign_energy_fraction=float(weighted[foreign(bank)].sum()/weighted.sum().clamp_min(1e-20)))
