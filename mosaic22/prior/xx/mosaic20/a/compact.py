"""Budget charges J physical blocks, independent of the number of experts."""
import torch
from .bank import Bank
from torch.nn.functional import silu


@torch.no_grad()
def compact(bank,tr,x,common,n,k,private,priority=None,eligible=None):
    """Keep the n experts with highest train priority as source owners.

    Each source retains its own edge. Non-owners have no dedicated blocks.
    Private controls have the identical graph and bit plan, with every
    non-owner coefficient constrained to zero throughout training.
    """
    _,ids,p,y = tr
    e = len(bank.idx)
    assert 1<=k<=n<e and len(bank.gate)==e
    if priority is None:
        score = p.new_zeros(e,dtype=torch.float)
        for r,w,v in zip(ids.split(512),p.split(512),y.split(512)):
            energy = w.float().square()*v.float().square().sum(-1)
            score.scatter_add_(0,r.flatten(),energy.flatten())
    else:
        assert priority.shape==(e,) and torch.isfinite(priority).all()
        score = priority
    if eligible is not None:
        assert eligible.shape==(e,) and int(eligible.sum())>=n
        score = score.masked_fill(~eligible,float('-inf'))
    owners = score.argsort(descending=True,stable=True)[:n]
    gate,up,down = [v[owners] for v in (bank.gate,bank.up,bank.down)]
    xx = x.float()
    act = silu(xx@gate.flatten(0,1).T)*(xx@up.flatten(0,1).T)
    out = torch.bmm(act.view(len(xx),n,-1).transpose(0,1),down).flatten(1)
    dot = common.transpose(0,1).flatten(1)@out.T
    norm = out.square().sum(1).clamp_min(1e-20)
    sim = dot.abs()/norm.sqrt()
    sim[owners,torch.arange(n,device=x.device)] = float('inf')
    idx = sim.topk(k).indices
    coeff = (dot/norm).gather(1,idx).clamp(-.5,.5)
    mine = owners[idx]==torch.arange(e,device=x.device)[:,None]
    coeff[mine] = 1.
    if private:
        coeff[~mine] = 0.
    return Bank(gate,up,down,idx,coeff,owners=owners)


def foreign(bank):
    e = len(bank.idx)
    owners = getattr(bank,'owners',None)
    if owners is None:
        source = bank.idx//(len(bank.gate)//e)
    else:
        source = owners[bank.idx]
    return source!=torch.arange(e,device=bank.idx.device)[:,None]
