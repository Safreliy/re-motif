"""Conditional dev diagnostics on identical DP routes. No dev inputs enter training."""
import torch
from .bank import Bank


@torch.no_grad()
def energy(data):
    _,_,p,y = data
    return torch.cat([(w.float()[...,None]*v.float()).sum(1).square().sum(-1)
                      for w,v in zip(p.split(256),y.split(256))])


@torch.no_grad()
def report(saved,data,bits,target,bs):
    bank = Bank(**saved)
    x,ids,p,y = data
    zero = torch.tensor(bits,device=x.device)==0
    skip = zero[ids]
    any_skip = skip.any(1)
    covered = bank.coeff.ne(0).any(1)
    active = bank.coeff.abs().gt(.01).any(1)
    mass = p.float().abs()
    target = target.to(x.device)
    base = energy(data)
    errors = []
    for xx,ii,w,v in zip(x.split(bs),ids.split(bs),p.split(bs),y.split(bs)):
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            pred = bank.experts(xx,ii)
        errors.append(((pred-v.float())*w[...,None]).sum(1).square().sum(-1))
    err = torch.cat(errors)
    result = {}
    for name,mask in [('with_skip',any_skip),('without_skip',~any_skip)]:
        denom = target[mask].double().sum().item()
        loss = err[mask].double().sum().item()
        result[name] = dict(tokens=int(mask.sum()),teacher_sse=denom,
                            base_sse=base[mask].double().sum().item(),sse=loss,
                            nmse=loss/denom if denom else None)
    for name,subset in [('skipped',zero),('kept',~zero)]:
        hit = subset[ids]
        live = subset & (ids.flatten().bincount(minlength=len(bits))>0)
        result[name] = dict(experts=int(subset.sum()),seen=int(live.sum()),
            covered=int((live&covered).sum()),slots=int(hit.sum()),mass=float(mass[hit].sum()),
            covered_mass=float(mass[hit&covered[ids]].sum()),active_mass=float(mass[hit&active[ids]].sum()))
    return result
