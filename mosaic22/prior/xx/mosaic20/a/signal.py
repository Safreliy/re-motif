"""Train-only residual structure estimates with held-out dev diagnostics."""
import torch


def features(data,e):
    x,ids,p,y = data
    p = p.float()
    weights = p.new_zeros(len(x),e).scatter(1,ids,p)
    return x.float(),weights,(p[...,None]*y.float()).sum(1)


@torch.no_grad()
def signal(tr,dv,e=256):
    x,p,r = features(tr,e)
    xx,pp,rr = features(dv,e)
    energy = rr.square().sum().clamp_min(1e-20)
    # Projection energy is an oracle upper bound for this fixed subspace.
    # The oracle observes dev targets and is never returned as a predictor.
    def coverage(basis):
        scores = (rr@basis).square().sum(0).cumsum(0)/energy
        return {str(k):float(scores[k-1]) for k in (1,8,32,64,128,256) if k<=len(scores)}
    _,basis = torch.linalg.eigh(r.T@r)
    result = dict(oracle_pca=coverage(basis.flip(1)))
    result['mean'] = float((rr-r.mean(0)).square().sum()/energy)
    for name,a,b in [('router',p,pp),('linear',x,xx)]:
        cov = a.T@a
        rhs = a.T@r
        for ratio in (.01,.1,1.):
            damped = cov.clone()
            damped.diagonal().add_(ratio*cov.diagonal().mean().clamp_min(1e-16))
            w = torch.linalg.solve(damped,rhs)
            result[f'{name}_{ratio}'] = float((rr-b@w).square().sum()/energy)
    return result


@torch.no_grad()
def stratify(dv,bits):
    x,ids,p,y = dv
    q = torch.as_tensor(bits,device=ids.device)[ids]
    energy = y.float().square().sum(-1)*p.float().square()
    # Diagonal terms only; interference between experts is reported separately.
    total = energy.sum().clamp_min(1e-20)
    out = {str(k):float(energy[q==k].sum()/total) for k in (0,2,3,4,5,6)}
    out['mix_over_diagonal'] = float((y*p[...,None]).sum(1).square().sum()/total)
    return out
