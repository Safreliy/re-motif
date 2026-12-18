"""Compact mixed-precision bank. Loss is evaluated on decoded centres."""
import torch
from . import predict
from .fit import aggregate


def encode(b, high):
    from mosaic19.inference.packed import pack
    k=len(b['gate'])
    assert 0<=high<k
    state={key:b[key].detach() for key in ('ids','coef','gain')}
    for name in ('gate','up','down'):
        for lo,hi,bits in ((0,high,4),(high,k,3)):
            if lo==hi:
                continue
            blocks=[pack(w,bits) for w in b[name][lo:hi].split(4)]
            state[f'{name}_q{bits}']=torch.cat([d for d,_ in blocks])
            state[f'{name}_s{bits}']=torch.cat([s for _,s in blocks])
    return state


def expand(state):
    if any('gate_q'+q in state for q in ('2','5','6')):
        from .dp import decode
        return decode(state)
    from mosaic19.inference.packed import unpack
    b={key:state[key] for key in ('ids','coef','gain')}
    for name in ('gate','up','down'):
        parts=[]
        for bits in (4,3):
            if f'{name}_q{bits}' in state:
                data=state[f'{name}_q{bits}']
                scale=state[f'{name}_s{bits}']
                for d,s in zip(data.split(4),scale.split(4)):
                    parts.append(unpack(d,s,bits))
        b[name]=torch.cat(parts)
    return b


def calibrate(b, sample, steps, batch, seed, lr=.003, keep=None, snapshots=None, reference=None):
    """Distill fixed codes via per-channel gains and sparse coefficients."""
    x,r,p,y=sample
    torch.manual_seed(seed)
    coef=b['coef'].clone().requires_grad_()
    mask=1. if keep is None else keep.to(coef.dtype)
    gain=b['gain'].clone().requires_grad_()
    opt=torch.optim.Adam([coef,gain],lr=lr)
    ref_r,ref_y=(r,y) if reference is None else reference
    freq=ref_r.flatten().bincount(minlength=len(coef)).float()
    rare=(freq.mean()/freq.clamp_min(1)).sqrt().clamp(.25,4)
    floor=ref_y.float().square().sum(-1).mean()*.01
    history=[]
    for i in range(steps):
        ix=torch.randint(len(x),(batch,),device=x.device)
        route,target,prob=r[ix],y[ix].float(),p[ix]
        opt.zero_grad(set_to_none=True)
        active=dict(b,gain=gain if i>=steps//8 else gain.detach(),coef=coef*mask)
        diff=predict(active,x[ix],route)-target
        local=(diff.square().sum(-1)/(target.square().sum(-1)+floor)*rare[route]).mean()
        mix=aggregate(diff,prob).square().sum()/aggregate(target,prob).square().sum().clamp_min(1e-20)
        loss=local+mix
        loss.backward()
        opt.step()
        if snapshots is not None and i+1 in snapshots:
            snapshots[i+1]=dict(b,gain=gain.detach().clone(),coef=coef.detach().clone()*mask)
        if i%max(1,steps//10)==0 or i==steps-1:
            history.append([i,local.item(),mix.item()])
    return dict(b,gain=gain.detach(),coef=coef.detach()*mask),history


def diagonal(b, centers, trained=True):
    """Disable all sharing. Omitted experts vanish. Centres keep only self edges."""
    coef=torch.zeros_like(b['coef'])
    rows=b['ids'][centers]
    match=rows==torch.arange(len(centers),device=centers.device)[:,None]
    assert torch.all(match.sum(1)==1)
    coef[centers]=match*(b['coef'][centers] if trained else 1.)
    return dict(b,coef=coef,gain=b['gain'] if trained else torch.ones_like(b['gain']))
