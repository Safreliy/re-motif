"""Frozen routed SwiGLU bank. Cache only selected paths for offline fitting."""
import torch
from torch import nn
from torch.nn.functional import silu


@torch.no_grad()
def cache(bank, x, route):
    g,u,d = [bank[k] for k in ('gate','up','down')]
    keys = bank['ids'][route]
    idx = keys.flatten().argsort()
    order = idx // (keys.shape[1]*keys.shape[2])
    sizes = keys.flatten().bincount(minlength=len(g)).tolist()
    y = g.new_empty((idx.numel(),g.size(2)))
    mid = g.new_empty((idx.numel(),g.size(1)))
    for k,(dst,src) in enumerate(zip(idx.split(sizes),order.split(sizes))):
        if sizes[k]:
            a = x[src].to(g.dtype)
            h = silu(a @ g[k].T)*(a @ u[k].T)
            if "gain" in bank:
                h = (h.float()*bank["gain"][k]).to(g.dtype)
            mid[dst] = h
            y[dst] = h @ d[k].T
    return y.view(*keys.shape,-1), mid.view(*keys.shape,-1)


class Adapter(nn.Module):
    def __init__(self, bank, mode, target):
        super().__init__()
        self.mode = mode
        self.c = nn.Parameter(bank['coef'].float().clone(), requires_grad=mode!='fixed')
        _,m,h = bank['gate'].shape
        self.rank = 0
        if mode in ('dynamic','lora','adapter'):
            i,j = dict(dynamic=(h,self.c.numel()), lora=(m,h), adapter=(h,h))[mode]
            self.rank = max(1,round((target-self.c.numel())/(i+j)))
            self.a = nn.Parameter(self.c.new_empty(i,self.rank).normal_(std=i**-.5))
            self.b = nn.Parameter(self.c.new_zeros(self.rank,j))

    def forward(self,x,route,y,mid):
        c = self.c[route]
        if self.mode=='dynamic':
            a = torch.nn.functional.rms_norm(x.float(),(x.size(-1),))
            delta = (a @ self.a @ self.b).view(len(a),*self.c.shape)
            c = c + delta.gather(1,route[...,None].expand_as(c))
        out = (y.float()*c[...,None]).sum(2)
        if self.mode=='lora':
            # Shared additive update to every down matrix: D_k + B^T A^T.
            out = out + (mid.float()*c[...,None]).sum(2) @ self.a @ self.b
        if self.mode=='adapter':
            out = out + (silu(x.float() @ self.a) @ self.b)[:,None,:]
        return out


def errors(pred, y, p):
    def energies(v):
        return (v.square().sum((1,2)), (p[...,None]*v).sum(1).square().sum(1))
    return torch.stack((*energies(pred-y),*energies(y)),1)
