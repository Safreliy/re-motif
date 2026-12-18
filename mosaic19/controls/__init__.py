"""Layerwise controls. Packed sizes are analytical tensor payloads."""
import torch
import torch.nn.functional as F


def quant(w, bits, group=128, steps=4):
    """Symmetric 2**bits midrise levels with per-group BF16 step."""
    assert 1 <= bits <= 8 and w.shape[-1] % group == 0
    a = w.float().reshape(-1, group)
    maximum = (2**bits - 1) / 2
    scale = a.abs().amax(-1, keepdim=True) / maximum
    for i in range(steps + 1):
        if i == steps:
            scale = scale.bfloat16().float()
        q = (a / scale.clamp_min(1e-20)).floor_().add_(0.5).clamp_(-maximum, maximum)
        if i < steps:
            scale = (a*q).sum(-1, True) / q.square().sum(-1, True)
    return (scale*q).reshape_as(w).to(w.dtype)


def quant_budget(weights, budget, group=128, steps=4):
    # Same prefix of rows per expert per matrix gets one extra bit.
    n = sum(w.numel() for w in weights)
    base, rem = divmod(8*budget - 16*(n//group), n)
    assert 1 <= base <= 8
    size = n//group*2
    out, rows = [], []
    for w in weights:
        high = rem*w.shape[1]//n
        rows.append(high)
        z = torch.empty_like(w)
        for a,b,bits in [(0,high,base+1),(high,w.shape[1],base)]:
            if a == b:
                continue
            size += w.shape[0]*(b-a)*w.shape[2]*bits//8
            for i in range(0,len(w),8):
                z[i:i+8,a:b] = quant(w[i:i+8,a:b], bits, group, steps)
        out.append(z)
    return out, dict(bytes=size, base=base, high_rows=rows, group=group, steps=steps)


def shared_vectors(weights):
    """Joint G,U input subspace and separate D output subspace."""
    g,u,d = weights
    def vectors(*blocks):
        h = blocks[0].shape[-1]
        gram = torch.zeros(h,h,device=g.device)
        for w in blocks:
            for chunk in w.split(8):
                a = chunk.reshape(-1,h).float()
                gram.addmm_(a.T, a)
        return torch.linalg.eigh(gram)[1].flip(1)
    return vectors(g,u), vectors(d.transpose(1,2))


def projected(weights, vectors, budget):
    g,u,d = weights
    e,m,h = g.shape
    unit = (2*h + 3*e*m)*2
    rank = min(h,budget//unit)
    assert rank > 0
    def project(w,v):
        # Round both factors to bf16 before reconstruction.
        z = torch.empty_like(w)
        basis = v[:,:rank].bfloat16().float()
        for y,a in zip(z.split(8), w.split(8)):
            coef = (a.float() @ basis).bfloat16().float()
            y.copy_(coef @ basis.T)
        return z
    v,r = vectors
    return [project(g,v),project(u,v),project(d.transpose(1,2),r).transpose(1,2)], dict(rank=rank,bytes=rank*unit)


def predict(weights, x, ids):
    g,u,d = weights
    order = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount(minlength=len(g)).tolist()
    y = x.new_empty(ids.numel(), x.size(-1))
    for i,ix in enumerate(order.split(counts)):
        if len(ix):
            a = x[ix // ids.size(1)]
            y[ix] = F.linear(F.silu(F.linear(a,g[i]))*F.linear(a,u[i]),d[i])
    return y.view(*ids.shape,-1)


def metrics(y, ref, p, doc, e):
    y,ref,p = y.float(),ref.float(),p.float().unsqueeze(-1)
    def errors(a,b):
        num = (a-b).square().sum(-1)
        den = b.square().sum(-1)
        return num,den
    def ratio(n,d):
        return n.sum()/d.sum().clamp_min(1e-30)
    n,d = errors(y,ref)
    m,t = errors((y*p).sum(1),(ref*p).sum(1))
    ids = e.flatten()
    count = ids.bincount()
    def byid(a):
        return a.new_zeros(len(count)).scatter_add_(0,ids,a.flatten())
    macro = byid(n)/byid(d).clamp_min(1e-30)
    docs = {}
    for key in sorted(set(doc)):
        mask = torch.tensor([v==key for v in doc],device=y.device)
        docs[str(key)] = [float(a[mask].double().sum()) for a in (n,d,m,t)]
    return dict(expert_nmse=ratio(n,d).item(),moe_nmse=ratio(m,t).item(),
                expert_macro=macro[count>0].mean().item(),seen=int((count>0).sum()),
                expert_p99=float((n/d.clamp_min(1e-30)).quantile(.99)),
                moe_p99=float((m/t.clamp_min(1e-30)).quantile(.99)),docs=docs)
