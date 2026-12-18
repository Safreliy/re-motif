"""All-pairs common-input sufficient statistics and sparse projection."""
import torch
import torch.nn.functional as F

EPS = 1e-24


def statistics(w, x, route, prob, docs, block=128):
    g,u,d = w
    e,m,h = g.shape
    assert u.shape == g.shape and d.shape == (e,h,m)
    n = len(x)
    p = x.new_zeros(n,e,dtype=torch.float32).scatter_(1, route.long(), prob.float())
    mask = torch.zeros_like(p).scatter_(1,route.long(),1)
    assert mask.sum() == route.numel()
    co = mask.T @ mask
    union = co.diag()[:,None] + co.diag() - co
    gram = p.new_zeros(e,e,e)
    cross, power = torch.zeros_like(co), torch.zeros_like(co)
    idx, di = docs.unique(return_inverse=True)
    doc_stats = p.new_zeros(len(idx),2,e,e)
    near = p.new_zeros(e)
    for start in range(0,n,block):
        s = slice(start,start+block)
        a = x[s].to(g.dtype)
        gate = a @ g.mT
        near += ((gate.abs()<.1).float().mean(-1) * mask[s].T).sum(1)
        y = (F.silu(gate)*(a @ u.mT)) @ d.mT
        y = y.transpose(0,1).float()
        q = y @ y.mT
        both = torch.maximum(mask[s,:,None],mask[s,None,:])
        pq = both*q.diagonal(dim1=1,dim2=2)[:,:,None]
        cq = both*q
        power += pq.sum(0)
        cross += cq.sum(0)
        gram += (p[s].square().T @ q.flatten(1)).view_as(gram)
        hot = F.one_hot(di[s],len(idx)).float().T
        for k,z in enumerate((pq,cq)):
            doc_stats[:,k] += (hot @ z.flatten(1)).view(-1,e,e)
    assert torch.isfinite(gram).all() and torch.isfinite(cross).all()
    return dict(gram=gram,power=power,cross=cross,union=union,co=co,
                near=near/co.diag().clamp_min(1),docs=doc_stats)


def fit(st):
    power = st['power']
    c = st['cross']/power.T.clamp_min(EPS)
    return c,(c*st['cross']/power.clamp_min(EPS)).clamp(0,1)


def centers(st, k):
    _,r2 = fit(st)
    gr = st['gram']
    i = torch.arange(len(gr),device=gr.device)
    amp = gr[i,i,i].sqrt()
    utility = r2*(amp + amp.mean()*.1)[:,None]
    best = torch.zeros_like(amp)
    ids = []
    for _ in range(k):
        gain = (utility-best[:,None]).clamp_min(0).sum(0)
        if ids:
            gain[torch.stack(ids)] = -1
        j = gain.argmax()
        best = torch.maximum(best,utility.index_select(1,j.view(1)).flatten())
        ids.append(j)
    return torch.stack(ids)


def sparse(gram, bank, width):
    """Orthogonal matching pursuit using target-route p²-weighted inner products."""
    i = torch.arange(len(gram),device=gram.device)
    cov = gram[:,bank][:,:,bank].double()
    rhs = gram[i,i][:,bank].double()
    scale = cov.diagonal(dim1=1,dim2=2).clamp_min(EPS).sqrt()
    residual = rhs.clone()
    ids = i.new_empty(len(i),0)
    for _ in range(width):
        score = (residual/scale).abs().scatter_(1,ids,-1)
        ids = torch.cat((ids,score.argmax(1,keepdim=True)),1)
        cols = cov[i[:,None],ids]
        sub = cols.gather(2,ids[:,None,:].expand(-1,ids.size(1),-1))
        sub.diagonal(dim1=1,dim2=2).add_(sub.amax((1,2))[:,None]*1e-6+EPS)
        coef = torch.linalg.solve_ex(sub,rhs.gather(1,ids).unsqueeze(-1)).result.squeeze(-1)
        residual = rhs-(coef[:,:,None]*cols).sum(1)
        assert torch.isfinite(coef).all()
        yield dict(centers=bank,ids=ids,coef=coef.float())


def error(gram, mapping):
    j = mapping['centers'][mapping['ids']]
    a = mapping['coef']
    i = torch.arange(len(j),device=j.device)
    power = gram[i,i,i]
    diff = power-2*(gram[i[:,None],i[:,None],j]*a).sum(1)
    diff += (gram[i[:,None,None],j[:,:,None],j[:,None,:]]*a[:,:,None]*a[:,None,:]).sum((1,2))
    return (diff.clamp_min(0).sum()/power.sum().clamp_min(EPS)).sqrt()


def weight_cos(w):
    e = len(w[0])
    gram = w[0].new_zeros(e,e,dtype=torch.float32)
    for t in w:
        for block in t.flatten(1).split(32768,1):
            a = block.float()
            gram += a @ a.T
    norm = gram.diag().sqrt().clamp_min(EPS)
    return gram/norm[:,None]/norm


def aligned(w,i,j):
    """Sign-coupled U,D and one bijection shared by G,U,D. Greedy mutual maxima."""
    import numpy as np
    g,u,d = w
    def cos(t):
        a,b = F.normalize(t[i].float()),F.normalize(t[j].float())
        return a @ b.T
    ud = cos(u)+cos(d.mT)
    score = ((cos(g)+ud.abs())/3).cpu().numpy()
    r = c = np.arange(len(score))
    total = 0.
    while r.size:
        sub = score[np.ix_(r,c)]
        col = sub.argmax(1)
        keep = sub.argmax(0)[col] == np.arange(len(r))
        total += float(sub[keep,col[keep]].sum())
        r,c = r[~keep], np.delete(c,col[keep])
    return total/len(score)
