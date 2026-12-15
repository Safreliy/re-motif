"""Search on receiver tokens only. No dev/test labels or test inputs."""
import torch
import torch.nn.functional as F
from . import triplet


@torch.no_grad()
def capture(model, batch, tokens, seed):
    """Keep half CLS positions plus uniform unpadded contextual samples."""
    mask = batch["attention_mask"].bool().cpu().clone()
    mask[:, 0] = False
    generator = torch.Generator().manual_seed(seed)
    n = min(tokens//2, len(mask))
    cls = torch.randperm(len(mask), generator=generator)[:n] * mask.shape[1]
    others = mask.flatten().nonzero().flatten()
    idx = torch.cat((cls, others[torch.randperm(len(others), generator=generator)[:tokens-n]]))
    idx = idx.to(batch['input_ids'].device)
    activations = []
    def grab(_, inputs):
        activations.append(inputs[0].flatten(0, 1).index_select(0, idx))
    hooks = [l.intermediate.register_forward_pre_hook(grab) for l in model.encoder.layer]
    try:
        model(**batch)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(activations) == len(model.encoder.layer)
    return activations


@torch.no_grad()
def activation_order(model, samples):
    """Concentrate low-impact neurons by RMS activation times outgoing norm."""
    rows = []
    for layer, x in zip(model.encoder.layer, samples):
        z = layer.intermediate(x).float()
        c = triplet(layer)[2].float()
        rows.append((z.square().mean(0) * c.square().sum(1)).argsort(stable=True))
    return torch.stack(rows)


@torch.no_grad()
def reorder(model, order):
    order = torch.as_tensor(order, device=next(model.parameters()).device, dtype=torch.long)
    for l, idx in zip(model.encoder.layer, order):
        for p in triplet(l):
            p.copy_(p.index_select(0, idx))
    return model


def sqdist(a, b):
    a, b = a.flatten(1).float(), b.flatten(1).float()
    return (a.square().sum(1)[:,None] + b.square().sum(1)[None,:] - 2*(a @ b.T)).clamp_min_(0)


def calls(layer, x, width):
    _, _, c = triplet(layer)
    h = layer.intermediate(x)
    return torch.bmm(h.unflatten(1, (-1,width)).transpose(0,1), c.unflatten(0,(-1,width)))


def weight_features(layer, width):
    a, b, c = triplet(layer)
    return torch.cat((a,b[:,None],c), dim=1).view(-1, width*(2*a.shape[1]+1))


@torch.no_grad()
def statistics(model, samples, width=64):
    """Precompute costs before selecting any donor. LN includes residual and output bias."""
    layers = model.encoder.layer
    result = []
    for i, (l, x) in enumerate(zip(layers, samples)):
        first, stop = max(0,i-1), min(len(layers), i+2)
        zone = layers[first:stop]
        out = torch.cat([calls(d, x, width) for d in zone]).float()
        weights = torch.cat([weight_features(d, width) for d in zone])
        groups = len(out)//len(zone)
        sl = slice((i-first)*groups, (i-first+1)*groups)
        y = x.float() + l.output.dense(l.intermediate(x)).float()
        norm = l.output.LayerNorm
        def ln(t):
            return F.layer_norm(t, norm.normalized_shape, norm.weight.float(), norm.bias.float(), norm.eps)
        ref = ln(y)
        residual = y - out[sl]
        prune = (ln(residual)-ref).square().mean((-2,-1))
        # Evaluate every function on the receiver, in chunks to bound peak memory.
        def costs(donors):
            return (ln(residual[:,None] + donors[None]) - ref).square().mean((-2,-1))
        function = torch.cat([costs(chunk) for chunk in out.split(4)], dim=1)
        result.append(dict(prune=prune.cpu(), function=function.cpu(),
                           weight=sqdist(weights[sl], weights).cpu(),
                           response=sqdist(out[sl], out).cpu(),
                           first=first*groups))
    return result


def select(stats, percent, mode, seed=808, shortlist=4):
    """Same receivers and deletion budget across controls, except explicit forced control."""
    if mode not in ('random','weight','response','function','intra','inter','forced','prune'):
        raise ValueError(mode)
    generator = torch.Generator().manual_seed(seed)
    L, G = len(stats), len(stats[0]['prune'])
    k = round(L*G*percent/100)
    routes = torch.arange(L*G).view(L,G)
    replace = torch.zeros_like(routes, dtype=torch.bool)
    for i, s in enumerate(stats):
        n = round((i+1)*k/L) - round(i*k/L)
        order = torch.randperm(G,generator=generator) if mode=='forced' else s['prune'].argsort(stable=True)
        replace[i,order[:n]] = True
    candidates = []
    costs = []
    for i, s in enumerate(stats):
        start = s['first']
        stop = start + s['function'].shape[1]
        donor_ids = torch.arange(start, stop)
        mask = ~replace.flatten()[start:stop]
        if mode == 'intra':
            mask &= (donor_ids//G == i)
        if mode == 'inter':
            mask &= (donor_ids//G != i)
        col = donor_ids[mask]
        if len(col) < shortlist:
            raise ValueError('too few donors')
        if mode == 'random':
            metric = torch.rand(G,len(mask),generator=generator)
        else:
            metric = s[mode if mode in ('weight','response') else 'function']
        donors = col[metric[:,mask].argsort(dim=1,stable=True)[:,:shortlist]]
        rows = replace[i].nonzero().flatten()
        routes[i,rows] = donors[rows,0]
        candidates.extend(donors[rows].tolist())
        costs.extend(s['function'][rows, donors[rows,0]-start].tolist())
    assert len(routes.unique()) == L*G-k
    return dict(routes=routes.tolist(), candidates=candidates, percent=percent, mode=mode, seed=seed,
                selected=replace.flatten().nonzero().flatten().tolist(),
                mean_pair_ln=sum(costs)/k if mode!='prune' else None)


@torch.no_grad()
def prune(model, routes):
    """Delete the exact receiver rows instead of replacing them. Shrinks real GEMMs."""
    r = torch.as_tensor(routes)
    keep = r == torch.arange(r.numel()).view_as(r)
    if not keep.any(1).all():
        raise ValueError("empty layer")
    for l, row in zip(model.encoder.layer, keep):
        a,b = l.intermediate.dense,l.output.dense
        idx = row.repeat_interleave(a.out_features//len(row)).nonzero().flatten().to(a.weight.device)
        a.weight = torch.nn.Parameter(a.weight.index_select(0,idx),requires_grad=False)
        a.bias = torch.nn.Parameter(a.bias.index_select(0,idx),requires_grad=False)
        b.weight = torch.nn.Parameter(b.weight.index_select(1,idx),requires_grad=False)
        a.out_features = b.in_features = len(idx)
    return model
