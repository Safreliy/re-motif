"""Eager diagnostic for step-budget pilots. No persistent change besides opt.step()."""
from itertools import combinations
import torch
from torch import nn


class _DepthViews(nn.Module):
    """Expose one view per use to observe each partial derivative before accumulation."""
    def __init__(self, bank):
        super().__init__()
        self.bank = bank
        self.views = {}

    def forward(self, x, i, **kwargs):
        if i in self.views:
            raise RuntimeError("duplicate layer")
        weights = {}
        for name in "GUD":
            param = getattr(self.bank, name)
            weights[name] = param.view_as(param)
            weights[name].retain_grad()
        self.views[i] = weights
        return torch.func.functional_call(self.bank, weights, (x, i), kwargs)


def _norm(tensors):
    return torch.stack([v.detach().float().norm() for v in tensors]).norm().item()


@torch.no_grad()
def depth_report(wrapper):
    bank = wrapper.bank
    report = {}
    for col, name in enumerate("GUD"):
        w = getattr(bank, name)
        parts = {i: row[name].grad for i, row in wrapper.views.items()}
        total = sum(reversed(list(parts.values())))
        err = (total - w.grad).norm() / w.grad.norm().clamp_min(1e-30)
        if not err.item() < 1e-5:
            raise RuntimeError("depth gradient mismatch")
        pairs = []
        for j in range(len(w)):
            used = [i for i, ids in enumerate(bank.maps[..., col].tolist()) if j in ids]
            for i, k in combinations(used, 2):
                a, b = parts[i][j].flatten(), parts[k][j].flatten()
                n, m = a.norm().item(), b.norm().item()
                cos = torch.dot(a, b).item()/(n*m) if n*m else None
                pairs.append(dict(tile=j, layers=[i,k], norms=[n,m], cosine=cos))
        report[name] = dict(pairs=pairs, relative_sum_error=err.item())
    return report


def probe_step(model, opt, x, y, gpu, loss):
    """Consume current clipped gradients once. Measure fixed-batch gradients after update."""
    before = {p: p.detach().clone() for g in opt.param_groups for p in g["params"]}
    opt.step()
    groups = {}
    for g in opt.param_groups:
        ps = g["params"]
        groups[g["role"]] = dict(lr=float(g["lr"]), weight_l2=_norm(before[p] for p in ps),
                                  update_l2=_norm(p.detach()-before[p] for p in ps),
                                  clipped_grad_l2=_norm(p.grad for p in ps if p.grad is not None))
    del before
    opt.zero_grad(set_to_none=True)
    ffn = model.ffn
    bank = all(hasattr(ffn, k) for k in ("G", "U", "D", "maps"))
    try:
        if bank:
            model.ffn = _DepthViews(ffn)
        v = loss(model, x, y.long(), gpu)
        v.backward()
        for g in opt.param_groups:
            groups[g["role"]]["fixed_grad_l2"] = _norm(
                p.grad for p in g["params"] if p.grad is not None)
        return dict(groups=groups, fixed_loss=v.item(),
                    depth=depth_report(model.ffn) if bank else {})
    finally:
        model.ffn = ffn
        opt.zero_grad(set_to_none=True)
