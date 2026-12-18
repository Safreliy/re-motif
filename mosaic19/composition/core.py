"""Sparse MoE dispatch. A group is one bank entry across all tokens."""
import torch
from torch.nn.functional import linear, silu


def dispatch(route, p, ids, coef, k, mode, grouped=False):
    n = len(route)
    if mode == 'teacher':
        b, a = route, p
    else:
        b = ids[route].reshape(n, -1)
        a = (coef[route] * p.unsqueeze(-1)).reshape(n, -1)
    if mode == 'union':
        # Keep occupied slots even on cancellation. Ordering by bank avoids sort.
        flat = a.new_zeros((k, n)).scatter_add_(0, b.T, a.T)
        used = torch.zeros_like(flat, dtype=torch.bool).scatter_(0, b.T, True)
        bank, tok = used.nonzero(as_tuple=True)
        alpha = flat[bank, tok]
    else:
        assert mode in ('teacher','naive')
        bank, perm = b.flatten().sort()
        tok = perm // b.size(1)
        alpha = a.flatten()[perm]
    counts = bank.new_zeros(k).scatter_add_(0, bank, torch.ones_like(bank))
    groups = counts.cumsum(0, dtype=torch.int32) if grouped else [
        (i, v) for i, v in enumerate(counts.tolist()) if v]
    return tok, alpha, groups


def evaluate(z, weights, groups):
    g, u, d = weights
    if torch.is_tensor(groups):
        def mm(x, w):
            return torch._grouped_mm(x, w.transpose(1, 2), offs=groups)
        return mm(silu(mm(z, g)) * mm(z, u), d)
    parts = z.split([count for _, count in groups])
    return torch.cat([linear(silu(linear(x,g[i])) * linear(x,u[i]), d[i])
                      for x, (i, _) in zip(parts, groups)])


def reduce(y, tok, alpha, n):
    out = alpha.new_zeros(n, y.shape[-1])
    return out.index_add_(0, tok, y.to(alpha.dtype) * alpha[:, None])


def forward(x, weights, plan):
    tok, alpha, groups = plan
    return reduce(evaluate(x.index_select(0,tok),weights,groups), tok, alpha, len(x))
