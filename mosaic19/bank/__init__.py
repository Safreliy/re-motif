"""Sparse mixtures of SwiGLU functions. Weights use torch.nn.Linear orientation."""
import torch
from torch.nn.functional import silu


def grouped(x, idx, first, last, up=None, gain=None):
    """Bucket sorted assignments by multiplicity to avoid quadratic padding."""
    k = len(first)
    order = idx.argsort(stable=True)
    counts = torch.bincount(idx, minlength=k)
    start = counts.cumsum(0) - counts
    # Each group pads to its own width; cap padding even for a very hot expert.
    buckets = {}
    for i, n in enumerate(counts.tolist()):
        if n:
            buckets.setdefault((n - 1).bit_length(), []).append(i)
    out, dest = [], []
    for power, keys in buckets.items():
        keys = torch.tensor(keys, device=x.device)
        ar = torch.arange(1 << power, device=x.device)
        mask = ar < counts[keys, None]
        pos = order[(start[keys, None] + ar).clamp_max(len(idx)-1)]
        a = x[pos].to(first.dtype)
        h = a.bmm(first.index_select(0, keys).transpose(1, 2))
        if up is not None:
            h = silu(h) * a.bmm(up.index_select(0, keys).transpose(1, 2))
        if gain is not None:
            h = (h.float() * gain[keys, None, :]).to(h.dtype)
        y = h.bmm(last.index_select(0, keys).transpose(1, 2))
        out.append(y[mask])
        dest.append(pos[mask])
    return torch.cat(out)[torch.cat(dest).argsort()]


def predict(bank, x, route):
    """Return per-slot expert outputs [tokens,topk,hidden], before routing weights."""
    ids = bank['ids'][route.long()]
    a = bank['coef'][route.long()]
    inputs = x[:, None, None, :].expand(*ids.shape, -1).reshape(-1, x.size(-1))
    y = grouped(inputs, ids.flatten(), bank['gate'], bank['down'], bank['up'], bank.get('gain'))
    result = (y.float().reshape(*ids.shape, -1) * a[..., None]).sum(2)
    if 'left' in bank:
        r = grouped(x.repeat_interleave(route.size(1), 0), route.long().flatten(),
                    bank['left'], bank['right'])
        result = result + r.float().view_as(result)
    return result


class Bank(torch.nn.Module):
    """Drop-in routed branch. Keep route probabilities in their source precision."""

    def __init__(self, path, device='cuda'):
        super().__init__()
        state = torch.load(path, map_location=device, weights_only=True)
        if 'gate_q6' in state or 'gate_q5' in state or 'gate_q2' in state:
            from .dp import decode
            state = decode(state)
        elif 'gate_q3' in state:
            from .hybrid import expand
            state = expand(state)
        for key, value in state.items():
            self.register_buffer(key, value)

    def forward(self, x, ids, p):
        flat = x.reshape(-1, x.shape[-1])
        r = ids.reshape(len(flat), -1)
        prob = p.reshape_as(r).float()
        state = dict(self.named_buffers())
        pieces = []
        for a,b,c in zip(flat.split(256), r.split(256), prob.split(256)):
            pieces.append((predict(state, a, b) * c.unsqueeze(-1)).sum(1))
        return torch.cat(pieces).reshape_as(x).to(x.dtype)
