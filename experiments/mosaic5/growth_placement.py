"""One local derivative per placement, calculated only on labeled source fit images."""
import copy

import torch
from torch.nn import functional as F

from model import Mosaic


class _Probe(Mosaic):
    def _mix(self, stencil):
        self.ports = stencil.detach().requires_grad_(True)
        return super()._mix(self.ports)


@torch.enable_grad()
def derivatives(m, x, y):
    """Gradient of the fit objective w.r.t. selected, normalized, pre-mix stencils."""
    if m.training or m.bank.training:
        raise ValueError("use frozen running statistics")
    probe = copy.copy(m)
    probe.__class__ = _Probe
    logits = probe(x)
    loss = F.cross_entropy(logits.flatten(0, -2), y.flatten())
    return torch.autograd.grad(loss, probe.ports)[0].detach().cpu().double()


def choose(mode, gradient, m, ids, patch, replacements, proposal, seed=1905):
    """Compare proposed normalized taps at each eligible slot to the installed taps.

    All candidates use the same initial derivative, held fixed over the generation.
    Ordering and the local generator are on CPU for reproducibility.
    """
    if mode not in ("all", "gradient", "shared_gradient", "random"):
        raise ValueError("unknown placement operator")
    taps = F.normalize(m.expansion.detach().cpu().double() @ m.bank.taps.detach().cpu().double().flatten(), dim=1)
    positions = patch.flatten().nonzero().flatten()
    inputs = ids.flatten()[positions]
    outputs = replacements.flatten()[positions]
    delta = taps[outputs] - taps[inputs]
    gain = -(gradient.reshape(-1, 9)[positions] * delta).sum(-1)
    requested = (len(positions) + 3) // 4
    if mode == "gradient":
        take = gain.argsort(descending=True, stable=True)[:requested]
    elif mode == "shared_gradient":
        # Task-major flattening: all instances of a given (level, output,
        # input group) share the same remainder modulo the per-task width.
        width = ids.numel() // m.tasks
        site = positions.remainder(width)
        total = gain.new_zeros(width).index_add_(0, site, gain)
        order = total.argsort(descending=True, stable=True)
        # Group eligible edits at a site. Equal site sums prefer the smaller
        # site ID. Only the last group may be truncated, in task-ID order.
        rank = order.argsort()
        take = rank[site].argsort(stable=True)[:requested]
    elif mode == "random":
        rng = torch.Generator().manual_seed(seed + proposal)
        take = torch.randperm(len(positions), generator=rng)[:requested]
    else:
        take = torch.arange(len(positions))
    keep = positions[take]
    selected = torch.zeros_like(patch).contiguous()
    selected.view(-1)[keep] = True
    return selected, dict(eligible=len(positions), predicted=float(gain[take].sum()),
                          predicted_all=float(gain.sum()), favorable=int((gain > 0).sum()),
                          locations=keep.tolist() if mode != "all" else None)
