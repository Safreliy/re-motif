"""Task searches with an explicit neighbourhood around the source consensus."""
import torch
from torch.nn import functional as F

from model import BASE


@torch.no_grad()
def restrict(m, mode, seed, k=4):
    """Allow only the initial port and k-1 substitutes per slot during ST transfer.

    Ordering is computed once on CPU with stable ties. Random draws are independent
    of data augmentation, support sampling, initial heads and the source donor RNG.
    The restriction leaves the deployed hard graph format unchanged.
    """
    if not m.frozen or m.tasks != 1:
        raise ValueError("call on the result of transfer()")
    n = len(m.expansion)
    if mode not in ("near", "random") or not (1 <= k <= n):
        raise ValueError("unknown neighbourhood or k")
    raw = m.expansion.detach().cpu().double() @ m.bank.taps.detach().cpu().double().flatten()
    unit = F.normalize(raw, dim=1)
    score = unit @ unit.T
    if mode == "random":
        gen = torch.Generator().manual_seed(7055 + seed)
        score = torch.rand((n, n), generator=gen)
    # A single list for each starting ID across all placements, for both modes.
    score.fill_diagonal_(2.)
    order = score.argsort(descending=True, stable=True)[:, :k]
    eligible = torch.zeros(n, n, dtype=torch.bool).scatter_(1, order, True)
    base = m.routes[..., :n].argmax(-1)
    mask = eligible[base.cpu()].to(m.routes.device)
    # Finite so AdamW weight decay stays finite. Softmax underflows exactly for
    # excluded ports, with >7,000 margin left after 512 steps at the plan rate.
    m.routes[..., :n].masked_fill_(~mask, -10000.)
    m.routes[..., n:] = -10000.
    return m


@torch.no_grad()
def displacement(m, base):
    """Per-level angle proxy in the shared space of normalized effective stencils."""
    n = len(m.expansion)
    if m.defs != base["defs"]:
        raise ValueError("library changed during transfer")
    raw = m.expansion.detach().cpu().double() @ m.bank.taps.detach().cpu().double().flatten()
    unit = F.normalize(raw, dim=1)
    old = torch.tensor(base["ids"])
    new = m.routes[..., :n].argmax(-1).cpu()
    diff = (unit[new] - unit[old]).norm(dim=-1)
    return diff.mean((1, 2)).tolist()


@torch.no_grad()
def probe(m, bank):
    """Paired perturbation diagnostic only. Apply after constructing the mask."""
    if not m.frozen or m.tasks != 1:
        raise ValueError("expected transfer model")
    gen = torch.Generator().manual_seed(6131 + bank)
    noise = torch.empty(m.bank.mix.shape, dtype=torch.float32).uniform_(-1e-6, 1e-6, generator=gen)
    m.bank.mix.add_(noise.to(m.bank.mix))
    return m


@torch.no_grad()
def stats(m, base):
    """Record support of the route search and post-training occupancy by level."""
    n = len(m.expansion)
    old = torch.tensor(base["ids"])
    scores = m.routes[..., :n].detach().cpu()
    chosen = scores.argmax(-1)
    if not m.routes.requires_grad:
        # The fixed control cannot move, regardless of how other logits are encoded.
        mask = F.one_hot(old, num_classes=n).bool()
    else:
        mask = scores > -100
    allowed = mask.sum(-1).unique().tolist()
    if len(allowed) != 1 or not mask.gather(-1, old.unsqueeze(-1)).all():
        raise ValueError("invalid search mask")
    if not mask.gather(-1, chosen.unsqueeze(-1)).all():
        raise ValueError("selected an excluded port")
    depth = [0] * BASE
    for definition in m.defs:
        depth.extend([1 + max(depth[c] for c, _, _ in output) for output in definition])
    depth = torch.tensor(depth)
    result = dict(choices=allowed[0], ports=n, distance=displacement(m, base),
                  reachable_ports=mask.any((0, 1, 2)).nonzero().flatten().tolist())
    for k in (1, 2):
        available = mask[..., depth == k]
        result[f"gen{k}"] = dict(
            available_slots=available.any(-1).sum((1, 2)).tolist(),
            available_choices=available.sum((1, 2, 3)).tolist(),
            start=(depth[old] == k).sum((1, 2)).tolist(),
            selected=(depth[chosen] == k).sum((1, 2)).tolist())
    return result
