"""Controls for the transferred, single-task Mosaic, before opening any query data."""
import torch
from torch import nn
from torch.nn import functional as F

from model import BASE, GROUPS, PORTS, Mosaic


@torch.no_grad()
def randomize(m, x=None, y=None, seed=0, steps=0):
    """Independently permute active ordered coefficients, preserving primitive norms.

    Preserve the zero masks, channel mixers, source normalization and graph shapes.
    All nonzero composed port outputs are also unit normalized at the call boundary.
    """
    rng = torch.Generator().manual_seed(seed)
    for row, active in zip(m.bank.taps, PORTS):
        order = torch.randperm(len(active), generator=rng)
        if torch.equal(order, torch.arange(len(active))):
            order = order.roll(1)
        row[list(active)] = row[[active[i] for i in order]]
    return m


def discrete(m, x, y, seed, steps, batch=128, schedule=None):
    """Hard edit descent. Neither continuous weights nor route scores are optimized.

    One-hot integer decisions only. The local gradient ranks candidate *edits*
    at the current hard program. Accept a batch of edits only after a forward
    pass shows lower loss on the same support mini-batch. The initial random
    readout remains exactly as initialized by transfer().
    """
    if m.tasks != 1 or not m.frozen:
        raise ValueError("expected a transferred model")
    if schedule is not None:
        if schedule.shape != (steps, batch) or schedule.dtype != torch.long:
            raise ValueError("expected a [steps,batch] int64 schedule")
        schedule = schedule.to(x.device)
        if schedule.numel() and (schedule.min() < 0 or schedule.max() >= len(x)):
            raise ValueError("support schedule index out of bounds")
    m.eval()
    m.head.requires_grad_(False)
    m.routes.requires_grad_(True)
    n = len(m.expansion)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    with torch.no_grad():
        q = m.routes[..., :n]
        ids = q.argmax(-1, keepdim=True)
        m.routes.zero_().scatter_(-1, ids, 1)
    for i in range(steps):
        idx = (torch.randint(len(x), (batch,), device=x.device, generator=generator)
               if schedule is None else schedule[i])
        images, labels = x[idx], y[idx]
        with torch.enable_grad():
            loss = F.cross_entropy(m(images), labels)
            grad = torch.autograd.grad(loss, m.routes)[0][..., :n]
        with torch.no_grad():
            current = q.argmax(-1, keepdim=True)
            value, candidate = grad.min(-1, keepdim=True)
            gain = grad.gather(-1, current) - value
            # Decrease the number of simultaneous edits near the end.
            count = max(1, int(gain.numel() * 0.0125 * (1 - i / steps)))
            winners = gain.flatten().topk(count).indices
            changed = current.clone()
            changed.flatten()[winners] = candidate.flatten()[winners]
            q.zero_().scatter_(-1, changed, 1)
            new = F.cross_entropy(m(images), labels)
            q.zero_().scatter_(-1, torch.where(new < loss, changed, current), 1)
    m.routes.requires_grad_(False)
    return m


def _leaves(index, defs, binding, gain=1.):
    """Yield one tuple per active primitive scalar in a deployed port call."""
    if index < BASE:
        for k in PORTS[index]:
            yield index, k, binding[k], gain
    else:
        for child, wiring, w in defs[index - BASE]:
            yield from _leaves(child, defs, [binding[k] for k in wiring], gain * w)


class FreeMosaic(Mosaic):
    """Map is fixed. Primitive coefficients untied across occurrences except spatial tiling."""
    def kernels(self, hard=True):
        bank = self.bank
        values = bank.leaf[bank.lookup]
        taps = F.normalize(torch.bmm(bank.wiring, values.unsqueeze(-1)).squeeze(-1), dim=-1)
        return self._mix(taps.view(-1, self.width, GROUPS, 9))


def free(m, x=None, y=None, seed=0, steps=0, scratch=False):
    """After selecting a hard map, expose one weight per scalar leaf call.

    Reload as m = free(Mosaic(**config).set_map(hard)), then load_state_dict.
    Use the same code for a fresh initialization by setting scratch=True.
    """
    if m.tasks != 1 or isinstance(m, FreeMosaic):
        raise ValueError("expected a single-task tied model")
    m.__class__ = FreeMosaic
    m.routes.requires_grad_(False)
    m.frozen = False
    m.bank.requires_grad_(True)
    m.head.requires_grad_(True)
    bank = m.bank
    ports = [p for definition in m.defs for p in definition]
    active = m.routes[..., :len(m.expansion)].detach().argmax(-1).flatten().tolist()
    leaves = [list(_leaves(i, ports, list(range(9)))) for i in active]
    n = max(map(len, leaves))
    lookup = torch.zeros(len(leaves), n, dtype=torch.long)
    wiring = torch.zeros(len(leaves), 9, n, dtype=bank.taps.dtype)
    rows, cols, out, gain, slots, offsets = zip(*(
        (row, k, target, coef, slot, j)
        for slot, leaf in enumerate(leaves) for j, (row, k, target, coef) in enumerate(leaf)))
    lookup[list(slots), list(offsets)] = torch.arange(len(rows))
    wiring[list(slots), list(out), list(offsets)] = torch.tensor(gain, dtype=wiring.dtype)
    device = bank.taps.device
    bank.register_buffer("lookup", lookup.to(device), persistent=False)
    bank.register_buffer("wiring", wiring.to(device), persistent=False)
    bank.leaf = nn.Parameter(bank.taps.detach()[list(rows), list(cols)])
    del bank.taps
    if scratch:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            bank.patch[0].reset_parameters()
            bank.patch[1].reset_parameters()
            for layer in bank.norm:
                layer.reset_parameters()
            nn.init.normal_(bank.leaf)
            nn.init.normal_(bank.mix, std=m.width**-.5)
            m.head.reset_parameters()
    return m.train()
