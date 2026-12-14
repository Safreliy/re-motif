"""Independent, deliberately slow hard-map interpreter. CPU float64, eval only."""
import torch
from torch.nn import functional as F

from model import BASE, DILATIONS, GROUPS, PORTS


def interpret(taps, definitions, copies=None):
    """Run the recursive scalar program on the nine coordinate basis vectors.

    A child's raw value is passed to its parent. Only a call from the network
    applies L2 normalization. Optional copies record independent leaf gradients.
    """
    programs = [port for definition in definitions for port in definition]

    def call(i, x):
        if i < BASE:
            w = taps[i]
            if copies is not None:
                w = w.detach().clone().requires_grad_()
                copies.append((i, w))
            return sum(x[k] * w[k] for k in PORTS[i])
        return sum(call(child, [x[k] for k in wiring]) * gain
                   for child, wiring, gain in programs[i - BASE])

    identity = list(torch.eye(9, device=taps.device, dtype=taps.dtype))
    outputs = [call(i, identity) for i in range(BASE + len(programs))]
    return torch.stack([o / o.norm().clamp_min(1e-12) for o in outputs])


def _bn(x, layer):
    return (x - layer.running_mean[:, None, None]) * (
        layer.weight / (layer.running_var + layer.eps).sqrt())[:, None, None] + layer.bias[:, None, None]


def reference(m, x, copies=None):
    """No convolution kernels, combined task batches, routing logits or expansion tables."""
    if m.training:
        raise ValueError("running-statistics oracle requires eval()")
    bank = m.bank
    taps = interpret(bank.taps, m.defs, copies)
    unit = None
    if m.unit:
        total = taps.sum(-1, keepdim=True)
        unit = torch.where(total >= 0, 1., -1.) + (total - total.detach())
    ids = m.routes[..., :len(taps)].argmax(-1).view(m.tasks, len(DILATIONS), m.width, GROUPS)
    predictions = []
    for t in range(m.tasks):
        images = x[t] if m.tasks > 1 else x
        side = 2 if m.pyramid else 4
        pixels = F.unfold(images, side, stride=side)
        features = (bank.patch[0].weight.flatten(1) @ pixels).reshape(
            len(images), m.width, 32 // side, 32 // side)
        features = F.silu(_bn(features, bank.patch[1]))
        start = features
        for l, d in enumerate(DILATIONS):
            if m.pyramid and l == 2:
                features = features.reshape(len(images), m.width, 8, 2, 8, 2).mean((3, 5))
                start = start.reshape(len(images), m.width, 8, 2, 8, 2).mean((3, 5))
            width = features.shape[-1]
            current = taps
            if m.spatial or width == 16:
                patch = F.unfold(features, 3, dilation=d, padding=d)
                patch = patch.reshape(len(images), m.width, 9, width**2)
                if not m.spatial:
                    # Unlike the fused implementation, explicitly mask individual
                    # cross-tile references on the full 16x16 neighbourhood grid.
                    pos = torch.arange(width**2, device=x.device)
                    y, col = pos // width, pos % width
                    valid = torch.stack([((y + dy) // 2 == y // 2) & ((col + dx) // 2 == col // 2)
                                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
                    patch = patch * valid
            elif m.unit:
                patch = features.flatten(2).unsqueeze(2)
                current = unit
            else:
                patch = features.flatten(2).unsqueeze(2).expand(-1, -1, 9, -1)
            z = 0
            for g, data in enumerate(patch.chunk(GROUPS, dim=1)):
                # Combine input channels before computing the directed scalar stencil.
                weight = bank.mix[l].chunk(GROUPS, dim=1)[g]
                mixed = torch.einsum("oi,biqp->boqp", weight, data)
                z = z + torch.einsum("oq,boqp->bop", current[ids[t, l, :, g]], mixed)
            merge = features + _bn(z.reshape_as(features), bank.norm[l])
            if m.skip and l == len(DILATIONS) - 1:
                merge = merge + start
            features = F.silu(merge)
        vec = features.reshape(len(images), m.width, 2, 4, 2, 4).mean((3, 5)).flatten(1)
        if m.tasks > 1:
            predictions.append(vec @ m.head.weight[t] + m.head.bias[t])
        else:
            return vec @ m.head.weight.T + m.head.bias
    return torch.stack(predictions)
