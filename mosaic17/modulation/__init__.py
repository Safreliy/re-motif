"""Local transformations inside a packed SwiGLU bank. No RNG consumed."""
from contextlib import contextmanager

import torch
from torch import nn
import torch.nn.functional as F

MODES = ("layer", "call", "group", "const", "pre", "post")


class Modulation(nn.Module):
    def __init__(self, mode, d, width, tile, depth=12):
        super().__init__()
        self.mode = mode = mode.removeprefix("b_")
        if mode not in MODES or min(d, width, tile, depth) <= 0 or width % tile:
            raise ValueError((mode, d, width, tile, depth))
        calls = width // tile
        self.width = width
        self.groups = {"layer": 1, "call": calls}.get(mode, 4 * calls)
        if mode in ("pre", "post"):
            self.affine = nn.Parameter(torch.zeros(depth, 2, width))
        elif width % self.groups:
            raise ValueError("grouped modulation requires tile divisible by four")
        elif mode == "const":
            self.offset = nn.Parameter(torch.zeros(depth, self.groups))
        else:
            self.weight = nn.Parameter(torch.zeros(depth, self.groups, d))

    def gains(self, x, i):
        logits = self.offset[i] if self.mode == "const" else F.linear(x, self.weight[i])
        return 2 * torch.sigmoid(-logits)

    def forward(self, x, g, u, i):
        if self.mode in ("pre", "post"):
            delta, bias = self.affine[i].to(g.dtype).unbind()
            if self.mode == "pre":
                return F.silu(g * (1 + delta) + bias) * u
            return (F.silu(g) * (1 + delta) + bias) * u
        h = F.silu(g) * u
        a = self.gains(x, i).to(h.dtype)
        if self.groups == 1:
            return h * a
        return (h.unflatten(-1, (self.groups, -1)) * a.unsqueeze(-1)).flatten(-2)


@contextmanager
def probe(model):
    """Wrap one eager dev batch. Records each depth, with no training hooks left."""
    rows = []

    @torch.no_grad()
    def measure(mod, args, output):
        x, g, u, i = args
        row = dict(mode=mod.mode, layer=int(i))
        if mod.mode in ("pre", "post"):
            delta, bias = mod.affine[i].float().unbind()
            row.update(scale_rms_delta=delta.square().mean().sqrt().item(),
                       bias_rms=bias.square().mean().sqrt().item())
        else:
            a = mod.gains(x, i).float().reshape(-1, mod.groups)
            row.update(mean=a.mean().item(), std=a.std(unbiased=False).item(),
                       token_sd=a.std(0, unbiased=False).mean().item(),
                       saturation=((a < .02) | (a > 1.98)).float().mean().item())
        rows.append(row)

    handles = [m.register_forward_hook(measure) for m in model.modules()
               if isinstance(m, Modulation)]
    try:
        yield rows
    finally:
        for handle in handles:
            handle.remove()


def build(name, d=1024, layers=12, hidden=3072):
    from bank import Bank
    width = hidden // 3
    if name in ("b_tilelayer", "b_tilecall"):
        return Bank(d, width, width // 8, layers, "independent128",
                    modulation=name.removeprefix("b_tile"))
    return Bank(d, width, width, layers, "matrix", modulation=name)
