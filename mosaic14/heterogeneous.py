"""Mixed gated MLPs, packed in aligned pairs for a single up/down GEMM."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .hierarchy import Hierarchy
else:
    from hierarchy import Hierarchy


def build(cfg):
    return Heterogeneous(cfg)


@torch.no_grad()
def align_channels(bank, widths):
    """Keep gate/value pairings with the original down columns across width changes."""
    # Original storage per pair [gate0 value0 gate1 value1], equal widths.
    pairs = bank.up.reshape(-1, 2, 2, bank.down.shape[-1], bank.up.shape[-1])
    gate, value = pairs.transpose(1, 2).flatten(2, 3).unbind(1)
    a, b = gate.split(widths, 1)
    x, y = value.split(widths, 1)
    bank.up.copy_(torch.cat([a,x,b,y], 1).view_as(bank.up))


class MixedBank(nn.Module):
    def __init__(self, bank, widths, gates):
        super().__init__()
        self.widths, self.gates = widths, gates
        # Reinterpret the same random draws as variable-width address slices.
        self.up = bank.up
        self.down = bank.down
        self.drop = None

    def forward(self, x, ids):
        up = self.up.index_select(0, ids).flatten(0, 1)
        down = self.down.index_select(0, ids).transpose(0, 1).flatten(1)
        parts = F.linear(x, up).split([2*w for w in self.widths], -1)
        terms = []
        for slot, (part, gate) in enumerate(zip(parts, self.gates)):
            a, b = part.chunk(2, -1)
            y = (F.silu(a) if gate == 'silu' else F.gelu(a, approximate='tanh')) * b
            if self.drop is not None and int(ids[slot]) in self.drop:
                y = torch.zeros_like(y)
            terms.append(y)
        return F.linear(torch.cat(terms, -1), down)


class Heterogeneous(Hierarchy):
    def __init__(self, cfg):
        if cfg.ports != 4 or not cfg.stage_skip or cfg.stage_scale != 'dense':
            raise ValueError('B requires four ports, stage_skip and dense stage_scale')
        super().__init__(cfg)
        self.mode = cfg.options.get('hetero_mode', 'mixed')
        w = cfg.hidden // 4
        small = (2*w + 1)//3
        choices = {
            'mixed': ((small, 2*w-small), ('gelu', 'silu')),
            'reverse': ((2*w-small, small), ('gelu', 'silu')),
            'balanced': ((w, w), ('gelu', 'silu')),
            'gelu': ((w, w), ('gelu', 'gelu')),
            'silu': ((w, w), ('silu', 'silu')),
        }
        if self.mode not in choices:
            raise ValueError('unknown hetero_mode')
        self.bank = MixedBank(self.bank, *choices[self.mode])
        self.aligned = cfg.options.get('align_channels', False)
        if self.aligned:
            align_channels(self.bank, self.bank.widths)

    def graph(self):
        g = super().graph()
        counts = Counter(i for row in g['routes'] for i in row)
        if self.aligned:
            g['align_channels'] = True
        g.update(hetero_mode=self.mode, addresses=[
            dict(id=i, width=self.bank.widths[i%2], gate=self.bank.gates[i%2],
                 calls=counts[i], stage=1+i%4//2)
            for i in sorted(counts)])
        return g
