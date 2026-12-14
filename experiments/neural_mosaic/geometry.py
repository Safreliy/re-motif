"""Batched scalar graphs. One independent network per leading task index."""

import torch
from torch import nn
from torch.nn import functional as F


def placements(geometry, width):
    if width < 2 or geometry not in ("A", "B", "C"):
        raise ValueError("expected geometry A/B/C and width >= 2")
    if geometry == "B":
        return width - 1
    if width % 2:
        raise ValueError("A and C need even width")
    return width // 2 if geometry == "A" else (width // 2) ** 2


class Graph(nn.Module):
    """Apply [tasks,depth,placements,2,2] weights to [tasks,examples,width].

    A alternates ordinary pairs with pairs starting at 1,3,...,width-1
    modulo width. B is open. C orders blocks by output pair, then input.
    Normalization counts incoming *tiles*, including repeated edges.
    """

    def __init__(self, geometry, width, depth, norm=True):
        super().__init__()
        if depth < 1:
            raise ValueError("expected positive depth")
        self.geometry, self.width, self.depth = geometry, width, depth
        self.p = placements(geometry, width)
        count = torch.ones(width, dtype=torch.long)
        if norm and geometry == "B":
            count[1:-1] = 2
        if norm and geometry == "C":
            count.fill_(width // 2)
        self.register_buffer("count", count)

    def forward(self, x, weights):
        w = self.width
        if x.ndim != 3 or x.shape[-1] != w:
            raise ValueError("expected [tasks,examples,width]")
        if weights.shape != (x.size(0), self.depth, self.p, 2, 2):
            raise ValueError("unexpected placement weights")
        scale = self.count.to(x.dtype).rsqrt()
        for t, row in enumerate(weights.unbind(1)):
            if self.geometry == "C":
                matrix = row.reshape(-1, w//2, w//2, 2, 2).transpose(2, 3)
                total = x.bmm(matrix.reshape(-1, w, w).transpose(1, 2))
            elif self.geometry == "A":
                if t % 2:
                    x = x.roll(-1, -1)
                pairs = x.unflatten(-1, (w//2, 2))
                total = torch.einsum("tnpi,tpoi->tnpo", pairs, row).flatten(-2)
                if t % 2:
                    total = total.roll(1, -1)
            else:
                pairs = x.unfold(-1, 2, 1)
                ports = torch.einsum("tnpi,tpoi->tnpo", pairs, row)
                total = F.pad(ports[..., 0], (0, 1)) + F.pad(ports[..., 1], (1, 0))
            x = torch.tanh(total * scale)
        return x
