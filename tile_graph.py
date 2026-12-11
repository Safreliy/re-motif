"""Rectangular neural tiles. All coordinates and occurrence ids start at zero."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Placement:
    type: str
    level: int
    lane: int
    d: int
    w: int


def validate(depth, width, placements):
    """Check a topologically ordered, fully occupied field. Compile input/output ports."""
    if any(type(x) is not int or x <= 0 for x in (depth, width)):
        raise ValueError("expected positive integer field dimensions")
    grid = [[-1] * width for _ in range(depth)]
    shapes = {}
    for i, p in enumerate(placements):
        if (any(type(x) is not int for x in (p.level, p.lane, p.d, p.w))
                or p.d not in (1, 2) or p.w < 1
                or not 0 <= p.level <= depth - p.d
                or not 0 <= p.lane <= width - p.w):
            raise ValueError(f"out of bounds or invalid shape at {i}")
        if shapes.setdefault(p.type, (p.d, p.w)) != (p.d, p.w):
            raise ValueError(f"inconsistent shape for {p.type}")
        for row in grid[p.level:p.level+p.d]:
            for j in range(p.lane, p.lane + p.w):
                if row[j] != -1:
                    raise ValueError(f"overlap at occurrence {i} with {row[j]}")
                row[j] = i
    ports = []
    for i, p in enumerate(placements):
        ids = (grid[p.level-1][p.lane:p.lane+p.w] if p.level else [-1] * p.w)
        # By induction every source already has a path from every required input port.
        if p.level and any(j < 0 or j >= i for j in ids):
            raise ValueError(f"unreachable or out-of-order input at occurrence {i}")
        ports.append(ids)
    if -1 in grid[-1]:
        raise ValueError("unreachable output")
    return ports, grid[-1]


SHAPES = {"A": (2, 2), "B": (2, 3), "C": (1, 4), "D": (2, 4)}


def layout(depth, width, copies):
    if (any(type(x) is not int or x <= 0 for x in (depth, width, copies))
            or depth % 4 or width % 12 or copies > depth * width // 24):
        raise ValueError("need depth=4k, width=12m, 1 <= copies <= 2km")
    seen = Counter()
    placements = []
    for start in range(0, depth, 4):
        m = width // 12
        # The second band crosses boundaries between 12-lane groups.
        bands = ("AADC" * m, "BDB" + "BADB" * (m-1) + "A")
        for band, kinds in enumerate(bands):
            lane = 0
            for kind in (kinds[::-1] if start % 8 else kinds):
                d, w = SHAPES[kind]
                for level in range(start + 2*band, start + 2*band + 2, d):
                    name = f"{kind}{seen[kind] % copies}"
                    placements.append(Placement(name, level, lane, d, w))
                    seen[kind] += 1
                lane += w
    return sorted(placements, key=lambda p: (p.level, p.lane))


class Tile(nn.Module):
    """Flatten local lanes only. Each linear map spans the full tile width."""
    def __init__(self, d, w, dim, homogeneous):
        super().__init__()
        n = w * dim
        self.macs = d * n * n
        self.first = nn.Linear(n, n)
        self.second = nn.Linear(n, n) if d == 2 else None
        self.kind = "plain" if homogeneous else {(2, 2): "plain", (2, 3): "gate",
                                                 (1, 4): "tanh", (2, 4): "skip"}[d, w]

    def formula(self):
        if self.second is None:
            delta = "tanh(L1(z))" if self.kind == "tanh" else "GELU(L1(z))"
        else:
            h = {"plain": "GELU(L1(z))", "gate": "L1(z) * sigmoid(z)",
                 "skip": "z + GELU(L1(z))"}[self.kind]
            delta = f"L2({h})"
        return f"z = LayerNorm(flatten(x)), y = reshape(flatten(x) + {delta})"

    def forward(self, x):
        flat = x.flatten(1)
        z = F.layer_norm(flat, (flat.size(-1),))
        a = self.first(z)
        if self.kind == "gate":
            h = a * torch.sigmoid(z)
        elif self.kind == "tanh":
            h = torch.tanh(a)
        else:
            h = F.gelu(a)
            if self.kind == "skip":
                h = h + z
        if self.second is not None:
            h = self.second(h)
        return (flat + h).reshape_as(x)


def _params(module):
    return sum(p.numel() for p in module.parameters())


class TileGraph(nn.Module):
    def __init__(self, depth, width, dim, copies=1, homogeneous=False, *, placements=None):
        super().__init__()
        if type(dim) is not int or dim < 1:
            raise ValueError("dim must be a positive integer")
        self.depth, self.width, self.dim = depth, width, dim
        self.homogeneous = homogeneous
        self.placements = tuple(layout(depth, width, copies) if placements is None else placements)
        self.inputs, self.outputs = validate(depth, width, self.placements)
        self.tiles = nn.ModuleDict()
        for p in self.placements:
            if p.type not in self.tiles:
                self.tiles[p.type] = Tile(p.d, p.w, dim, homogeneous)
        self.macs = sum(self.tiles[p.type].macs for p in self.placements)
        # Compile adjacent ports from the same producer into a single slice.
        self.routes = []
        for p, ids in zip(self.placements, self.inputs):
            slices = []
            for k, src in enumerate(ids):
                offset = p.lane + k - (self.placements[src].lane if src >= 0 else 0)
                if k and src == ids[k-1]:
                    slices[-1] = (src, slices[-1][1], offset + 1)
                else:
                    slices.append((src, offset, offset + 1))
            self.routes.append(slices)

    @classmethod
    def example(cls, dim):
        places = [Placement("A", 0, j, 2, 2) for j in (0, 2, 4)]
        places.extend([Placement("B", 2, 0, 2, 4), Placement("A", 2, 4, 2, 2)])
        return cls(4, 6, dim, placements=places)

    def untied(self):
        """Clone current weights, preserving device, dtype, modes and RNG state."""
        result = deepcopy(self)
        result.placements = tuple(replace(p, type=f"{p.type}_{i}")
                                  for i, p in enumerate(self.placements))
        result.tiles = nn.ModuleDict({q.type: deepcopy(self.tiles[p.type])
                                      for p, q in zip(self.placements, result.placements)})
        return result

    def forward(self, x, return_trace=False):
        if x.ndim != 3 or x.shape[1:] != (self.width, self.dim):
            raise ValueError("expected [batch, width, dim]")
        trace = []
        for p, route in zip(self.placements, self.routes):
            chunks = [(x if src < 0 else trace[src])[:, a:b] for src, a, b in route]
            local = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
            trace.append(self.tiles[p.type](local))
        y = torch.cat([trace[i] for j, i in enumerate(self.outputs)
                       if j == self.placements[i].lane], dim=1)
        return (y, trace) if return_trace else y

    def describe(self):
        types = {}
        for p in self.placements:
            tile = self.tiles[p.type]
            types[p.type] = dict(name=p.type, d=p.d, w=p.w, graph=tile.formula(),
                                 parameters=_params(tile), macs=tile.macs)
        return dict(depth=self.depth, width=self.width, dim=self.dim,
                    homogeneous=self.homogeneous, parameters=_params(self), macs=self.macs,
                    types=list(types.values()), outputs=self.outputs.copy(),
                    placements=[dict(id=i, **asdict(p), inputs=self.inputs[i].copy())
                                for i, p in enumerate(self.placements)])
