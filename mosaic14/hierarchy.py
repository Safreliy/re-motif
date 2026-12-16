"""C. Compile a static grammar to the same two bank calls as the flat control."""
from collections import Counter
from random import Random

import torch
from torch import nn
from torch.nn import functional as F


def _rewire(rows):
    """Shuffle within columns, minimizing repeated complete rows, then stages."""
    rng = Random(13001)
    h = len(rows[0]) // 2
    columns = [list(c) for c in zip(*rows)]

    def score(candidate):
        pairs = [r[i:i+h] for r in candidate for i in (0, h)]
        return len(set(candidate)), len(set(pairs))

    def draw():
        for col in columns:
            rng.shuffle(col)
        return list(zip(*columns))

    return [list(r) for r in max((draw() for _ in range(256)), key=score)]


def mine(rows):
    """Intern parallel then sequential subgraphs. IDs follow first occurrence."""
    half = len(rows[0]) // 2
    parallel, sequential = {}, {}
    roots = []
    for row in rows:
        children = tuple(parallel.setdefault(tuple(row[i:i+half]), len(parallel))
                         for i in (0, half))
        roots.append(sequential.setdefault(children, len(sequential)))
    sequences = list(map(list, sequential))
    counts = Counter(i for root in roots for i in sequences[root])
    return dict(parallel=list(map(list, parallel)), sequential=sequences,
                roots=roots, sequence_uses=list(Counter(roots).values()),
                parallel_uses=[counts[i] for i in range(len(parallel))])


def expand(grammar):
    return [[p for branch in grammar['sequential'][root]
             for p in grammar['parallel'][branch]] for root in grammar['roots']]


def build_graph(layers, ports, blocks, flat=False):
    """Repeat aligned pairs twice, then cross second-stage partners."""
    if ports < 4 or ports % 2 or blocks % ports or blocks < 2 * ports:
        raise ValueError("C needs even ports >=4 and blocks a multiple >=2*ports")
    n = blocks // ports
    if layers < 2 * n:
        raise ValueError("C needs layers >= 2*blocks/ports to repeat each macro")
    h = ports // 2
    rows = []
    for layer in range(layers):
        cycle, group = divmod(layer, n)
        shift = (cycle + 1) // 3
        partner = (group + shift) % n
        rows.append([group * ports + j for j in range(h)] +
                    [partner * ports + j for j in range(h, ports)])
    return _rewire(rows) if flat else expand(mine(rows))


def normalize(x):
    # Explicit fp32 reduction even for low-variance SwiGLU outputs under AMP.
    return F.rms_norm(x if x.dtype == torch.float64 else x.float(), (x.shape[-1],), eps=1e-6).to(x.dtype)


class Hierarchy(nn.Module):
    """Only the compiled route tensor is persisted. No runtime weight copies."""
    def __init__(self, cfg):
        super().__init__()
        if __package__:
            from .model import Bank
        else:
            from model import Bank
        if cfg.hidden % cfg.ports:
            raise ValueError("hidden must be divisible by ports")
        self.kind = cfg.kind
        self.stage_skip = getattr(cfg, 'stage_skip', False)
        blocks = cfg.blocks
        if cfg.kind == "two_stage":
            if cfg.ports % 2:
                raise ValueError("two_stage needs even ports")
            blocks = cfg.layers * cfg.ports
            rows = torch.arange(blocks).view(cfg.layers, cfg.ports).tolist()
        else:
            rows = build_graph(cfg.layers, cfg.ports, blocks, flat=cfg.kind == "flat")
        supplied = getattr(cfg, "motif_routes", None)
        if supplied is not None:
            if cfg.kind != "hier" or len(supplied) != cfg.layers or any(
                    len(r) != cfg.ports or any(type(i) is not int for i in r) for r in supplied):
                raise ValueError("Invalid motif_routes shape or kind")
            if list(map(Counter, zip(*supplied))) != list(map(Counter, zip(*rows))):
                raise ValueError("motif_routes must preserve counts by port")
            rows = expand(mine(supplied))
        self.register_buffer("routes", torch.tensor(rows, dtype=torch.long))
        self.bank = Bank(blocks, cfg.d, cfg.hidden // cfg.ports)
        self.stage_scale = getattr(cfg, "stage_scale", "native")
        if self.stage_scale == "dense":
            # Same standard deviation as Shared.down, same random draws as native C.
            # Native variance = 1/(4*width), target = 1/(2*layers*hidden).
            with torch.no_grad():
                self.bank.down.mul_((2 / (cfg.layers * cfg.ports)) ** 0.5)
        elif self.stage_scale != "native":
            raise ValueError("stage_scale must be native or dense")

        self.stage_norm = cfg.stage_norm
        if self.stage_norm not in ("rms", "none", "layer"):
            raise ValueError("invalid stage_norm")
        self.stage_gain = cfg.stage_gain
        self.gain = (nn.Parameter(torch.full((cfg.layers,), float(cfg.stage_gain)))
                     if cfg.learn_gain else None)

    def forward(self, x, layer):
        first, second = self.routes[layer].chunk(2)
        y = self.bank(x, first)
        if self.stage_skip:
            y = x + y
        if self.stage_norm == "rms":
            y = normalize(y)
        elif self.stage_norm == "layer":
            y = F.layer_norm(y, (y.shape[-1],), eps=1e-6)
        z = self.bank(y, second)
        if self.gain is not None:
            return z * self.gain[layer]
        return z if self.stage_gain == 1 else z * self.stage_gain

    def graph(self):
        rows = self.routes.detach().cpu().tolist()
        extra = {"stage_skip": True} if self.stage_skip else {}
        extra["stage_norm"] = self.stage_norm
        extra["stage_gain"] = self.stage_gain if self.gain is None else self.gain.detach().tolist()
        if self.stage_scale != "native":
            extra["stage_scale"] = self.stage_scale
        return dict(kind=self.kind, routes=rows, stages=2, norm_eps=1e-6, **extra,
                    grammar=mine(rows), graph_bytes=self.routes.numel()*self.routes.element_size())
