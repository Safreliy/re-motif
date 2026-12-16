"""Causal decoder and shared SwiGLU primitives. Set torch.manual_seed before construction."""
from dataclasses import dataclass, field

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 4096
    d: int = 256
    layers: int = 6
    heads: int = 4
    seq: int = 256
    kind: str = "dense"
    hidden: int = 768
    ports: int = 4
    blocks: int = 8
    seed: int = 42
    stage_skip: bool = False
    stage_scale: str = "native"
    options: dict = field(default_factory=dict)
    stage_gain: float = 1.
    learn_gain: bool = False
    stage_norm: str = "rms"
    motif_routes: list | None = None


class Bank(nn.Module):
    def __init__(self, blocks, d, width):
        super().__init__()
        self.up = nn.Parameter(torch.empty(blocks, 2*width, d))
        self.down = nn.Parameter(torch.empty(blocks, d, width))
        nn.init.normal_(self.up, std=d**-0.5)
        nn.init.normal_(self.down, std=(4*width)**-0.5)

    def forward(self, x, ids, layer=None, probe=None, scales=None):
        up = self.up.index_select(0, ids)
        down = self.down.index_select(0, ids)
        if scales is not None:
            down = down * scales[:, None, None]
        if probe is not None:
            probe(layer, down)
        z = F.linear(x, up.flatten(0, 1)).unflatten(-1, (ids.numel(), -1))
        gate, value = z.chunk(2, -1)
        return F.linear((F.silu(gate)*value).flatten(-2), down.transpose(0, 1).flatten(1))


class Shared(nn.Module):
    def __init__(self, cfg, routes=None):
        super().__init__()
        c = cfg
        if c.hidden % c.ports:
            raise ValueError("hidden must be divisible by ports")
        n = c.layers*c.ports
        k = n if c.kind == "independent" else c.blocks
        if routes is None:
            routes = torch.arange(n).reshape(c.layers, c.ports) % k
            if c.kind == "random":
                g = torch.Generator().manual_seed(c.seed)
                routes = routes.flatten()[torch.randperm(n, generator=g)].view_as(routes)
            elif c.kind == "random_unique":
                if k < c.ports:
                    raise ValueError("random_unique requires blocks >= ports")
                # Shuffle via degree-preserving edge swaps on the layer/block graph.
                g = torch.Generator().manual_seed(c.seed)
                rows = routes.tolist()
                for a,b in torch.randint(n,(20*n,2),generator=g).tolist():
                    i,p = divmod(a,c.ports)
                    j,q = divmod(b,c.ports)
                    if rows[i][p] not in rows[j] and rows[j][q] not in rows[i]:
                        rows[i][p], rows[j][q] = rows[j][q], rows[i][p]
                routes = torch.tensor(rows)
            elif c.kind == "local":
                if k % 2 or c.layers % 2:
                    raise ValueError("local needs even layers and blocks")
                routes %= k//2
                routes[c.layers//2:] += k//2
            elif c.kind in ("shared", "shared_mean", "learned", "nearby") and k > c.ports:
                # Rotate each full cycle for balanced use and changing neighbours.
                slots = torch.arange(n).view_as(routes)
                routes = (slots + slots // k) % k
            if c.kind == "nearby":
                if c.layers % 2 or k != 2*c.ports:
                    raise ValueError("nearby requires even layers and two disjoint rows per cycle")
                routes = torch.cat((routes[::2], routes[1::2]))
        self.register_buffer("routes", torch.as_tensor(routes, dtype=torch.long))
        self.bank = Bank(k, c.d, c.hidden//c.ports)
        nn.init.normal_(self.bank.down, std=(2*c.layers*c.hidden)**-0.5)
        self.probe = None
        if c.kind == "shared_mean":
            # Static routes. Average before gradient clipping and AdamW.
            freq = torch.bincount(self.routes.flatten(), minlength=k)
            self.register_buffer("frequency", freq.clamp_min(1)[:,None,None], persistent=False)
            for p in self.bank.parameters():
                p.register_hook(self.average_grad)

    def average_grad(self, grad):
        return grad / self.frequency

    def forward(self, x, layer):
        return self.bank(x, self.routes[layer], layer, self.probe)

    def graph(self):
        return dict(routes=self.routes.tolist(), counts=torch.bincount(
            self.routes.flatten(), minlength=len(self.bank.up)).tolist())


class Learned(Shared):
    """Hard top-p per layer. Straight-through surrogate only on selected blocks.

    Forward amplitudes are exactly one. The selected softmax probabilities give
    a biased gate-gradient estimate. Inactive logits only see the denominator.
    Evaluation freezes the latest hard choices, including checkpoint reloads.
    """
    def __init__(self,c):
        super().__init__(c)
        if c.blocks < c.ports:
            raise ValueError("learned requires blocks >= ports")
        logits = torch.randn(c.layers,c.blocks)*0.001
        logits.scatter_add_(1,self.routes,torch.full(self.routes.shape,0.01))
        self.logits = nn.Parameter(logits)
        self.register_buffer("visits", torch.zeros_like(logits,dtype=torch.long))
        self.register_buffer("changes", torch.zeros(c.layers,dtype=torch.long))
        self.routes.copy_(self.top())
        initial = torch.zeros_like(self.visits).scatter_(1,self.routes,1)
        self.register_buffer("previous", initial)

    @torch.no_grad()
    def top(self):
        return self.logits.topk(self.routes.size(1),dim=1).indices.sort(dim=1).values

    def train(self, mode=True):
        if not mode and self.training:
            self.routes.copy_(self.top())
        return super().train(mode)

    def forward(self,x,layer):
        if not self.training:
            return super().forward(x,layer)
        if layer == 0:
            ids = self.top()
            mask = torch.zeros_like(self.visits).scatter_(1,ids,1)
            self.changes.add_((mask > self.previous).sum(1))
            self.previous.copy_(mask)
            self.visits.add_(mask)
            self.routes.copy_(ids)
        ids = self.routes[layer].clone()
        prob = self.logits[layer].softmax(0).index_select(0,ids)
        scales = 1 + (prob-prob.detach())*self.logits.size(1)
        return self.bank(x,ids,layer,self.probe,scales)

    def graph(self):
        return dict(**super().graph(), visits=self.visits.tolist(),
                    replacements=self.changes.tolist(),
                    scores=self.logits.detach().tolist())


class Dense(nn.Module):
    def __init__(self, c):
        super().__init__()
        count = c.layers
        if c.kind == "tied":
            if c.blocks % c.ports:
                raise ValueError("tied needs whole FFNs")
            count = c.blocks//c.ports
        self.units = nn.ModuleList()
        for _ in range(count):
            up = nn.Linear(c.d, 2*c.hidden, bias=False)
            down = nn.Linear(c.hidden, c.d, bias=False)
            nn.init.normal_(up.weight, std=c.d**-0.5)
            nn.init.normal_(down.weight, std=(2*c.layers*c.hidden)**-0.5)
            self.units.append(nn.ModuleList([up, down]))
        self._units = [i % count for i in range(c.layers)]

    @property
    def routes(self):
        # Keep indices on CPU to avoid synchronization when selecting a whole FFN.
        return torch.tensor(self._units)[:, None]

    def forward(self, x, layer):
        up, down = self.units[self._units[layer]]
        gate, value = up(x).chunk(2, -1)
        return down(F.silu(gate)*value)

    def graph(self):
        return dict(routes=self.routes.tolist())


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.RMSNorm(c.d, eps=1e-5)
        self.norm2 = nn.RMSNorm(c.d, eps=1e-5)
        self.heads = c.heads
        self.qkv = nn.Linear(c.d, 3*c.d, bias=False)
        self.out = nn.Linear(c.d, c.d, bias=False)
        nn.init.normal_(self.qkv.weight, std=c.d**-0.5)
        nn.init.normal_(self.out.weight, std=(2*c.layers*c.d)**-0.5)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b,t,3,self.heads,-1).transpose(1,3).unbind(2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)

        def rotate(z):
            a, b = z.chunk(2, -1)
            return z*cos + torch.cat((-b,a), -1)*sin

        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        return x + self.out(y.transpose(1,2).reshape(b,t,d))


class Model(nn.Module):
    def __init__(self, cfg, ffn=None):
        super().__init__()
        self.cfg = c = cfg
        if c.d % (2*c.heads):
            raise ValueError("even head dimension required")
        self.embed = nn.Embedding(c.vocab,c.d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.d, eps=1e-5)
        h = c.d//c.heads
        angle = torch.outer(torch.arange(c.seq), 10000**(-torch.arange(0,h,2)/h)).repeat(1,2)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        if ffn is None:
            if c.kind in ("dense","tied"):
                ffn = Dense(c)
            elif c.kind in ("hetero", "adaptive", "evolution"):
                from importlib import import_module
                name = "heterogeneous" if c.kind == "hetero" else c.kind
                module = import_module("." + name, __package__) if __package__ else import_module(name)
                ffn = module.build(c)
            elif c.kind == "learned":
                ffn = Learned(c)
            elif c.kind in ("shared","independent","random","local","shared_mean","random_unique","nearby"):
                ffn = Shared(c)
            elif c.kind in ("hier","flat","two_stage"):
                if __package__:
                    from .hierarchy import Hierarchy
                else:
                    from hierarchy import Hierarchy
                ffn = Hierarchy(c)
            else:
                raise ValueError(c.kind)
        self.ffn = ffn

    def forward(self, ids):
        t = ids.size(1)
        x = self.embed(ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, self.cos[:t], self.sin[:t])
            x = x + self.ffn(layer.norm2(x), i)
        return F.linear(self.norm(x), self.embed.weight)

    def graph(self):
        return {"kind": self.cfg.kind, **self.ffn.graph()}

    def budget(self, seq=None):
        c = self.cfg
        t = seq or c.seq
        ff = (self.ffn.active_weights() if hasattr(self.ffn, "active_weights")
              else c.layers*3*c.d*c.hidden)
        active = c.layers*4*c.d*c.d + ff + c.vocab*c.d
        return dict(params=sum(p.numel() for p in self.parameters()),
                    ffn_params=sum(p.numel() for p in self.ffn.parameters()),
                    bytes=sum(p.nbytes for p in self.state_dict().values()),
                    flops_per_token=2*active + 2*c.layers*(t+1)*c.d)
