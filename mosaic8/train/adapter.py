"""Training graph for a frozen XLM-R suffix. Only this graph needs gradients."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .maps import FORMAT, REVISION


PAIRED = ("paired", "paired_gain", "paired_random")
ACROSS = ("cross","cross_random","cross_gain","cross_gain_random",
          "cross_private","cross_private_random")
RANDOMIZED = ("axes_random","mixed_random","private_random","micro_random")
METHODS = ACROSS + PAIRED + RANDOMIZED + ("address", "gain", "both", "private", "block", "independent",
           "shift", "scale", "lora", "random", "random_gain",
           "axes", "axes_only", "micro", "micro_only", "lora1", "mixed")
ROUTED = ("address", "both", "private", "random", "random_gain", "axes",
          "micro", "mixed", "paired", "paired_random")
WEIGHTED = PAIRED + ("gain", "both", "private", "random_gain", "micro")


class Patch(nn.Module):
    """Each source has one gain. A static route can reference it twice.

    Within a layer the sum is invariant to a permutation of the slots. A map
    replaces k distinct least preferred slots by the k most preferred slots.
    Backward uses a straight-through estimator for hard multiplicities.
    """
    def __init__(self, layer, method, width, changes, rank):
        super().__init__()
        up, down = layer.intermediate.dense, layer.output.dense
        n, h = up.weight.shape
        g = n // width
        if n % width or not 0 < 2 * changes <= g:
            raise ValueError("need disjoint source and target FFN groups")
        static = method in RANDOMIZED
        method = method.removesuffix("_random") if static else method
        self.method, self.width, self.changes = method, width, changes
        self.register_buffer("identity", torch.arange(g))
        if method in ("paired", "paired_random"):
            # Preserve the same initial private neurons as independent. Use
            # a separate CPU generator for priorities.
            with torch.random.fork_rng(devices=[]):
                gen = torch.Generator().manual_seed(int(torch.randint(2**30, ())))
                self.priority = nn.Parameter(torch.randn(g, generator=gen) * .001, requires_grad=method=="paired")
        elif method in ROUTED:
            self.priority = nn.Parameter(torch.randn(g) * .001,
                                         requires_grad=not (static or method.startswith("random")))
        if method in WEIGHTED:
            self.gain = nn.Parameter(torch.ones(g))
        if method in ("private", "shift", "axes", "axes_only"):
            self.shift = nn.Parameter(torch.zeros(h))
        if method in ("axes", "axes_only"):
            self.pre = nn.Parameter(torch.ones(h))
            self.post = nn.Parameter(torch.ones(h))
        if method in ("scale", "axes", "axes_only", "mixed"):
            self.scale = nn.Parameter(torch.ones(n))
        if method in ("lora", "lora1"):
            rank = 1 if method == "lora1" else rank
            for j, (a, b) in enumerate(((h, n), (n, h)), 1):
                setattr(self, f"A{j}", nn.Parameter(torch.randn(rank, a) * a**-.5))
                setattr(self, f"B{j}", nn.Parameter(torch.zeros(b, rank)))
        if method in PAIRED + ("independent", "block", "micro", "micro_only"):
            # Two FFN LoRA branches cost 2(h+n)r. Match independent width to it.
            if method != "block":
                m = 4 if method in ("micro","micro_only") else round(2 * (h+n) * rank / (2*h + 1))
                self.u = nn.Parameter(torch.randn(m, h) * h**-.5)
                self.b = nn.Parameter(torch.zeros(m))
                self.v = nn.Parameter(torch.zeros(h, m))
            else:
                self.slot = int(torch.randint(g, ())) * width
                s = slice(self.slot, self.slot + width)
                self.u = nn.Parameter(up.weight[s].detach().float().clone())
                self.b = nn.Parameter(up.bias[s].detach().float().clone())
                self.v = nn.Parameter(down.weight[:, s].detach().float().clone())

    def route(self):
        order = self.priority.argsort(stable=True)
        k = self.changes
        return self.identity.scatter(0, order[:k], order[-k:].flip(0))

    def mask(self):
        if self.method not in ROUTED:
            return self.gain
        route = self.route()
        # Integer scatter avoids CUDA bincount's synchronization.
        count = torch.zeros_like(route).scatter_add(0, route, torch.ones_like(route))
        ste = self.priority - self.priority.detach()
        return (count + ste) * getattr(self, "gain", 1.)

    def export(self, i):
        p = {}
        if self.method in ROUTED:
            p["route"] = (self.route() + i * self.identity.numel()).short().cpu()
        if hasattr(self, "group"):
            p["group"] = self.group.to(dtype=torch.uint8, device="cpu")
        for name in ("gain", "scale", "shift", "pre", "post", "A1", "B1", "A2", "B2"):
            if hasattr(self, name):
                p[name] = getattr(self, name).detach().cpu().half()
        if hasattr(self, "u"):
            for key, v in zip(("in", "bias", "out"), (self.u, self.b, self.v)):
                p[key] = v.detach().cpu().half()
            if hasattr(self, "slot"):
                p["slot"] = torch.tensor(self.slot, dtype=torch.int16)
        return p

    def forward(self, layer, x):
        up, down = layer.intermediate.dense, layer.output.dense
        y = up(x * self.pre.to(x) if hasattr(self, "pre") else x)
        if hasattr(self, "A1"):
            y = y + F.linear(F.linear(x, self.A1.to(x)), self.B1.to(x))
        z = layer.intermediate.intermediate_act_fn(y)
        if self.method in ROUTED or self.method in WEIGHTED:
            g = self.mask()
            weights = g.index_select(0, self.group) if hasattr(self, "group") else g.repeat_interleave(self.width)
            z = z * weights.to(z)
        if hasattr(self, "scale"):
            z = z * self.scale.to(z)
        if self.method == "block":
            z = z.clone()
            z[..., self.slot:self.slot + self.width] = 0.
        out = down(z)
        if hasattr(self, "post"):
            out = out * self.post.to(out)
        if hasattr(self, "shift"):
            out = out + self.shift.to(out)
        if hasattr(self, "A2"):
            out = out + F.linear(F.linear(z, self.A2.to(z)), self.B2.to(z))
        if hasattr(self, "u"):
            a = F.linear(x, self.u.to(x), self.b.to(x))
            out = out + F.linear(F.gelu(a), self.v.to(x))
        return layer.output.LayerNorm(x + layer.output.dropout(out))


class CrossPatch(nn.Module):
    """Train replacements from an adjacent layer. Both paths see recipient x.

    A per-slot gain, when enabled, also applies to the replacement. No donor
    output bias or donor residual is included. Inference uses a single FFN.
    """
    def __init__(self, layer, source, source_id, method, width, changes):
        super().__init__()
        n,h = layer.intermediate.dense.weight.shape
        g = n // width
        if n % width or not 0 < changes <= g:
            raise ValueError("invalid cross-layer replacement budget")
        self.width, self.changes, self.source_id = width,changes,source_id
        self.source = (source,)  # Borrow the frozen module without registering it twice.
        train = not method.endswith("_random")
        self.priority = nn.Parameter(torch.randn(2,g)*.001,requires_grad=train)
        self.register_buffer("identity",torch.arange(g))
        if method.startswith(("cross_gain","cross_private")):
            self.gain = nn.Parameter(torch.ones(g))
        if method.startswith("cross_private"):
            self.shift = nn.Parameter(torch.zeros(h))

    def choices(self):
        order = self.priority.argsort(dim=-1,descending=True,stable=True)
        return order[0,:self.changes],order[1,:self.changes]

    def export(self,i):
        tgt,src = self.choices()
        g = self.identity.numel()
        route = (self.identity+i*g).scatter(0,tgt,src+self.source_id*g)
        p = dict(route=route.short().cpu(),cross=torch.tensor(True))
        for name in ("gain","shift"):
            if hasattr(self,name):
                p[name] = getattr(self,name).detach().cpu().half()
        return p

    def forward(self,layer,x):
        tgt,src = self.choices()
        ste = self.priority - self.priority.detach()
        gain = self.gain if hasattr(self,"gain") else torch.ones_like(ste[0])
        keep = (torch.ones_like(gain).scatter(0,tgt,0.) - ste[0])*gain
        put = torch.zeros_like(gain).scatter(0,src,gain[tgt]) + ste[1]
        donor = self.source[0]
        z = layer.intermediate(x)*keep.repeat_interleave(self.width).to(x)
        other = donor.intermediate(x)*put.repeat_interleave(self.width).to(x)
        y = layer.output.dense(z) + F.linear(other,donor.output.dense.weight)
        if hasattr(self,"shift"):
            y = y + self.shift.to(y)
        return layer.output.LayerNorm(x + layer.output.dropout(y))


class Suffix(nn.Module):
    def __init__(self, model, depth, method, width=64, changes=2, rank=4):
        super().__init__()
        if model.training or method not in METHODS:
            raise ValueError("require eval() and a known adaptation method")
        if not 0 < depth <= len(model.encoder.layer):
            raise ValueError("invalid suffix depth")
        self.start = len(model.encoder.layer) - depth
        self.method, self.width = method, width
        self.layers = model.encoder.layer[self.start:]
        self.layers.requires_grad_(False)
        if method in ACROSS:
            if depth < 2:
                raise ValueError("cross needs at least two adapted layers")
            self.mods = nn.ModuleList()
            for j,layer in enumerate(self.layers):
                src = j-1 if j else 1
                self.mods.append(CrossPatch(layer,self.layers[src],self.start+src,
                                            method,width,changes))
        else:
            self.mods = nn.ModuleList([Patch(layer, method, width, changes, rank)
                                       for layer in self.layers])
        self.mods.to(next(model.parameters()).device)

    def assign(self, groups):
        """Change membership S only, preserving exact unscaled FFNs."""
        if self.method in ACROSS:
            raise ValueError("cross uses contiguous groups")
        if self.method not in ROUTED + WEIGHTED + RANDOMIZED:
            return
        for j, mod in enumerate(self.mods):
            labels = groups[self.start + j].cpu().long()
            g = mod.identity.numel()
            if g > 256 or labels.shape != (g * self.width,) or not torch.equal(
                    torch.bincount(labels), torch.full((g,), self.width)):
                raise ValueError("expected equal-size groups of all expansion neurons")
            mod.register_buffer("group", labels.to(mod.identity.device))

    def forward(self, x, mask):
        for j, (layer, mod) in enumerate(zip(self.layers, self.mods)):
            x = layer.attention(x, attention_mask=mask)[0]
            if j == len(self.layers) - 1:
                # Only CLS contributes and the FFN acts independently per token.
                x = x[:, :1]
            x = mod(layer, x)
        return F.normalize(x[:, 0].float(), dim=-1)

    def export(self, domain, seed):
        return dict(format=FORMAT, revision=REVISION, domain=domain, seed=seed,
                    method=self.method, width=self.width,
                    layers={self.start + j: m.export(self.start + j)
                            for j, m in enumerate(self.mods)})
