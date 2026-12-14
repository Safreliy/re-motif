"""Batched Mosaic III. Integer route/row/macro indices use zero-based addressing."""
import math

import torch
from torch import nn


def select(x, tau, mode):
    if mode == "soft":
        return (x / tau).softmax(-1)
    hard = torch.zeros_like(x).scatter_(-1, x.argmax(-1, keepdim=True), 1.)
    if mode == "hard":
        return hard
    if mode != "ste":
        raise ValueError(mode)
    p = (x / tau).softmax(-1)
    return hard + (p - p.detach())


class Static(nn.Module):
    def __init__(self, a, b, head, bias):
        super().__init__()
        for key, tensor in zip(("a", "b", "head", "bias"), (a, b, head, bias)):
            self.register_buffer(key, tensor.detach().clone())

    def forward(self, x):
        for a, b in zip(self.a.unbind(1), self.b.unbind(1)):
            x = x.bmm(a).tanh().bmm(b).tanh()
        return x.bmm(self.head) + self.bias[:, None]


class Mosaic(nn.Module):
    def __init__(self, W=64, L=4, K=16, M=32, T=1, C=5, hier=False, route="fixed",
                 seed=0, map_seed=None, library=None, head=True, gain=1.3, free=False,
                 bit_weight=.001, diversity=0., route_bias=0.):
        super().__init__()
        if W < 16 or W == 28 or W % 4 or min(L, T, C) < 1 or W < C or min(K, M) < 2:
            raise ValueError("W >= max(C,16), W != 28, W % 4 == 0, K,M >= 2")
        if route not in ("fixed", "learned", "random") or (free and (hier or library is not None)):
            raise ValueError("incompatible graph")
        self.W, self.L, self.K, self.M, self.T, self.C = W, L, K, M, T, C
        self.hier, self.route, self.free, self.train_head = hier, route, free, head
        self.bit_weight, self.diversity = bit_weight, diversity
        if map_seed is None:
            map_seed = [seed + 101 + i for i in range(T)]
        if len(map_seed) != T:
            raise ValueError("one map seed per task")

        def sample(offset, *shape):
            return torch.stack([torch.randn(*shape, generator=torch.Generator().manual_seed(
                (int(s) + offset) % (2**63))) for s in map_seed])

        def put(name, value, learn):
            if learn:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value)

        if head:
            h = sample(11, W, C) / math.sqrt(W)
        else:
            h = nn.functional.one_hot(torch.arange(W) % C, C).float()
            h = (h / h.sum(0).sqrt()).expand(T, -1, -1).clone()
        put("head", h, head)
        put("bias", torch.zeros(T, C), head)
        r = .1 * sample(29, L, W, 4)
        if route == "fixed":
            r.zero_()
        if route == "learned":
            r[..., 0] += route_bias
        put("route_logits", r, route == "learned")
        self.register_buffer("initial_routes", r.argmax(-1))
        i = torch.arange(W)
        d = 2 ** (torch.arange(L) % 4)
        offsets = torch.stack([d, torch.where(d == 1, 2, 1), d*0 + W//4 + 1,
                               d*0 + W//2 + 1], -1)
        self.register_buffer("sources", torch.cat([i[None, :, None].expand(L, W, 1),
                             (i[None, :, None] + offsets[:, None]) % W], -1))
        self.register_buffer("targets", self.sources[..., :2].contiguous())
        if free:
            self.weights = nn.Parameter(sample(43, L, W, 2, 2, 2) * (gain/math.sqrt(2)))
            return

        gen = torch.Generator().manual_seed(seed)
        if library is None:
            bank = torch.randn(K, 2, generator=gen) * (gain/math.sqrt(2))
        else:
            bank = library["bank"].detach().cpu().clone()
            if bank.shape != (K, 2):
                raise ValueError("bank shape")
        put("bank", bank, library is None)
        if hier:
            if library is None:
                self.def_logits = nn.Parameter(.1 * torch.randn(M, 2, 2, K, generator=gen))
            else:
                defs = library["defs"].detach().cpu().clone()
                if defs.shape != (M, 2, 2):
                    raise ValueError("macro shape")
                self.register_buffer("defs", defs)
        shape = (M,) if hier else (2, 2, K)
        self.addr_logits = nn.Parameter(.1 * sample(43, L, W, *shape))

    def library(self):
        if self.free:
            raise ValueError("free weights have no shared library")
        defs = None
        if self.hier:
            defs = self.defs if hasattr(self, "defs") else self.def_logits.argmax(-1)
            defs = defs.detach().clone()
        return dict(bank=self.bank.detach().clone(), defs=defs)

    def penalty(self):
        # Proxy for marginal entropy-coded address bits, averaged over placements.
        if self.free or not self.bank.requires_grad or not (self.bit_weight or self.diversity):
            return 0.
        def entropy(p):
            return -(p * p.clamp_min(1.e-12).log2()).sum(-1)
        p = self.addr_logits.softmax(-1).reshape(-1, self.M if self.hier else self.K)
        bits = entropy(p.mean(0)) * (1 if self.hier else 4)
        if self.hier:
            q = self.def_logits.softmax(-1).reshape(-1, self.K)
            bits = bits + entropy(q.mean(0)) * (4*self.M / (self.T*self.L*self.W))
        return self.bit_weight * bits - self.diversity * (entropy(p.mean(0))-entropy(p).mean())

    def decode(self, tau=1., selection="hard"):
        if self.free:
            return self.weights
        if selection == "hard":
            idx = self.addr_logits.argmax(-1)
            if self.hier:
                idx = (self.defs if hasattr(self, "defs") else self.def_logits.argmax(-1))[idx]
            return self.bank[idx]
        p = select(self.addr_logits, tau, selection)
        if not self.hier:
            return p @ self.bank
        macros = (self.bank[self.defs] if hasattr(self, "defs") else
                  select(self.def_logits, tau, selection) @ self.bank)
        return (p @ macros.flatten(1)).reshape(self.T, self.L, self.W, 2, 2, 2)

    def matrices(self, tau=1., selection="hard"):
        t, l, w = self.T, self.L, self.W
        u, v = self.decode(tau, selection).unbind(3)
        if self.route == "learned" and selection != "hard":
            p = select(self.route_logits, tau, selection)
            coeff = torch.cat([u[..., :1], u[..., 1:] * p.unsqueeze(-2)], -1)
            idx = self.sources[None, :, :, None, :].expand_as(coeff)
        else:
            rid = self.route_logits.argmax(-1)
            second = self.sources[..., 1:].expand(t, -1, -1, -1).gather(-1, rid[..., None])
            src = torch.cat([self.sources[..., :1].expand(t, -1, -1, -1), second], -1)
            idx, coeff = src.unsqueeze(-2).expand_as(u), u
        a = u.new_zeros(t, l, 2*w, w).scatter_(-1, idx.reshape(t, l, 2*w, -1),
                                              coeff.reshape(t, l, 2*w, -1))
        dst = self.targets[None, :, :, None, :].expand_as(v)
        b = v.new_zeros(t, l, 2*w, w).scatter_(-1, dst.reshape(t, l, 2*w, 2),
                                              (v.transpose(-1, -2) / math.sqrt(2)).reshape(t, l, 2*w, 2))
        return a.transpose(-1, -2), b

    def forward(self, x, tau=1., selection="ste"):
        a, b = self.matrices(tau, selection)
        for aa, bb in zip(a.unbind(1), b.unbind(1)):
            x = x.bmm(aa).tanh().bmm(bb).tanh()
        return x.bmm(self.head) + self.bias[:, None]

    @torch.no_grad()
    def compile_hard(self):
        return Static(*self.matrices(), self.head, self.bias)

    def cost(self):
        n = self.L * self.W
        kb = (self.K - 1).bit_length()
        shared = 0 if self.free else 64*self.K + 4*self.M*kb*int(self.hier)
        bits = dict(routes=2*n*int(self.route != "fixed"),
                    indices=0 if self.free else n*((self.M-1).bit_length() if self.hier else 4*kb),
                    weights=256*n*int(self.free), head=32*(self.W+1)*self.C*int(self.train_head))
        return dict(map_bits=sum(bits.values()), map_breakdown=bits, bank_bits=shared,
                    mac=8*n+self.W*self.C, dense_mac=4*n*self.W+self.W*self.C,
                    params=sum(p.numel() for p in self.parameters() if p.requires_grad))

    @torch.no_grad()
    def export(self, task=0):
        result = {k: getattr(self, k) for k in
                  ("W", "L", "K", "M", "C", "hier", "route", "train_head", "free")}
        lib = {} if self.free else self.library()
        result.update(bank=None if self.free else lib["bank"].tolist(),
                      defs=lib["defs"].tolist() if self.hier else None,
                      indices=None if self.free else self.addr_logits[task].argmax(-1).tolist(),
                      routes=self.route_logits[task].argmax(-1).tolist(),
                      initial_routes=self.initial_routes[task].tolist(),
                      head=self.head[task].tolist(), bias=self.bias[task].tolist())
        if self.free:
            result["weights"] = self.weights[task].tolist()
        return result
