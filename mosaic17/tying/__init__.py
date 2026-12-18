"""Selective sharing with XVI's 576-wide clone initialization."""
import json
import torch
from torch import nn
from torch.nn import functional as F

MASKS = ("g", "u", "d", "gu", "gd", "ud", "gud", "clone", "private")


def layout(mask):
    if mask not in MASKS:
        raise ValueError(mask)
    links = "" if mask in ("private", "clone") else mask
    rows = [[] for _ in range(12)]
    counts = []
    for role in "gud":
        n = 0
        for i, row in enumerate(rows):
            if i >= 8 and links and links[(i-8) % len(links)] == role:
                row.append(i-8)
            else:
                row.append(n)
                n += 1
        counts.append(n)
    return rows, counts


class Bank(nn.Module):
    def __init__(self, variant, d=1024, width=576, probe_steps=(1,128,1024)):
        super().__init__()
        prefix, mask, *modes = variant.split("_", 2)
        if prefix != "c":
            raise ValueError(variant)
        self.mode, self.width, self.tile, self.d = variant, width, width, d
        self.maps, self.counts = layout(mask)
        for role, ids in zip("GUD", zip(*self.maps)):
            raw = torch.empty(12, width, d)
            nn.init.normal_(raw, std=(24*width if role == "D" else d)**-0.5)
            if mask != "private":
                raw[8:].copy_(raw[:4])
            # One leaf and one optimizer state per physical matrix.
            setattr(self, role, nn.ParameterList(
                nn.Parameter(raw[ids.index(k)].clone()) for k in range(max(ids)+1)))
        self.mod = None
        if modes:
            from modulation import Modulation
            self.mod = Modulation(modes[0], d, width, width, depth=12)
        self.probe_steps = probe_steps
        self.calls = 0
        self.pending = {}

    def matrix(self, i, j):
        return getattr(self, "GUD"[j])[self.maps[i][j]]

    def _weight(self, i, j):
        w = self.matrix(i,j)
        if (self.training and torch.is_grad_enabled() and w.requires_grad
                and self.calls in self.probe_steps and i % 8 < 4):
            w = w.view_as(w)
            w.register_hook(lambda grad: self._record(i,j,grad))
        return w

    @torch.no_grad()
    def _record(self, i, j, grad):
        self.pending[i,j] = grad.detach().float()
        if len(self.pending) != 24:
            return
        metrics, pairs = [], []
        for a in range(4):
            b = a+8
            for role in range(3):
                x, y = self.pending[a,role], self.pending[b,role]
                p, q = self.matrix(a,role), self.matrix(b,role)
                nx, ny = x.norm(), y.norm()
                cos = (x*y).sum() / (nx*ny).clamp_min(1e-30)
                wc = (p*q).sum() / (p.norm()*q.norm()).clamp_min(1e-30)
                metrics.append(torch.stack((nx,ny,cos,wc)))
                pairs.append([a,b,"GUD"[role],p is q])
        self.pending.clear()
        print(json.dumps(dict(event="tying", variant=self.mode, step=self.calls,
                              pairs=pairs, columns=["norm_a","norm_b","grad_cos","weight_cos"],
                              values=torch.stack(metrics).cpu().tolist()), allow_nan=False), flush=True)

    def forward(self, x, i):
        if i == 0 and self.training and torch.is_grad_enabled():
            self.calls += 1
        g,u,d = (self._weight(i,j) for j in range(3))
        gate, up = F.linear(x, torch.cat((g,u))).chunk(2,-1)
        h = F.silu(gate)*up if self.mod is None else self.mod(x,gate,up,i)
        return F.linear(h,d.T)

    def stats(self):
        refs = {role:[col.count(i) for i in range(n)] for role,n,col
                in zip("GUD",self.counts,zip(*self.maps))}
        unique = sum(p.numel() for p in self.parameters())
        expanded = 36*self.width*self.d
        return dict(mode=self.mode,tile=self.tile,width=self.width,counts=self.counts,
                    maps=[[row] for row in self.maps],refs=refs,unique=unique,
                    active=unique,expanded=expanded,forward_matmul_flops=2*expanded,
                    train_matmul_flops=6*expanded, modulation_params=unique-sum(self.counts)*self.width*self.d)


def build(variant, d=1024, layers=12, hidden=3072):
    if layers != 12 or hidden != 3072:
        raise ValueError("C requires layers=12 hidden=3072")
    return Bank(variant,d)
