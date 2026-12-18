"""Execution-only alternatives for one full matrix call per layer."""
from types import MethodType

import torch
import torch.nn.functional as F


def install(bank, mode):
    if mode == "stock":
        return
    assert mode in ("views", "pack", "fusion")
    assert bank.gate is not None and bank.mod is None and bank.width == bank.tile
    assert bank.maps.size(1) == 1
    bank.routes = bank.maps[:, 0].tolist()
    bank.path = mode
    bank.forward = MethodType(forward, bank)


def forward(self, x, i):
    if i == 0:
        # One UnbindBackward per bank. Selecting parameters anew at each
        # depth would zero a full bank per backward slice.
        self.parts = tuple(w.unbind(0) for w in (self.G, self.U, self.D))
        self.scores = self.gate.weight.split(1, 0)
    g, u, d = (pieces[j] for pieces, j in zip(self.parts, self.routes[i]))
    w = self.scores[i]
    if self.path == "views":
        a, b = F.linear(x, g), F.linear(x, u)
    elif self.path == "pack":
        a, b = F.linear(x, torch.cat((g, u))).chunk(2, -1)
    else:
        # Align stride to eight. No padding parameters, seven extra
        # compute-only output columns, discarded before the activation.
        mat = torch.cat((g, u, w.expand(8, -1)))
        a, b, scores = F.linear(x, mat).split([self.width, self.width, 8], -1)
        score = scores[..., :1]
    if self.path != "fusion":
        score = F.linear(x, w)
    y = F.linear(F.silu(a)*b, d.T)
    if i == len(self.routes)-1:
        del self.parts, self.scores
    return y * (2*torch.sigmoid(-score.float())).to(y.dtype)
