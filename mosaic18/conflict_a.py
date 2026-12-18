"""Optional dev-only ablation for the original two-use matrix map, eager training."""
import torch
from bank import Bank


def cap_sum(a, b):
    """One pair per physical matrix. Leave non-conflicting contributions unchanged."""
    axes = (1, 2)
    na = torch.linalg.vector_norm(a, dim=axes, keepdim=True)
    nb = torch.linalg.vector_norm(b, dim=axes, keepdim=True)
    conflict = (a*b).sum(axes, keepdim=True) < 0
    ca = torch.where(conflict & (na > 2*nb), 2*nb/na.clamp_min(1e-30), 1.)
    cb = torch.where(conflict & (nb > 2*na), 2*na/nb.clamp_min(1e-30), 1.)
    return a*ca + b*cb


class _Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return w.view_as(w), w.view_as(w)

    @staticmethod
    def backward(ctx, a, b):
        return cap_sum(a, b)


class ConflictBank(Bank):
    def pack(self, i):
        # Both visits are permutations of the same six matrices. Index-select
        # backward puts each visit in physical order before _Pair sees it.
        n = self.counts[0]
        if i == 0:
            self._visits = [_Pair.apply(w) for w in (self.G, self.U, self.D)]
        g, u, d = (pair[i//n].index_select(0, idx) for pair, idx in
                   zip(self._visits, self.maps[i].unbind(-1)))
        if i == 2*n-1:
            del self._visits
        return torch.cat((g, u)).flatten(0, 1), d.flatten(0, 1).T


def build(variant, d=1024, layers=12, hidden=3072):
    if variant != "matrix":
        raise ValueError(variant)
    return ConflictBank(d, hidden//3, hidden//3, layers, "matrix")
