"""Depth-specific D adapters. D is [d,width] as in F.linear."""
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("none", "diag", "diag_out", "perm", "rank8")


class LocalB(nn.Module):
    """One per logical layer. Call post_d(linear(h,D),h) with h=pre_d(z)."""
    def __init__(self, mode, d, width, layer):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.shift = (37 * layer) % width if mode == "perm" else 0
        # Weight decay on deltas pulls the scales towards identity.
        if mode == "diag":
            self.q = nn.Parameter(torch.zeros(width))
        if mode in ("diag", "diag_out"):
            self.p = nn.Parameter(torch.zeros(d))
        if mode == "rank8":
            # Use a private CPU generator to keep paired initialization intact.
            rng = torch.Generator(device="cpu").manual_seed(180400 + layer)
            a = torch.randn(8, width, device="cpu", generator=rng) * width**-.5
            self.b = nn.Parameter(torch.zeros(d, 8))
            self.a = nn.Parameter(a.to(self.b))

    def pre_d(self, z):
        if self.mode == "diag":
            return z * (1 + self.q).to(z.dtype)
        if self.shift:
            return torch.roll(z, self.shift, -1)
        return z

    def post_d(self, y, h):
        if self.mode in ("diag", "diag_out"):
            return y * (1 + self.p).to(y.dtype)
        if self.mode == "rank8":
            return y + F.linear(F.linear(h, self.a), self.b).reshape_as(y)
        return y

    def fold(self, down):
        """Reference expanded D per layer. Never assign into the shared bank."""
        if self.mode == "diag":
            down = down * (1 + self.q)
        if self.mode in ("diag", "diag_out"):
            return (1 + self.p[:, None]) * down
        if self.mode == "rank8":
            return down + self.b @ self.a
        if self.shift:
            return torch.roll(down, -self.shift, -1)
        return down
