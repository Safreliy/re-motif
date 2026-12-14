"""Source-only B16 adjacent-pair codebook and fixed-size transfer experiment."""
import random

import torch
from torch import nn

from .graph import Graph
from .motif import Mosaic


def pairs_from_source(indices, random_seed=None):
    """Count ordered overlapping pairs, excluding row boundaries."""
    if random_seed is None:
        rows = torch.as_tensor(indices, dtype=torch.long, device="cpu").reshape(-1, 4, 15)
        counts = torch.bincount((16 * rows[..., :-1] + rows[..., 1:]).flatten(), minlength=256)
        selected = counts.argsort(descending=True, stable=True)[:16].tolist()
    else:
        selected = random.Random(random_seed).sample(range(256), 16)
    return torch.tensor([divmod(i, 16) for i in selected], dtype=torch.long)


class Macro(nn.Module):
    """Twenty-eight ordered pairs and four singletons. Only map logits train."""

    def __init__(self, bank, pairs, map_seed):
        super().__init__()
        self.graph = Graph("B", 16, 4)
        self.mode = "transfer"
        self.address = "macro"
        self.k = 16
        bank = torch.as_tensor(bank).detach().reshape(1, 16, 4).clone()
        pairs = torch.as_tensor(pairs, dtype=torch.long)
        if pairs.shape != (16, 2) or pairs.min() < 0 or pairs.max() >= 16:
            raise ValueError("need 16 pairs of B16 types")
        self.register_buffer("bank", bank)
        self.register_buffer("pairs", pairs.clone().to(bank.device))
        self.logits = nn.Parameter(torch.stack([
            torch.randn(32, 16, generator=torch.Generator().manual_seed(int(s))) * .1
            for s in map_seed
        ]).to(bank))

    def indices(self):
        return self.logits.argmax(-1)

    def expand_indices(self, ids):
        rows = ids.reshape(-1, 4, 8)
        tiles = self.pairs[rows[..., :7]].flatten(-2)
        return torch.cat([tiles, rows[..., 7:]], -1).flatten(1)

    def decode(self, indices):
        return self.bank[0][self.expand_indices(indices)].flatten(1)

    def forward(self, x, tau=1., selection="ste"):
        if selection == "hard":
            return self.graph(x, self.decode(self.indices()))
        if selection not in ("ste", "soft"):
            raise ValueError(selection)
        p = Mosaic.probability(self.logits, tau, selection).reshape(-1, 4, 8, 16)
        templates = self.bank[0][self.pairs].flatten(1)
        pairs = (p[:, :, :7] @ templates).flatten(2)
        single = p[:, :, 7] @ self.bank[0]
        return self.graph(x, torch.cat([pairs, single], 2).flatten(1))

    def cost(self):
        return dict(map_bits=128, map_breakdown=dict(indices=128, shape=0, route=0),
                    bank_bits=2176, params=64, mac=240)

    @torch.no_grad()
    def export(self, task=0):
        # Standard explicit B16 view, plus the encoded representation.
        ids = self.indices()
        return dict(graph=self.graph.spec(), bank=self.bank[0].tolist(),
                    indices=self.expand_indices(ids)[task].tolist(),
                    weights=self.decode(ids)[task].tolist(),
                    config=dict(geometry="B", width=16, depth=4, k=16, address="tile",
                                layout_seed=0, mode="transfer"),
                    macro_indices=ids[task].tolist(), pairs=self.pairs.tolist())
