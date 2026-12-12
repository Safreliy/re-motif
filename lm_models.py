"""Byte LM controls and a vectorized closed-port variant of nsgraph.model.

Each FFN input/output projection packs the occurrence-specific U/V matrices.
A slot carries one coherent type through all three SiLU phases, with residual
updates in phases 2 and 3. Boundaries are learned directly by LM training,
without the episodic inner loop. Every token executes every scheduled slot.
"""
import random
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


WIDTH, HEADS, DEPTH = 256, 4, 8
SLOTS, HIDDEN = 16, 64
UNTIED = "motif_untied"
TYPES = {"dense": 0, "motif": 32, "motif_small": 8, UNTIED: DEPTH * SLOTS}
# Match the two extra H x H weights per type by widening both dense projections.
DENSE_HIDDEN = SLOTS * HIDDEN + TYPES["motif"] * HIDDEN**2 // (DEPTH * WIDTH)


class Basis(nn.Module):
    def __init__(self, size, *, untie=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, 2, HIDDEN, HIDDEN))
        nn.init.normal_(self.weight, std=HIDDEN**-0.5)
        self.bias = nn.Parameter(torch.zeros(size, 3, HIDDEN))
        rng = random.Random(17)
        # A complete permutation per round guarantees balanced reuse.
        order = []
        for _ in range(DEPTH * SLOTS // size):
            order.extend(rng.sample(range(size), size))
        layout = torch.tensor(order).view(DEPTH, SLOTS)
        if untie:
            # Start from the same slot function as the shared model at this seed.
            # Each copy receives independent gradients and optimizer state.
            ids = layout.flatten()
            self.weight = nn.Parameter(self.weight.detach().index_select(0, ids))
            self.bias = nn.Parameter(self.bias.detach().index_select(0, ids))
            self.register_buffer("initial_type_layout", layout)
            layout = torch.arange(DEPTH * SLOTS).view(DEPTH, SLOTS)
        self.register_buffer("layout", layout)

    def forward(self, x, layer):
        ids = self.layout[layer]
        weights = self.weight.index_select(0, ids).to(x.dtype)
        biases = self.bias.index_select(0, ids).to(x.dtype)
        # Batch matrix products over slots, with all tokens as rows.
        h = x.reshape(-1, SLOTS, HIDDEN).transpose(0, 1)
        h = F.silu(h + biases[:, :1])
        for phase in range(2):
            update = torch.bmm(h, weights[:, phase])
            h = h + F.silu(update + biases[:, phase + 1:phase + 2])
        return h.transpose(0, 1).reshape_as(x)


class Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.up = nn.Linear(WIDTH, hidden, bias=False)
        self.down = nn.Linear(hidden, WIDTH, bias=False)

    def forward(self, x, basis, layer):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(
            b, t, 3, HEADS, WIDTH // HEADS
        ).permute(2, 0, 3, 1, 4).unbind()
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape_as(x))
        h = self.up(self.norm2(x))
        h = F.silu(h) if basis is None else basis(h, layer)
        return x + self.down(h)


class LanguageModel(nn.Module):
    def __init__(self, variant, vocab_size, context_length):
        super().__init__()
        if variant not in TYPES or min(vocab_size, context_length) < 1:
            raise ValueError("invalid language model configuration")
        self.variant = variant
        self.tokens = nn.Embedding(vocab_size, WIDTH)
        self.positions = nn.Embedding(context_length, WIDTH)
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)
        hidden = DENSE_HIDDEN if variant == "dense" else SLOTS * HIDDEN
        self.blocks = nn.ModuleList(Block(hidden) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        if variant == UNTIED:
            self.basis = Basis(TYPES["motif_small"], untie=True)
        else:
            self.basis = Basis(TYPES[variant]) if TYPES[variant] else None

    def forward(self, tokens):
        t = tokens.size(1)
        if not 1 <= t <= self.positions.num_embeddings:
            raise ValueError("sequence length outside model context")
        x = self.tokens(tokens) + self.positions.weight[:t]
        for i, block in enumerate(self.blocks):
            x = block(x, self.basis, i)
        return F.linear(self.norm(x), self.tokens.weight)

    def stats(self):
        layout = [] if self.basis is None else self.basis.layout.tolist()
        uses = Counter(idx for row in layout for idx in row)
        stats = dict(
            variant=self.variant, vocab_size=self.tokens.num_embeddings,
            context_length=self.positions.num_embeddings, width=WIDTH,
            heads=HEADS, depth=DEPTH, ffn_width=self.blocks[0].up.out_features,
            parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            tied_embeddings=True, basis_types=TYPES[self.variant],
            basis_parameters=0 if self.basis is None else sum(
                p.numel() for p in self.basis.parameters()
            ),
            slots_per_layer=SLOTS if layout else 0, occurrences=sum(uses.values()),
            phases=3 if layout else 0, slot_width=HIDDEN if layout else 0,
            layout=layout, uses_per_type=[uses[i] for i in range(TYPES[self.variant])],
        )
        if self.variant == UNTIED:
            stats["initial_type_layout"] = self.basis.initial_type_layout.tolist()
        return stats


def build_model(variant, vocab_size, context_length):
    return LanguageModel(variant, vocab_size, context_length)
