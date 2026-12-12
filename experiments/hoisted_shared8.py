"""Shared-8 with one differentiable weight gather per tensor and forward."""

import torch
from torch.nn import functional as F

from lm_models import DEPTH, HIDDEN, SLOTS, LanguageModel


class HoistedShared8(LanguageModel):
    def __init__(self, vocab_size, context_length):
        super().__init__("motif_small", vocab_size, context_length)

    def forward(self, tokens):
        t = tokens.size(1)
        if not 1 <= t <= self.positions.num_embeddings:
            raise ValueError("sequence length outside model context")
        x = self.tokens(tokens) + self.positions.weight[:t]

        dtype = self.blocks[0].up.weight.dtype
        device_type = x.device.type
        if dtype != torch.float64 and torch.is_autocast_enabled(device_type):
            dtype = torch.get_autocast_dtype(device_type)
        ids = self.basis.layout.flatten()
        # Gather before casting so each shared gradient is accumulated in the
        # parameter dtype. Unbind keeps the backward join at a single node.
        weights = self.basis.weight.index_select(0, ids).to(dtype)
        biases = self.basis.bias.index_select(0, ids).to(dtype)
        weight_by_layer = weights.unflatten(0, (DEPTH, SLOTS)).unbind()
        bias_by_layer = biases.unflatten(0, (DEPTH, SLOTS)).unbind()

        def apply_basis(h, layer):
            weight, bias = weight_by_layer[layer], bias_by_layer[layer]
            slots = h.reshape(-1, SLOTS, HIDDEN).transpose(0, 1)
            slots = F.silu(slots + bias[:, :1])
            for phase in range(2):
                update = torch.bmm(slots, weight[:, phase])
                slots = slots + F.silu(update + bias[:, phase + 1:phase + 2])
            return slots.transpose(0, 1).reshape_as(h)

        for i, block in enumerate(self.blocks):
            x = block(x, apply_basis, i)
        return F.linear(self.norm(x), self.tokens.weight)
