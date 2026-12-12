"""Static inference layouts for the original eight-type LM."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from lm_models import HEADS, HIDDEN, SLOTS, WIDTH


class PackedGroup(nn.Module):
    def __init__(self, weight, bias, repeat):
        super().__init__()
        self.types = weight.size(0)
        self.repeat = repeat
        self.register_buffer("weight", weight.transpose(0, 1).contiguous())
        self.register_buffer("bias", bias.transpose(0, 1).unsqueeze(2).contiguous())

    def forward(self, x, approximation):
        tokens = x.size(0)
        h = x.reshape(tokens, self.types, self.repeat, HIDDEN).transpose(0, 1)
        h = h.reshape(self.types, tokens * self.repeat, HIDDEN)
        h = F.silu(h + self.bias[0])
        h = h + F.silu(torch.bmm(h, self.weight[0]) + self.bias[1])
        if approximation != "drop_last":
            update = torch.bmm(h, self.weight[1]) + self.bias[2]
            h = h + (0.5 * update if approximation == "linear_last" else F.silu(update))
        return h.reshape(self.types, tokens, self.repeat * HIDDEN).transpose(0, 1)


class PackedLayer(nn.Module):
    def __init__(self, basis, ids, grouped, dtype, packed_groups, quantize):
        super().__init__()
        buckets = {}
        slots = {}
        for slot, type_id in enumerate(ids):
            slots.setdefault(type_id, []).append(slot)
        if grouped:
            for type_id, placements in sorted(slots.items()):
                buckets.setdefault(len(placements), []).append((type_id, placements))
        else:
            buckets[1] = [(type_id, [slot]) for slot, type_id in enumerate(ids)]

        self.groups = nn.ModuleList()
        self.widths = []
        order = []
        for repeat, entries in sorted(buckets.items()):
            types = [type_id for type_id, _ in entries]
            for _, placements in entries:
                order.extend(placements)
            self.widths.append(len(types) * repeat * HIDDEN)
            key = repeat, tuple(types)
            if key not in packed_groups:
                weight = basis.weight[types]
                if quantize:
                    quantization_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
                    dequantized = weight.to(quantization_dtype)
                    scale = dequantized.abs().amax(dim=-2, keepdim=True).clamp_min(1e-12) / 127
                    codes = (dequantized / scale).round().clamp(-127, 127).to(torch.int8)
                    weight = codes.to(quantization_dtype) * scale
                packed_groups[key] = PackedGroup(weight.to(dtype), basis.bias[types].to(dtype), repeat)
            self.groups.append(packed_groups[key])
        self.order = order

    def forward(self, x, approximation):
        if x.dtype != self.groups[0].weight.dtype:
            raise TypeError("pack the basis for the projected activation dtype (compute_dtype)")
        parts = x.reshape(-1, SLOTS * HIDDEN).split(self.widths, dim=-1)
        out = [group(part, approximation).flatten(1) for group, part in zip(self.groups, parts)]
        return (out[0] if len(out) == 1 else torch.cat(out, dim=-1)).reshape_as(x)


class PackedBasis(nn.Module):
    def __init__(self, layers, approximation):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.approximation = approximation

    def forward(self, x, layer):
        return self.layers[layer](x, self.approximation)


class PackedShared8(nn.Module):
    """Frozen snapshot. Rebuild after weight/dtype changes or checkpoint loading."""

    @torch.no_grad()
    def __init__(self, model, strategy="grouped", compute_dtype=None, approximation=None):
        super().__init__()
        if model.variant != "motif_small":
            raise ValueError("expected the original motif_small model")
        if strategy not in ("slots", "grouped") or approximation not in (None, "drop_last", "linear_last", "int8_weight"):
            raise ValueError("unknown inference strategy or approximation")
        self.model = deepcopy(model).eval().requires_grad_(False)
        basis = self.model.basis
        dtype = compute_dtype or basis.weight.dtype
        layers = []
        packed_groups = {}
        for ids, block in zip(basis.layout.tolist(), self.model.blocks):
            layer = PackedLayer(basis, ids, strategy == "grouped", dtype, packed_groups, approximation == "int8_weight")
            layers.append(layer)
            if strategy == "grouped":
                channels = torch.tensor(layer.order, device=basis.weight.device)[:, None] * HIDDEN
                channels = (channels + torch.arange(HIDDEN, device=channels.device)).flatten()
                block.up.weight.copy_(block.up.weight.index_select(0, channels))
                block.down.weight.copy_(block.down.weight.index_select(1, channels))
        self.model.basis = PackedBasis(layers, approximation)
        self.eval()

    def forward(self, tokens):
        return self.model(tokens)


class DecodeStep:
    """One fixed-length KV-cached step, shared by all models in this experiment.

    Benchmarks overwrite the same final position in an otherwise fixed cache.
    Construct outside measurement with a prefix of length 1 to context - 1.
    """

    @torch.no_grad()
    def __init__(self, model, prefix):
        self.model = model.model if isinstance(model, PackedShared8) else model
        self.position = prefix.size(1)
        if not 1 <= self.position < self.model.positions.num_embeddings:
            raise ValueError("prefix length outside the decode context")
        self.cache = []
        x = self.model.tokens(prefix) + self.model.positions.weight[:self.position]
        for layer, block in enumerate(self.model.blocks):
            q, k, v = self._qkv(block, x)
            shape = (*k.shape[:2], self.position + 1, k.shape[-1])
            key_cache = k.new_empty(shape)
            value_cache = v.new_empty(shape)
            key_cache[:, :, :-1].copy_(k)
            value_cache[:, :, :-1].copy_(v)
            self.cache.append((key_cache, value_cache))
            x = self._rest(x, block, F.scaled_dot_product_attention(q, k, v, is_causal=True), layer)

    @staticmethod
    def _qkv(block, x):
        b, t, _ = x.shape
        return block.qkv(block.norm1(x)).view(b, t, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()

    def _rest(self, x, block, a, layer):
        x = x + block.out(a.transpose(1, 2).reshape_as(x))
        h = block.up(block.norm2(x))
        h = F.silu(h) if self.model.basis is None else self.model.basis(h, layer)
        return x + block.down(h)

    def __call__(self, token):
        model = self.model
        x = model.tokens(token) + model.positions.weight[self.position:self.position + 1]
        for layer, (block, (key_cache, value_cache)) in enumerate(zip(model.blocks, self.cache)):
            q, k, v = self._qkv(block, x)
            key_cache[:, :, -1:].copy_(k)
            value_cache[:, :, -1:].copy_(v)
            # The sole query is at the last position and can use every cached key.
            x = self._rest(x, block, F.scaled_dot_product_attention(q, key_cache, value_cache), layer)
        return F.linear(model.norm(x), model.tokens.weight)
