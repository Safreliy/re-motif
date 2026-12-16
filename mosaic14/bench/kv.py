"""Eager cached attention for the Mosaic XIV decoder."""

import torch
import torch.nn.functional as F


class KVCache:
    """Preallocate one rotated-key and value tensor per layer on first use."""

    def __init__(self, model, capacity):
        if not 1 <= capacity <= model.cos.size(0):
            raise ValueError("cache capacity must fit the model's RoPE table")
        self.model = model
        self.capacity = capacity
        self.length = 0
        self.layers = [None] * len(model.layers)

    def rewind(self, length=0):
        """Keep the first length positions and reuse the underlying storage."""
        if not 0 <= length <= self.length:
            raise ValueError("rewind must retain a prefix of the cached sequence")
        self.length = length

    def append(self, index, k, v, start, end):
        shape = (k.size(0), k.size(1), self.capacity, k.size(-1))
        pair = self.layers[index]
        if pair is None:
            pair = self.layers[index] = (k.new_empty(shape), v.new_empty(shape))
        keys, values = pair
        if keys.shape != shape or keys.device != k.device or keys.dtype != k.dtype:
            raise ValueError("batch, device and attention dtype must stay fixed")
        keys[:, :, start:end].copy_(k)
        values[:, :, start:end].copy_(v)
        return keys[:, :, :end], values[:, :, :end]

    @property
    def nbytes(self):
        return sum(t.nbytes for pair in self.layers if pair is not None for t in pair)


@torch.inference_mode()
def forward_cached(model, ids, cache, *, last_only=False):
    """Prefill an empty cache or append one token and return its logits.

    The same embedding, norms, FFN and tied output projection are used as in
    Model.forward. The cache owns a fixed batch and belongs to one model.
    """
    if cache.model is not model or model.training:
        raise ValueError("cache requires its own model in eval mode")
    if ids.ndim != 2 or ids.size(0) == 0 or ids.size(1) == 0:
        raise ValueError("ids must have shape [batch, time] with nonzero dimensions")
    batch, tokens = ids.shape
    start = cache.length
    end = start + tokens
    if end > cache.capacity or (start and tokens != 1):
        raise ValueError("cache overflow or more than one decode token")

    x = model.embed(ids)
    cos, sin = model.cos[start:end], model.sin[start:end]
    for index, layer in enumerate(model.layers):
        q, k, v = (
            layer.qkv(layer.norm1(x)).view(batch, tokens, 3, layer.heads, -1)
            .transpose(1, 3).unbind(2)
        )
        cos_q, sin_q = cos.to(q.dtype), sin.to(q.dtype)

        def rotate(z):
            a, b = z.chunk(2, -1)
            return z * cos_q + torch.cat((-b, a), -1) * sin_q

        q, k = rotate(q), rotate(k)
        keys, values = cache.append(index, k, v, start, end)
        # The decode query is the newest token, so all stored positions are valid.
        y = F.scaled_dot_product_attention(q, keys, values, is_causal=start == 0)
        x = x + layer.out(y.transpose(1, 2).reshape_as(x))
        x = x + model.ffn(layer.norm2(x), index)

    if last_only:
        x = x[:, -1:]
    logits = F.linear(model.norm(x), model.embed.weight)
    cache.length = end
    return logits
