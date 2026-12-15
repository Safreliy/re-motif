"""Static XLM-R inference for CLS retrieval. Same execution path for all widths."""
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
from .compact import cls


@torch.no_grad()
def fuse_qkv(model):
    """Destructive, for eval only. Does not keep the original Q/K/V weights."""
    if model.training or model.config.is_decoder or getattr(model.config, "position_embedding_type", "absolute") != "absolute":
        raise ValueError("Requires an absolute-position encoder in eval mode")
    for layer in model.encoder.layer:
        attn = layer.attention.self
        source = [attn.query, attn.key, attn.value]
        w = source[0].weight
        fused = nn.Linear(w.size(1), w.size(0)*3, device=w.device, dtype=w.dtype)
        fused.weight.copy_(torch.cat([m.weight for m in source]))
        fused.bias.copy_(torch.cat([m.bias for m in source]))
        attn.qkv = fused.eval()
        del attn.query, attn.key, attn.value
    return model


def fast_encode(model, batch):
    """Fused QKV, additive padding mask, torch SDPA, last FFN evaluated on CLS only."""
    x = model.embeddings(input_ids=batch["input_ids"], token_type_ids=batch.get("token_type_ids"))
    n, length, h = x.shape
    heads = model.config.num_attention_heads
    mask = (1 - batch["attention_mask"][:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
    layers = model.encoder.layer
    for i, layer in enumerate(layers):
        qkv = layer.attention.self.qkv(x).view(n, length, 3, heads, h // heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # No downstream path from the other positions to CLS after final attention.
        if i == len(layers)-1:
            x, q = x[:, :1], q[:, :, :1]
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        z = z.transpose(1, 2).reshape(n, x.size(1), h)
        x = layer.attention.output(z, x)
        x = layer.output(layer.intermediate(x), x)
    return cls(model, x)


@lru_cache(maxsize=1)
def capture_stream(device):
    # cuBLAS retains workspaces per stream. Avoid charging old streams to
    # variants benchmarked later in the same process.
    return torch.cuda.Stream(device=device)


class Replay:
    """Single-stream pretokenized input. Include device copies and returning a fresh CLS."""
    @torch.inference_mode()
    def __init__(self, model, batch):
        self.static = {k: v.clone() for k, v in batch.items()}
        stream = capture_stream(batch["input_ids"].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                fast_encode(model, self.static)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = fast_encode(model, self.static)

    def __call__(self, model, batch):
        for k, v in self.static.items():
            if v.shape != batch[k].shape:
                raise ValueError("Input does not match captured shape")
            v.copy_(batch[k])
        self.graph.replay()
        return self.output.clone()
