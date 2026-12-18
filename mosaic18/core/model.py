import torch
from torch import nn
from torch.nn import functional as F


class Primitive(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.width = width
        self.up = nn.Linear(d, 2*width, bias=False)
        self.down = nn.Linear(width, d, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate)*value)


class Layer(nn.Module):
    def __init__(self, d, heads, layers):
        super().__init__()
        self.norm1 = nn.RMSNorm(d, eps=1e-5)
        self.norm2 = nn.RMSNorm(d, eps=1e-5)
        self.heads = heads
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.qkv.weight, std=d**-0.5)
        nn.init.normal_(self.out.weight, std=(2*layers*d)**-0.5)

    def forward(self, x, cos, sin, past):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b,t,3,self.heads,-1).transpose(1,3).unbind(2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)

        def rotate(z):
            left, right = z.chunk(2, -1)
            return z*cos + torch.cat((-right,left), -1)*sin

        k = rotate(k)
        if past is not None:
            if t != 1:
                raise ValueError("decode one token per cached step")
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        y = F.scaled_dot_product_attention(rotate(q), k, v, is_causal=past is None)
        return x + self.out(y.transpose(1,2).reshape(b,t,d)), (k,v)


class Decoder(nn.Module):
    def __init__(self, ffn, vocab_size=4096, d=1024, layers=12, heads=16, hidden=3072, context=512):
        nn.Module.__init__(self)
        self.ffn = ffn
        self.backend = 'explicit'
        self.context, self.d, self.hidden = context, d, hidden
        self.embed = nn.Embedding(vocab_size,d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(Layer(d, heads, layers) for _ in range(layers))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        h = d//heads
        angle = torch.outer(torch.arange(context), 10000**(-torch.arange(0,h,2)/h)).repeat(1,2)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, ids, use_cache=False, past=None):
        start = 0 if past is None else past[0][0].size(2)
        stop = start + ids.size(1)
        if stop > self.context:
            raise ValueError("context exceeded")
        x = self.embed(ids)
        cache = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, self.cos[start:stop], self.sin[start:stop],
                          None if past is None else past[i])
            if use_cache:
                cache.append(kv)
            if hasattr(self, "ffn"):
                if getattr(self.ffn, "uses_offset", False):
                    x = x + self.ffn(layer.norm2(x), i, offset=start)
                else:
                    x = x + self.ffn(layer.norm2(x), i)
                continue
        logits = F.linear(self.norm(x), self.embed.weight)
        return (logits, cache) if use_cache else logits

