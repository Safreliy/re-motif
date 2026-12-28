"""Memory-bounded Qwen3-0.6B CPU forward. No model code is downloaded."""
import hashlib
import json
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F
from safetensors import safe_open

LAYER = 24
N = 48
FILES = {
    'model.safetensors': 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
    'config.json': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'train-00000-of-00001.parquet': 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7',
    'validation-00000-of-00001.parquet': '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
}


def verify(d):
    for name, digest in FILES.items():
        with (d / name).open('rb') as fd:
            if hashlib.file_digest(fd, 'sha256').hexdigest() != digest:
                raise ValueError(f'unexpected hash for {name}')


def articles(lines):
    body = None
    for line in lines:
        s = line.strip()
        if re.fullmatch(r'= [^=].*[^=] =', s):
            if body:
                yield ''.join(body)
            body = []
        elif body is not None and s and not s.startswith('='):
            body.append(line)
    if body:
        yield ''.join(body)


def inputs(d):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    enc = Tokenizer.from_file(str(d/'tokenizer.json'))
    rows = []
    used = set()
    for split, count in [('train', 48), ('validation', 16)]:
        tab = pq.read_table(d/f'{split}-00000-of-00001.parquet', columns=['text'])
        for text in articles(tab['text'].to_pylist()):
            ids = enc.encode(text[:2000].strip(), add_special_tokens=False).ids[:N+1]
            if len(ids) != N+1 or tuple(ids) in used:
                continue
            used.add(tuple(ids))
            rows.append(ids)
            count -= 1
            if not count:
                break
        if count:
            raise ValueError('insufficient distinct articles')
    return torch.tensor(rows)


def rms(x, w):
    return w * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def mlp(x, gate, up, down):
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T


def block(f, h, i):
    def w(name):
        return f.get_tensor(f'model.layers.{i}.{name}.weight').float()
    b, t, _ = h.shape
    z = rms(h, w('input_layernorm'))
    theta = torch.arange(t)[:, None] * (1. / (1_000_000. ** (torch.arange(0,128,2)/128)))
    theta = theta.repeat(1, 2)

    def project(key, heads):
        a = (z @ w(f'self_attn.{key}_proj').T).reshape(b,t,heads,128).transpose(1,2)
        if key == 'v':
            return a
        a = rms(a, w(f'self_attn.{key}_norm'))
        rot = torch.cat([-a[...,64:], a[...,:64]], -1)
        return a * theta.cos() + rot * theta.sin()

    q, k, v = project('q', 16), project('k', 8), project('v', 8)
    a = F.scaled_dot_product_attention(q, k.repeat_interleave(2,1),
                                       v.repeat_interleave(2,1), is_causal=True)
    h = h + a.transpose(1,2).reshape(b,t,-1) @ w('self_attn.o_proj').T
    z = rms(h, w('post_attention_layernorm'))
    weights = tuple(w(f'mlp.{k}_proj') for k in ('gate','up','down'))
    return h, z, weights


def finish(f, h, labels):
    for i in range(LAYER+1,28):
        h, z, w = block(f, h, i)
        h = h + mlp(z, *w)
    h = rms(h, f.get_tensor('model.norm.weight').float()).flatten(0,1)
    head = f.get_tensor('lm_head.weight')
    # Accumulate a full-vocabulary log partition in chunks.
    target = (head[labels.flatten()].float() * h).sum(-1)
    total = torch.full_like(target, -torch.inf)
    for part in head.split(4096):
        total = torch.logaddexp(total, (h @ part.float().T).logsumexp(-1))
    return (total-target).reshape_as(labels)


@torch.inference_mode()
def capture(d):
    torch.set_num_threads(4)
    verify(d)
    ids = inputs(d)
    print('pinned inputs verified', ids.shape, flush=True)
    with safe_open(d/'model.safetensors', framework='pt', device='cpu') as f:
        embedding = f.get_tensor('model.embed_tokens.weight')
        if not torch.equal(embedding, f.get_tensor('lm_head.weight')):
            raise ValueError('tied embeddings expected')
        h = embedding[ids[:, :-1]].float()
        for i in range(LAYER+1):
            h, z, w = block(f, h, i)
            if i == LAYER:
                break
            h = h + mlp(z, *w)
            if i % 6 == 0:
                print('layer', i, flush=True)
        torch.save(dict(h=h[48:].clone(), z=z, weights=w, ids=ids, files=FILES,
                        layer=LAYER), d/'activation.pt')
        print('ready', flush=True)


if __name__ == '__main__':
    capture(Path(sys.argv[1]))
