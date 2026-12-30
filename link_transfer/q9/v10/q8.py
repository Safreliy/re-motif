"""Q8 based on Q7 ABI v1. Torch + standard library. Open panels only."""
import ctypes
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

BF = torch.bfloat16
MODEL = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
CONFIG = '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'
PILOT = '19636fb7bb9139b1aee5b3bbeb2a452b55b84a23896b9b899b9ac7edcbb2221c'
PANELS = {
    'fit': ('2764bca2e6da286a319a838ebdb31c349b47d535e2041a71ef4af6a7671e8f69',
            '883005cdd15ebeabb982766cb4d9be5a55f12bf5d0a874087286ae22d4b9e043'),
    'select': ('eab22efa46f8a79149278a129fde69454bc64cf480950867f91d33c2172a5cbe',
               'd5fbc2e36026ed67bec249c6c89a81f6f84c09454632df3d7dc11d7d22929f77')
}
HEADER = struct.Struct('<8s28B')
MAGIC = b'Q8QW3v01'
EMB = 'model.embed_tokens.weight'
HEAD = 'lm_head.weight'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify(path, expected):
    require(sha(path) == expected, f'SHA mismatch {path}')
    return path


def key(i, name):
    return f'model.layers.{i}.{name}.weight'


def schema():
    yield EMB, (151936, 1024)
    yield 'model.norm.weight', (1024,)
    for i in range(28):
        for name, shape in (
            ('input_layernorm', (1024,)), ('post_attention_layernorm', (1024,)),
            ('self_attn.q_norm', (128,)), ('self_attn.k_norm', (128,)),
            ('self_attn.q_proj', (2048, 1024)), ('self_attn.k_proj', (1024, 1024)),
            ('self_attn.v_proj', (1024, 1024)), ('self_attn.o_proj', (1024, 2048)),
            ('mlp.down_proj', (1024, 3072)), ('mlp.gate_proj', (3072, 1024)),
            ('mlp.up_proj', (3072, 1024))
        ):
            yield key(i, name), shape


def read_tensor(f, shape, device, dtype=BF):
    t = torch.empty(shape, device='cpu', dtype=dtype)
    size = t.numel() * t.element_size()
    buf = (ctypes.c_ubyte * size).from_address(t.data_ptr())
    require(f.readinto(buf) == size, 'short tensor')
    return t.to(device)


def write_tensor(f, t):
    t = t.contiguous().cpu()
    size = t.numel() * t.element_size()
    buf = (ctypes.c_ubyte * size).from_address(t.data_ptr())
    require(f.write(buf) == size, 'short write')


def safetensors(path, device, shapes):
    require(sys.byteorder == 'little', 'requires LE')
    with open(path, 'rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        require(0 < length < 1 << 24, 'bad safetensors header length')
        h = json.loads(f.read(length))
        h.pop('__metadata__', None)
        require(h.keys() == shapes.keys(), 'wrong tensor set')
        pos, w = 0, {}
        for k in sorted(h, key=lambda k: h[k]['data_offsets'][0]):
            s = shapes[k]
            end = pos + math.prod(s) * 2
            require(h[k] == dict(dtype='BF16', shape=list(s), data_offsets=[pos, end]), k)
            w[k] = read_tensor(f, s, device)
            pos = end
        require(not f.read(1), 'trailing bytes')
    require(torch.equal(w.pop(HEAD).view(torch.int16), w[EMB].view(torch.int16)), 'unequal tied head')
    return w


def windows(tokens, offsets):
    require(offsets[0] == 0 and offsets[-1] == tokens.numel(), 'bad offsets')
    rows = []
    for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
        require(a < b, 'empty document')
        for j in range(a, b - 1, 512):
            rows.append((i, j, min(b - j - 1, 512)))
    x = torch.zeros((len(rows), 512), dtype=torch.long)
    y = torch.full_like(x, -100)
    for r, (_, j, n) in enumerate(rows):
        x[r, :n] = tokens[j:j+n]
        y[r, :n] = tokens[j+1:j+n+1]
    require(int((y != -100).sum()) == len(tokens) - len(offsets) + 1, 'coverage')
    return x, y, torch.tensor([i for i, _, _ in rows])


def panel(root, split):
    require(split in PANELS, 'open splits only')
    a, b = PANELS[split]
    raw = verify(Path(root) / (split+'.i32'), a)
    offsets = verify(Path(root) / (split+'.offsets.json'), b)
    tokens = torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.int32)
    return windows(tokens, json.loads(offsets.read_bytes()))


def norm(x, w):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w


def mlp(x, G, U, D):
    return F.linear(F.silu(F.linear(x, G)) * F.linear(x, U), D)


class Model:
    def __init__(self, root='.', device='cuda', model=None):
        root = Path(root)
        cfg = json.loads(verify(root/'config.json', CONFIG).read_bytes())
        require(cfg['tie_word_embeddings'], 'not tied')
        source = Path(model) if model else root/'model.safetensors'
        require(source.stat().st_size == 1503300328, 'model size')
        w = safetensors(verify(source, MODEL), device,
                        {**dict(schema()), HEAD: (151936, 1024)})
        self._init(root, w, MODEL)

    def _init(self, root, w, digest):
        self.root, self.w, self.model_sha256 = Path(root), w, digest
        self.head = w[EMB]
        self.device = self.head.device
        inv = 1 / (1e6 ** (torch.arange(0, 128, 2, device=self.device).float() / 128))
        theta = torch.outer(torch.arange(512, device=self.device).float(), inv).repeat(1, 2)
        self.cos, self.sin = theta.cos().to(BF), theta.sin().to(BF)

    def weights(self, i):
        return tuple(self.w[key(i, 'mlp.'+p+'_proj')] for p in ('gate','up','down'))

    def attention(self, h, i):
        def w(name):
            return self.w[key(i, 'self_attn.'+name)]
        x = norm(h, self.w[key(i, 'input_layernorm')])
        t = h.size(1)

        def proj(name):
            a = F.linear(x, w(name+'_proj')).view(len(x), t, -1, 128).transpose(1, 2)
            if name == 'v':
                return a
            a = norm(a, w(name+'_norm'))
            l, r = a.chunk(2, -1)
            return a*self.cos[:t] + torch.cat((-r, l), -1)*self.sin[:t]
        q, k, v = map(proj, 'qkv')
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1),
                                           v.repeat_interleave(2, 1), is_causal=True)
        return h + F.linear(a.transpose(1, 2).reshape(len(x), t, -1), w('o_proj'))

    def inputs(self, h, layer=24):
        return norm(self.attention(h, layer), self.w[key(layer, 'post_attention_layernorm')])

    def block(self, h, i, mods=None):
        h = self.attention(h, i)
        x = norm(h, self.w[key(i, 'post_attention_layernorm')])
        fn = mods.get(i, mlp) if mods else mlp
        return h + fn(x, *self.weights(i))

    def forward(self, h, layer=24, mods=None):
        for i in range(layer, 28):
            h = self.block(h, i, mods)
        return norm(h, self.w['model.norm.weight'])

    @torch.no_grad()
    def cache(self, split='fit', layer=24, n=32, start=0, batch=8):
        x, y, doc = panel(self.root, split)
        stop = len(x) if n is None else start+n
        require(0 <= start < stop <= len(x) and 0 <= layer <= 28, 'cache bounds')
        out = torch.empty((stop-start, 512, self.head.shape[1]), dtype=BF, device=self.device)
        for j in range(start, stop, batch):
            h = self.head[x[j:min(j+batch,stop)].to(self.device)]
            for i in range(layer):
                h = self.block(h, i)
            out[j-start:j-start+len(h)] = h
        return out, y[start:stop].to(self.device), doc[start:stop].to(self.device)

    @torch.no_grad()
    def score(self, split='select', mods=None, n=None, batch=8, cache=None, layer=24, start=0):
        if cache is None:
            layer = 0
            cache = self.cache(split, layer, n, start, batch)
        h, y, doc = cache
        _, ref, ids = panel(self.root, split)
        if n is None:
            n = len(h)
        require(len(h) == n > 0 and torch.equal(y.cpu(), ref[start:start+n])
                and torch.equal(doc.cpu(), ids[start:start+n]), 'invalid cache labels')
        require(all(i >= layer for i in (mods or {})), 'skipped modifier')
        sums = []
        for j in range(0, n, batch):
            out = self.forward(h[j:j+batch], layer, mods).flatten(0, 1)
            labels = y[j:j+batch].flatten()
            losses = []
            for a, b in zip(out.split(512), labels.split(512)):
                losses.append(F.cross_entropy(F.linear(a, self.head).float(), b, reduction='none'))
            sums.append(torch.cat(losses).reshape(-1, 512).double().sum(1))
        sums = torch.cat(sums).cpu()
        require(bool(sums.isfinite().all()), 'nonfinite score')
        counts, doc = (y != -100).sum(1).cpu(), doc.cpu()
        articles = [dict(id=int(i), n_tokens=int(counts[doc == i].sum()),
                         nll_sum=float(sums[doc == i].sum())) for i in doc.unique()]
        total = int(counts.sum())
        nll = float(sums.sum()) / total
        a, b = PANELS[split]
        return dict(split=split, start=start, windows=n, full=(start == 0 and n == len(ids)),
                    data_sha256=a, offsets_sha256=b, model_sha256=self.model_sha256,
                    teacher_sha256=MODEL, n_tokens=total, nll_sum=float(sums.sum()),
                    articles=articles, nll=nll, ppl=math.exp(nll))



class Quant:
    def __init__(self, code, offset, scale):
        self.code, self.offset, self.scale = code, offset, scale

    def decode(self, dtype=BF):
        a = self.code.view(*self.offset.shape, 64)
        return (self.offset.float()[..., None] + self.scale.float()[..., None]*a).view_as(self.code).to(dtype)


def quant(w, bits, importance=None):
    """Minmax as in pilot, optionally weighted local affine regression + clipping."""
    z = w.float().reshape(len(w), -1, 64)
    k = (1 << bits)-1
    lo = z.amin(-1, keepdim=True)
    step = ((z.amax(-1, keepdim=True)-lo)/k).clamp_min(1e-8)
    codes = ((z-lo)/step).round().clamp(0,k)
    best = codes, lo.to(BF), step.to(BF)
    if importance is not None:
        wt = importance.float().reshape(1,-1,64)
        wt = wt / wt.sum(-1, keepdim=True).clamp_min(1e-15)
        mean = (wt*z).sum(-1,keepdim=True)

        def loss(c, a, b):
            decoded = (a.float()+b.float()*c).to(BF).float()
            return (wt*(decoded-z).square()).sum(-1,keepdim=True)
        err = loss(*best)
        for shrink in (1., .94, .86):
            b = step*shrink
            a = lo + .5*k*(step-b)
            for _ in range(4):
                c = ((z-a)/b).round().clamp(0,k)
                mu = (wt*c).sum(-1,keepdim=True)
                var = (wt*(c-mu).square()).sum(-1,keepdim=True)
                b = ((wt*(c-mu)*(z-mean)).sum(-1,keepdim=True)/var.clamp_min(1e-9)).clamp_min(1e-8)
                a = mean - b*mu
                trial = c, a.to(BF), b.to(BF)
                e = loss(*trial)
                best = tuple(torch.where(e<err,new,old) for new,old in zip(trial,best))
                err = torch.minimum(e, err)
    c, a, b = best
    return Quant(c.reshape_as(w).byte(), a.squeeze(-1), b.squeeze(-1))


def bitpack(bits):
    group = bits.reshape(-1,8).byte()
    return (group << torch.arange(8,device=bits.device,dtype=torch.uint8)).sum(1).byte()


def bitread(f, shape, device):
    packed = read_tensor(f,(math.prod(shape)//8,1),device,torch.uint8)
    return ((packed >> torch.arange(8,device=device,dtype=torch.uint8)) & 1).reshape(shape)


def write_quant(f, q, mask, bits):
    write_tensor(f, q.offset)
    write_tensor(f, q.scale)
    for high in range(2):
        c = q.code[mask == high]
        for i in range(bits+high):
            if len(c):
                write_tensor(f, bitpack((c >> i) & 1))


def read_quant(f, mask, bits, width):
    shape = len(mask), width//64
    dev = mask.device
    a, b = read_tensor(f,shape,dev), read_tensor(f,shape,dev)
    code = torch.empty((len(mask),width),device=dev,dtype=torch.uint8)
    n = int(mask.sum())
    for high, rows in enumerate((len(mask)-n,n)):
        if rows:
            c = bitread(f,(rows,width),dev)
            for i in range(1,bits+high):
                c |= bitread(f,(rows,width),dev) << i
            code[mask == high] = c
    return Quant(code,a,b)


MODES = ('bf16','base','fixed','sensitive','mixed')


class Pair:
    def __init__(self, mode, mask, gate, up):
        self.mode, self.mask, self.gate, self.up = mode, mask, gate, up
        self.mask_bytes = {'base':0,'fixed':0,'sensitive':1,'mixed':2}[mode]*mask.size(1)//8
        self.extra_bytes = self.mask_bytes + int(mask.sum())*gate.code.size(1)//8

    def weights(self):
        return self.gate.decode(), self.up.decode()

    def write(self, f):
        if self.mask_bytes:
            write_tensor(f, bitpack(self.mask)[:self.mask_bytes])
        write_quant(f, self.gate, self.mask[0], 3)
        write_quant(f, self.up, self.mask[1], 4)

    @classmethod
    def read(cls, f, mode, rows, width, device):
        mask = torch.zeros((2,rows), dtype=torch.bool, device=device)
        if mode == 'fixed':
            mask[0,:rows//2] = True
        if mode in ('sensitive','mixed'):
            count = 1 if mode == 'sensitive' else 2
            mask[:count] = bitread(f,(count,rows),device)
        return cls(mode,mask,read_quant(f,mask[0],3,width),read_quant(f,mask[1],4,width))


class Plan:
    def __init__(self, G,U,D,x,tune):
        x = x.reshape(-1,G.shape[1]).float()
        require(x.size(0)>0 and x.isfinite().all(), 'invalid calibration')
        importance = None
        if tune:
            v = x.square().mean(0)
            importance = v + .01*v.mean()
        self.gs = [quant(G,b,importance) for b in (3,4)]
        self.us = [quant(U,b,importance) for b in (4,5)]
        self.d = D.float()
        self.norm = self.d.square().sum(0)
        self.target = F.silu(x@G.float().T)*(x@U.float().T)
        self.g = [F.silu(x@q.decode().float().T) for q in self.gs]
        self.u = [x@q.decode().float().T for q in self.us]
        self.device = x.device
        self.width = G.size(1)

    def errors(self, mask):
        g = torch.where(mask[0],self.g[1],self.g[0])
        u = torch.where(mask[1],self.u[1],self.u[0])
        return g*u-self.target, g, u

    def optimize(self, count, rounds):
        # Marginal SSE in product space, then exact single-row output gains
        # including cross-channel terms. Only accept swaps improving actual SSE.
        z = self.g[0]*self.u[0]
        base = (z-self.target).square().sum(0)
        gains = torch.stack([(base-(g*u-self.target).square().sum(0))*self.norm
                            for g,u in [(self.g[1],self.u[0]),(self.g[0],self.u[1])]])
        mask = torch.zeros_like(gains,dtype=torch.bool)
        mask.view(-1)[gains.flatten().topk(count).indices] = True
        residual = self.errors(mask)[0]@self.d.T
        loss = residual.square().sum()
        self.trace = [float(loss)]
        for _ in range(rounds):
            _,g,u = self.errors(mask)
            projected = residual@self.d
            gains = []
            for j,delta in enumerate(((self.g[1]-self.g[0])*u,(self.u[1]-self.u[0])*g)):
                linear = 2*(projected*delta).sum(0)
                gains.append(torch.where(mask[j],linear,-linear) - delta.square().sum(0)*self.norm)
            gain = torch.cat(gains)
            m = mask.flatten()
            k = min(256,count,len(m)-count)
            if not k:
                break
            remove, ri = gain.masked_fill(~m,-torch.inf).topk(k)
            add, ai = gain.masked_fill(m,-torch.inf).topk(k)
            k = int(((remove+add)>0).sum())
            accepted = False
            while k:
                trial = m.clone()
                trial[ri[:k]] = False
                trial[ai[:k]] = True
                err = self.errors(trial.view_as(mask))[0]@self.d.T
                new_loss = err.square().sum()
                if new_loss < loss:
                    mask, residual, loss = trial.view_as(mask), err, new_loss
                    self.trace.append(float(loss))
                    accepted = True
                    break
                k //= 2
            if not accepted:
                break
        return mask

    @torch.no_grad()
    def allocate(self,budget=196608,mode='mixed',rounds=8):
        rows = len(self.norm)
        require(mode in MODES[1:] and budget>=0, 'allocation')
        mask = torch.zeros((2,rows),dtype=torch.bool,device=self.device)
        if mode == 'fixed':
            mask[0,:rows//2] = True
        if mode in ('sensitive','mixed'):
            n = 1 if mode == 'sensitive' else 2
            count = min(n*rows, (budget-n*rows//8)//(self.width//8))
            if count <= 0:
                mode = 'base'
            elif n == 1:
                loss = [(g*self.u[0]-self.target).square().sum(0) for g in self.g]
                mask[0,((loss[0]-loss[1])*self.norm).topk(count).indices] = True
            else:
                mask = self.optimize(count,rounds)

        def combine(q,m):
            return Quant(*(torch.where(m[:,None],getattr(q[1],k),getattr(q[0],k))
                           for k in ('code','offset','scale')))
        p = Pair(mode,mask,combine(self.gs,mask[0]),combine(self.us,mask[1]))
        require(p.extra_bytes <= budget, 'cap exceeded')
        return p


@torch.no_grad()
def fit(G,U,D,x,tune=False):
    return Plan(G,U,D,x,tune)
