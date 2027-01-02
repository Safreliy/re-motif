"""Q12 A/B. Derived from Q11 pilot/causal.py (883ed1ee…); no Q11 data."""
import sys
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

D, T, V, BLOCK = 128, 128, 512, 8
WIDTH = dict(private=512, shared=640, dense=196, scalar=512, post=512, postvq=512)
def layout(dim):
    """Single immutable layout within an experiment process."""
    global WIDTH, D, BLOCK
    if dim not in (128,256):
        raise ValueError(dim)
    D = dim
    BLOCK = D//16
    WIDTH = dict(private=D*4,shared=640 if D==128 else 1168,dense=D+68,
                 scalar=D*4,post=D*4,postvq=D*4)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(ids, top):
    lut = np.full(262144, 447, np.int32)
    lut[top] = np.arange(447)
    z = lut[ids]
    mask = z == 447
    a = np.empty((len(ids), 4), np.int32)
    a[:, 0] = z
    a[:, 1:] = 448 + ((ids[:, None] >> np.array([12, 6, 0])) & 63)
    return a[(np.arange(4) == 0) | mask[:, None]]


layout(256)


class Block(nn.Module):
    def __init__(self,drop):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.qkv = nn.Linear(D, 3*D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)

    def forward(self, x, w):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b,t,3,4,d//4).permute(2,0,3,1,4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.proj(y.transpose(1,2).reshape(b,t,d)))
        return x + self.drop(F.linear(F.gelu(F.linear(self.n2(x), w[0])), w[1].T))


class Net(nn.Module):
    def __init__(self, depth,drop=0.):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(T,D)*.015)
        self.blocks = nn.ModuleList(Block(drop) for _ in range(depth))
        self.norm = nn.LayerNorm(D)
        nn.init.normal_(self.emb.weight, std=.025)

    def forward(self, x, w):
        y = self.drop(self.emb(x) + self.pos[:x.shape[1]])
        for block, pair in zip(self.blocks, w.unbind()):
            y = block(y, pair)
        return F.linear(self.norm(y), self.emb.weight)


def initial(depth, width):
    w = torch.randn(depth,2,width,D)
    w[:,0] *= D**-.5
    w[:,1] *= (depth*width)**-.5
    return w


class Bank(nn.Module):
    def __init__(self, kind, depth, source=None, grid=True, rms=False):
        super().__init__()
        self.kind = kind
        width = WIDTH[kind]
        self.shape = (depth,2,width,D)
        g = depth*2*width//4
        self.g = g
        if kind in ('dense','post','postvq','scalar'):
            self.w = nn.Parameter(initial(depth,width) if source is None else source.detach())
            if kind == 'scalar':
                self.step = nn.Parameter(self.w.detach().reshape(-1,BLOCK).abs().amax(1,True)/7)
                self.bias = nn.Parameter(self.w.new_zeros(g*4,1))
        else:
            h = 4 if kind == 'shared' else 1
            self.maps = nn.Parameter(torch.eye(2).repeat(g,1,1))
            self.rms = rms
            if grid:
                # High/low base-4 digits of a pair select independent learned 2D vectors.
                self.coord = nn.Parameter(initial(depth,width) if source is None else source.detach())
                std = self.coord.detach().view(g//h,-1).square().mean(-1).sqrt()/2.5
                self.register_buffer('unit',std.repeat_interleave(h).view(g,1,1))
                i = torch.arange(16,device=std.device)
                points = torch.stack((i%4,i//4),1)-1.5
                book = torch.stack((4*points,points),0)
                self.book = nn.Parameter(book.repeat(len(std),1,1,1) if rms else std[:,None,None,None]*book)
            else:
                std = torch.tensor([D**-.5, (depth*width)**-.5]).repeat(depth).repeat_interleave(width//4//h)
                self.book = nn.Parameter(torch.randn(g//h,2,16,2)*std[:,None,None,None]*.72)
                self.addr = nn.Parameter(torch.randn(g,2,2*D,16)*.03)
            if h == 4:
                self.delta = nn.Parameter(torch.zeros(g,4,2))

    def forward(self, temp=.05, export=False):
        half = lambda x: x.half().float() if export else x
        if self.kind in ('dense','post','postvq'):
            return half(self.w)
        if self.kind == 'scalar':
            s = half(self.step.abs().clamp_min(1.e-6))
            b = half(self.bias)
            x = (self.w.view(-1,D)-b).view(-1,BLOCK)/s
            q = x.clamp(-8,7)
            code = q.round()
            if export:
                return (code+8).byte(), s, b
            return (((code+(q-q.detach()))*s).view(-1,D)+b).view(self.shape)
        if hasattr(self,'coord'):
            xy = self.coord.view(self.g,2*D,2)
            unit = self.unit
            maps = self.maps
            if self.rms:
                # Per-tile scale is folded into the paid local 2x2 map.
                unit = xy.detach().square().mean((1,2),keepdim=True).clamp_min_(1.e-12).sqrt_()/2.5
                maps = self.maps * unit
            quant = ((xy.detach()/unit)+8).clamp_(0,15).long()
            x,y = quant.unbind(2)
            i = (x>>2) + (y&12)
            j = (x&3) + ((y&3)<<2)
            if export:
                ids = torch.stack((i,j),1)
                return ids.byte(),half(self.book),half(maps),half(getattr(self,'delta',torch.empty(0)))
            g = torch.arange(self.g,device=x.device)[:,None]
            k = g//4 if self.kind=='shared' else g
            a,b = self.book[k,0,i], self.book[k,1,j]
            if self.kind=='shared':
                b = b+self.delta[g,j%4]
            # Identity STE for address coordinates, exact gradients for book and map.
            ste = xy-xy.detach()
            if self.rms:
                ste = ste/unit
            return torch.bmm(a+b+ste,maps).view(self.shape)
        ids = self.addr.argmax(-1)
        if export:
            return ids.byte(), half(self.book), half(self.maps), half(getattr(self,'delta',torch.empty(0)))
        p = (self.addr/temp).softmax(-1)
        z = torch.zeros_like(p).scatter_(-1,ids.unsqueeze(-1),1.) + (p-p.detach())
        table = self.book
        if self.kind == 'shared':
            table = table.repeat_interleave(4,0)
            table = torch.stack((table[:,0], table[:,1]+self.delta.repeat(1,4,1)),1)
        a = torch.bmm(z.flatten(0,1), table.flatten(0,1)).view(self.g,2,2*D,2)
        return torch.bmm(a.sum(1),self.maps).view(self.shape)


def unpack(kind, shape, parts):
    if kind == 'dense':
        return parts[0].view(shape)
    if kind == 'scalar':
        ids, s, b = parts
        return (((ids.float()-8)*s).view(-1,D)+b).view(shape)
    ids, book, maps, delta = parts
    i, j = ids.long().unbind(1)
    g = torch.arange(len(i),device=i.device)[:,None]
    k = g//(4 if kind=='shared' else 1)
    a, b = book[k,0,i], book[k,1,j]
    if kind == 'shared':
        b = b + delta[g,j%4]
    # Fixed operation order independent of GEMM backend and alignment.
    vals = a+b
    return (vals[:,:,:1]*maps[:,0:1,:]+vals[:,:,1:]*maps[:,1:2,:]).view(shape)


def export(net, bank, top):
    buf, ledger = io.BytesIO(), {}
    def write(name, raw):
        ledger[name] = buf.write(raw)
    def fp(name, t):
        write(name,t.detach().half().cpu().numpy().astype('<f2').tobytes())
    kind = bank.kind
    write('header',bytes([3 if D==128 else 4,len(net.blocks),list(WIDTH).index(kind)]))
    write('tokenizer',top.tobytes())
    for n, p in net.state_dict().items():
        fp(n,p)
    out = bank(export=True)
    if kind == 'dense':
        fp('ffn',out)
        w = out
    else:
        ids = out[0]
        if kind == 'scalar':
            a,b = ids.reshape(-1,2).unbind(1)
            names = ['scale','offset']
        else:
            a,b = ids.unbind(1)
            names = ['book','maps','specialization']
        write('indices',(a+16*b).cpu().numpy().tobytes())
        for n,p in zip(names,out[1:]):
            fp(n,p)
        w = unpack(kind,bank.shape,out)
    return buf.getvalue(), ledger, w


def reload(raw, device, audit=None):
    buf = io.BytesIO(raw)
    version, depth, idx = buf.read(3)
    if (version,depth,idx) not in ((4,6,0),(4,6,3)):
        raise ValueError("Invalid Q12 base")
    kind = list(WIDTH)[idx]
    width = WIDTH[kind]
    shape = (depth,2,width,D)
    g = depth*2*width//4
    top = np.frombuffer(buf.read(447*4),'<i4')
    def read(*dims):
        n = math.prod(dims)
        x = np.frombuffer(buf.read(n*2),'<f2').reshape(dims).astype('<f4')
        return torch.from_numpy(x).to(device)
    net = Net(depth).to(device)
    net.load_state_dict({n:read(*p.shape) for n,p in net.state_dict().items()})
    if kind == 'dense':
        parts = (read(*shape),)
    else:
        a = torch.tensor(np.frombuffer(buf.read(g*2*D),'u1'),device=device)
        if kind == 'scalar':
            ids = torch.stack((a%16,a//16),1).reshape(-1,BLOCK)
            parts = (ids,read(g*64,1),read(g*4,1))
        else:
            ids = torch.stack((a%16,a//16),1).view(g,2*D,2).transpose(1,2)
            shared = kind == 'shared'
            parts = (ids,read(g//(4 if shared else 1),2,16,2),read(g,2,2),read(g if shared else 0,4,2))
    if buf.read():
        raise ValueError("Trailing bytes")
    if audit is not None:
        audit.extend(parts)
    return top,net,unpack(kind,shape,parts)


@torch.no_grad()
def evaluate(net,w,panel,info):
    losses = []
    for q in panel.split(64):
        logits = net(q[:,:-1].clamp_min(0),w)
        losses.append(F.cross_entropy(logits.flatten(0,1),q[:,1:].reshape(-1),reduction='none').view(-1,T))
    loss = torch.cat(losses).cpu().numpy()
    docs, pos = [], 0
    for i,n,y,c,skip in info:
        docs.append([i,y,c,float(loss[pos:pos+n].reshape(-1)[skip:].sum(dtype=np.float64))])
        pos += n
    assert pos == len(loss)
    return docs


class FrozenBank(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.shape = (6, 2, 1024, D)
        self.register_buffer('ids', parts[0].long().contiguous())
        self.kind = 'private' if len(parts) == 4 else 'scalar'
        names = ('book','maps') if self.kind == 'private' else ('step','bias')
        for name, value in zip(names, parts[1:]):
            self.register_buffer(name, value)

    def decode(self, ids):
        if self.kind == 'scalar':
            return unpack(self.kind, self.shape, (ids, self.step, self.bias))
        return unpack(self.kind, self.shape, (ids, self.book, self.maps, None))

    def forward(self):
        return self.decode(self.ids)


def load_base(path, device):
    parts = []
    top, net, w = reload(Path(path).read_bytes(), device, parts)
    bank = FrozenBank(parts)
    if not torch.equal(bank(), w):
        raise ValueError('decode mismatch')
    return net.eval().requires_grad_(False), bank.eval(), top.copy()


def panel(docs, top, device):
    panels, info = [], []
    for i, a in docs:
        if len(a) < 2:
            raise ValueError('empty target')
        z = encode(a, top)
        skip = 0 if z[0] < 447 else 3
        n = math.ceil((len(z)-1)/T)
        b = np.full(n*T+1, -100, np.int32)
        b[:len(z)] = z
        panels.append(np.lib.stride_tricks.sliding_window_view(b, T+1)[::T])
        info.append((i, n, len(a)-1, len(z)-1-skip, skip))
    return torch.tensor(np.concatenate(panels), dtype=torch.long, device=device), info

INDEX = 'b5eced0a9bb22b409ea573028aa0909d73d05c0b0177e710bbe317416481c885'
CONFIG = '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'


def documents(root, split):
    index = (root/'index.json').read_bytes()
    if sha(index) != INDEX or sha((root/'config.json').read_bytes()) != CONFIG:
        raise ValueError('WT pin')
    meta = json.loads(index)['split'][split]
    raw = (root/(split+'.i32')).read_bytes()
    offsets = (root/(split+'.offsets.json')).read_bytes()
    if sha(raw) != meta['data_sha256'] or sha(offsets) != meta['offsets_sha256']:
        raise ValueError(split)
    off = json.loads(offsets)
    for doc, l, r in zip(meta['docs'], off[:-1], off[1:], strict=True):
        a = np.frombuffer(raw, '<i4', r-l, 4*l)
        if sha(a) != doc['token_sha'] or len(a) != doc['tokens']:
            raise ValueError('doc')
        yield doc['id'], a


def dataset(root, device):
    fit = list(documents(root, 'fit'))
    flat = np.concatenate([a for _, a in fit])
    freq = np.bincount(flat)
    top = np.argsort(-freq, kind='stable')[:447].astype('<i4')
    blocks, owners, counts = [], [], []
    for doc, a in fit:
        z = encode(a, top)
        n = (len(z)-1)//T
        blocks.append(np.lib.stride_tricks.sliding_window_view(z, T+1)[::T][:n])
        owners.append(np.full(n,doc))
        # Charge each raw target at its first symbol. A rare code can straddle windows.
        counts.append((z[1:1+n*T] < 448).reshape(n,T).sum(1))
    pool = torch.tensor(np.concatenate(blocks), dtype=torch.long, device=device)
    dev = panel(documents(root,'dev'), top, device)
    meta = dict(index_sha256=INDEX, fit_docs=len(fit), fit_tokens=len(flat),
                vocab_sha256=sha(top), pool_windows=len(pool), pool_raw_targets=int(np.concatenate(counts).sum()))
    return top, pool, dev, meta, np.concatenate(owners), np.concatenate(counts)


def optimizer(net, bank, gpu):
    groups = [dict(params=list(net.parameters()), mult=1., weight_decay=.05)]
    for name, p in bank.named_parameters():
        if p.requires_grad:
            mult = dict(maps=2., book=.125, step=.125, bias=.125).get(name,1.)
            groups.append(dict(params=[p], mult=mult, weight_decay=.05 if name in ('coord','w') else 0.))
    return torch.optim.AdamW(groups,lr=.002,betas=(.9,.98),fused=gpu)


def state_bytes(adam):
    return sum(x.numel()*x.element_size() for state in adam.state.values()
               for x in state.values() if torch.is_tensor(x))


def transition(arm, net, bank, adam, device):
    before = state_bytes(adam)
    if arm in ('L','LK'):
        bank = Bank('private',6,bank.w).to(device)
    if arm in ('L','LK','ER'):
        fresh = optimizer(net,bank,device.type=='cuda')
        if arm == 'LK':
            for p in net.parameters():
                fresh.state[p] = adam.state[p]
        adam = fresh
    return bank,adam,dict(before_bytes=before,after_bytes=state_bytes(adam),
                          kept_states=len(adam.state))


@torch.no_grad()
def checkpoint(net, bank, top, dev, codec):
    # Codec construction consumes CPU RNG in Net. Preserve dropout streams.
    with torch.random.fork_rng(devices=[]):
        raw, ledger, w = codec.export(net, bank, top)
        v, model, restored = codec.reload(raw, w.device)
        if (sum(ledger.values()) != len(raw) or not np.array_equal(v,top)
                or not torch.equal(w,restored) or not torch.isfinite(w).all()
                or any(not torch.equal(p.half().float(),q) for p,q in
                       zip(net.parameters(),model.parameters(),strict=True))):
            raise ValueError('binary roundtrip')
        docs = evaluate(model.eval(),restored,*dev)
        targets = sum(d[1] for d in docs)
        nll = sum(d[3] for d in docs)/targets
        return raw, dict(dev_nll=nll,dev_ppl=math.exp(nll),dev_targets=targets,
                         dev_docs=[[row[1],row[3]] for row in docs],
                         bytes=len(raw),sha256=sha(raw),ledger=ledger)


def usage_summary(seen, owners, counts):
    active = seen > 0
    return dict(unique_docs=len(np.unique(owners[active])),unique_windows=int(active.sum()),
                unique_raw_targets=int(counts[active].sum()),raw_targets=int(seen@counts),
                min_visits=int(seen.min()),max_visits=int(seen.max()),windows=int(seen.sum()),
                positions=int(seen.sum())*T)


def train(cfg, data, factory, codec):
    top, pool, dev, meta, owners, counts = data
    device = pool.device
    gpu = device.type=='cuda'

    def now():
        if gpu:
            torch.cuda.synchronize()
        return clock()

    torch.manual_seed(cfg.seed)
    rng = np.random.Generator(np.random.PCG64(cfg.seed))
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    arm = cfg.arm
    t0 = now()
    net = Net(6,.15).to(device)
    if arm.startswith('D_'):
        bank = factory(arm)
    else:
        kind = dict(L='postvq',LK='postvq',S='scalar',E='private',ER='private')[arm]
        bank = Bank(kind,6)
    bank = bank.to(device)
    adam = optimizer(net,bank,gpu)
    setup = now()-t0
    digest = hashlib.sha256()
    order = np.empty(0,np.int64)
    seen = np.zeros(len(pool),np.int64)
    step = 0
    costs, probes, logs = {}, [], []
    saved = {}
    start = now()
    paid = 0.
    frac = 0.
    loss_sum = torch.zeros((),device=device)
    last = 0
    for mark in (.25,.5,.75,.875,1.):
        while frac < mark:
            if len(order) < cfg.batch:
                order = np.concatenate((order,rng.permutation(len(pool))))
            idx,order = order[:cfg.batch],order[cfg.batch:]
            np.add.at(seen,idx,1)
            digest.update(idx.astype('<i8').tobytes())
            z = pool[torch.as_tensor(idx,device=device)]
            lr = .002*min((frac+.005)/.08,1)*(.55+.45*math.cos(math.pi*frac))
            for group in adam.param_groups:
                group['lr'] = lr*group['mult']
            adam.zero_grad(set_to_none=True)
            w = bank()
            with torch.autocast(device_type=device.type,enabled=gpu,dtype=torch.bfloat16):
                logits = net(z[:,:-1],w)
                loss = F.cross_entropy(logits.flatten(0,1),z[:,1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*net.parameters(),*bank.parameters()],1.)
            adam.step()
            loss_sum += loss.detach()
            step += 1
            del logits,loss,w
            frac = (paid+now()-start)/cfg.seconds if cfg.seconds else step/cfg.steps
        paid += now()-start
        if last == step:
            raise ValueError('time budget too short')
        logs.append(dict(mark=mark,step=step,train_s=paid,last_lr=lr,
                         train_nll_code=loss_sum.item()/(step-last),
                         order_sha256=digest.hexdigest(),adam_bytes=state_bytes(adam)))
        last = step
        loss_sum.zero_()
        print(arm,step,paid,flush=True)
        if mark == .75:
            tc = now()
            bank,adam,reset = transition(arm,net,bank,adam,device)
            costs['transition_s'] = now()-tc
            paid += costs['transition_s']
            if cfg.seconds:
                frac = paid/cfg.seconds
        if mark in (.875,1.):
            tc = now()
            raw, info = checkpoint(net,bank,top,dev,codec)
            tag = 'short' if mark < 1 else 'terminal'
            saved[tag] = raw
            probes.append(dict(tag=tag,step=step,checkpoint_s=now()-tc,**info))
        start = now()
    best = min(probes,key=lambda row:row['dev_nll'])
    saved['dev'] = saved[best['tag']]
    if hasattr(bank,'ablation_metrics'):
        costs['ablation'] = bank.ablation_metrics()
    use = usage_summary(seen,owners,counts)
    return saved, dict(arm=arm,seed=cfg.seed,batch=cfg.batch,steps=step,seconds=cfg.seconds,
                       data=meta,usage=use,setup_s=setup,train_s=paid,
                       positions_s=use['positions']/paid,raw_targets_s=use['raw_targets']/paid,
                       phases=logs,reset=reset,checkpoints=probes,selected=best['tag'],
                       peak_allocated=torch.cuda.max_memory_allocated() if gpu else None,
                       peak_reserved=torch.cuda.max_memory_reserved() if gpu else None,**costs)


def main(factory=None, codec=None):
    import time
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--wt',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cpu',action='store_true')
    keep = parser.add_mutually_exclusive_group()
    keep.add_argument('--terminal-only',action='store_true')
    keep.add_argument('--metrics-only',action='store_true')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--steps',type=int)
    group.add_argument('--seconds',type=float)
    cfg = parser.parse_args()
    if cfg.steps is not None and (cfg.steps < 8 or cfg.steps%8):
        parser.error('steps must be a positive multiple of eight')
    if cfg.seconds is not None and not 0 < cfg.seconds <= 86400:
        parser.error('invalid budget')
    if not cfg.cpu and cfg.batch != 128:
        parser.error('batch=128 required')
    out = cfg.out
    paths = {tag:out.with_suffix(suffix) for tag,suffix in
             [('terminal','.bin'),('short','.short.bin'),('dev','.dev.bin')]}
    if out.suffix != '.json' or any(p.exists() for p in [out,*paths.values()]):
        raise ValueError('invalid or reused output')
    start = clock()
    receipt = dict(start_ns=time.time_ns(),argv=sys.argv[1:],source_sha256=sha(Path(__file__).read_bytes()),
                   torch=torch.__version__,numpy=np.__version__,python=sys.version,device='cpu' if cfg.cpu else 'cuda')
    with out.with_suffix('.events').open('x',encoding='utf8') as events:
        def record(row):
            print(json.dumps(row,allow_nan=False),file=events,flush=True)
            os.fsync(events.fileno())
        record(receipt)
        try:
            torch.set_num_threads(2)
            data = dataset(cfg.wt,receipt['device'])
            if cfg.cpu:
                # CLI smoke only. Keep entire documents.
                test, info = data[2]
                data = (*data[:2],(test[:info[0][1]],info[:1]),*data[3:])
            else:
                receipt['gpu'] = torch.cuda.get_device_name()
                torch.cuda.synchronize()
            receipt['load_s'] = clock()-start
            saved,result = train(cfg,data,factory,codec or sys.modules[__name__])
            result.update(receipt)
            result['outputs'] = {}
            tc = clock()
            for tag,path in paths.items():
                if cfg.metrics_only or (cfg.terminal_only and tag != 'terminal'):
                    continue
                if tag == 'dev':
                    try:
                        os.link(paths[result['selected']],path)
                    except OSError:
                        with path.open('xb') as f:
                            f.write(saved[tag])
                else:
                    with path.open('xb') as f:
                        f.write(saved[tag])
                if path.read_bytes()!=saved[tag]:
                    raise ValueError('disk verification')
                result['outputs'][tag] = dict(name=path.name,bytes=path.stat().st_size,sha256=sha(saved[tag]))
            result.update(save_s=clock()-tc,wall_s=clock()-start,end_ns=time.time_ns())
            payload = json.dumps(result,allow_nan=False).encode()
            record(result)
            with out.open('xb') as f:
                f.write(payload)
            record(dict(exit=0,time_ns=time.time_ns(),sha256=sha(payload)))
        except BaseException as err:
            record(dict(exit=1,time_ns=time.time_ns(),error=type(err).__name__))
            raise


if __name__ == '__main__':
    main()
