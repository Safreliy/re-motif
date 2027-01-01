"""H3. No teacher, no model imports, no access to validation or confirmation."""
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
FIT = "2764bca2e6da286a319a838ebdb31c349b47d535e2041a71ef4af6a7671e8f69"
OFF = "883005cdd15ebeabb982766cb4d9be5a55f12bf5d0a874087286ae22d4b9e043"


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


def data(root, device):
    raw, off = [(Path(root)/f).read_bytes() for f in ('fit.i32', 'fit.offsets.json')]
    assert sha(raw) == FIT and sha(off) == OFF
    off = json.loads(off)
    train, dev = {}, {}
    for i, (l, r) in enumerate(zip(off, off[1:])):
        if i % 11 in (5, 7):
            continue
        a = np.frombuffer(raw, '<i4', r-l, 4*l)
        assert a.min() >= 0 and a.max() < 262144
        (dev if i % 11 == 6 else train)[i] = a
    flat = np.concatenate(list(train.values()))
    freq = np.bincount(flat)
    top = np.argsort(-freq, kind='stable')[:447].astype('<i4')
    blocks = []
    for a in train.values():
        z = encode(a, top)
        n = (len(z)-1)//T
        blocks.append(np.lib.stride_tricks.sliding_window_view(z, T+1)[::T][:n])
    pool = torch.tensor(np.concatenate(blocks), dtype=torch.long, device=device)
    panels, info = [], []
    for i, a in dev.items():
        z = encode(a, top)
        # Entire first source token forms the prefix. Score all remaining codes.
        skip = 0 if z[0] < 447 else 3
        n = math.ceil((len(z)-1)/T)
        b = np.full(n*T+1, -100, np.int32)
        b[:len(z)] = z
        panels.append(np.lib.stride_tricks.sliding_window_view(b, T+1)[::T])
        info.append((i, n, len(a)-1, len(z)-1-skip, skip))
    meta = dict(train_docs=len(train), train_tokens=len(flat), pool=len(pool),
                coverage=float(freq[top].sum()/len(flat)), vocab_sha=sha(top.tobytes()))
    return top, pool, torch.tensor(np.concatenate(panels), dtype=torch.long, device=device), info, meta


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
        y = self.drop(self.emb(x) + self.pos)
        for block, pair in zip(self.blocks, w.unbind()):
            y = block(y, pair)
        return F.linear(self.norm(y), self.emb.weight)


def initial(depth, width):
    w = torch.randn(depth,2,width,D)
    w[:,0] *= D**-.5
    w[:,1] *= (depth*width)**-.5
    return w


class Bank(nn.Module):
    def __init__(self, kind, depth, source=None, grid=False, rms=False):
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


@torch.no_grad()
def assign(w, depth):
    """Fit two residual dictionaries, initialization and all Lloyd steps charged."""
    model = Bank('private',depth).to(w.device)
    residual = w.view(-1,2*D,2)
    for stage in range(2):
        centers = residual[:,::D//8].contiguous()
        for _ in range(6):
            dist = centers.square().sum(2)[:,None,:]-2*torch.bmm(residual,centers.transpose(1,2))
            ids = dist.argmin(2,keepdim=True)
            mask = torch.zeros_like(dist).scatter_(2,ids,1)
            count = mask.sum(1)[:,:,None]
            centers = torch.where(count>0,torch.bmm(mask.transpose(1,2),residual)/count.clamp_min(1),centers)
        model.book[:,stage].copy_(centers)
        model.addr[:,stage].zero_().scatter_(2,ids,.01)
        residual = residual-torch.bmm(mask,centers)
    return model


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
    assert version == (3 if D==128 else 4)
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
    assert not buf.read()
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


def usage(bank, start):
    if bank.kind == 'dense':
        return {}
    ids = bank(export=True)[0].long()
    if bank.kind == 'scalar':
        ids = ids.reshape(bank.g,1,-1)
    hist = torch.zeros((*ids.shape[:2],16),device=ids.device)
    hist.scatter_add_(2,ids,torch.ones_like(ids,dtype=torch.float))
    p = hist/ids.size(-1)
    return dict(global_hist=hist.sum(0).long().tolist(),
                changed_frac=(ids!=start).float().mean((0,2)).tolist(),
                mean_active=(hist>0).float().sum(-1).mean(0).tolist(),
                mean_bits=(-(p*p.clamp_min(1e-15).log2()).sum(-1)).mean(0).tolist())


@torch.no_grad()
def init_ids(bank):
    if bank.kind in ('dense','post','postvq'):
        return None
    return bank(export=True)[0].reshape(bank.g,-1,2*D if bank.kind != 'scalar' else 4*D)


def train(cfg, arm, dataset, capture=None):
    top,pool,panel,info,_ = dataset
    gpu = pool.is_cuda
    device = pool.device
    def now():
        if gpu:
            torch.cuda.synchronize()
        return clock()
    torch.manual_seed(cfg.seed)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t0 = now()
    rng = np.random.default_rng(cfg.seed)
    net = Net(cfg.depth,cfg.drop).to(device)
    bank = Bank(arm,cfg.depth,grid=cfg.grid,rms=cfg.rms).to(device)
    def opt(b):
        groups = [dict(params=net.parameters(),mult=1.,weight_decay=.05)]
        for k,v in b.named_parameters():
            mult = dict(addr=cfg.addr, maps=2., step=cfg.scale, bias=cfg.scale).get(k,1.)
            if cfg.grid:
                mult = dict(coord=cfg.addr,book=cfg.scale,delta=cfg.scale).get(k,mult)
            groups.append(dict(params=[v],mult=mult,weight_decay=.05 if k in ('w','coord') else 0.))
        return torch.optim.AdamW(groups,lr=cfg.lr,betas=(.9,.98),fused=gpu)
    adam = opt(bank)
    before = init_ids(bank)
    order = np.empty(0,np.int64)
    trace, cost, step = [], 0., 0
    frac = 0.
    history = []
    probe_times = iter((.125,.25,.5,.75,2.))
    probe_at = next(probe_times)
    sample = panel[:32]
    loss_sum = pool.new_zeros((),dtype=torch.float)
    recent = 0
    prefix = hashlib.sha256()
    dense_steps = 0
    while frac < 1:
        if bank.kind in ('post','postvq') and frac >= cfg.convert:
            tc = now()
            dense_steps = step
            if arm == 'post':
                bank = Bank('scalar',cfg.depth,bank.w)
            else:
                if cfg.grid:
                    bank = Bank('private',cfg.depth,bank.w,grid=True,rms=cfg.rms).to(device)
                else:
                    bank = assign(bank.w,cfg.depth)
            before = init_ids(bank)
            adam = opt(bank)
            cost = now()-tc
        if len(order) < cfg.batch:
            order = np.concatenate((order,rng.permutation(len(pool))))
        idx,order = order[:cfg.batch],order[cfg.batch:]
        prefix.update(idx.astype('<i8').tobytes())
        z = pool[torch.as_tensor(idx,device=device)]
        lr = cfg.lr*min((frac+.005)/.08,1)*(.55+.45*math.cos(math.pi*frac))
        for group in adam.param_groups:
            group['lr'] = lr*group['mult']
        adam.zero_grad(set_to_none=True)
        w = bank(.06-.045*frac)
        with torch.autocast(device_type=device.type,enabled=gpu,dtype=torch.bfloat16):
            logits = net(z[:,:-1],w)
            loss = F.cross_entropy(logits.flatten(0,1),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*net.parameters(),*bank.parameters()],1.)
        adam.step()
        step += 1
        recent += 1
        loss_sum += loss.detach()
        if step <= 2 or step%4 == 0 or step == cfg.steps or (not cfg.seconds and step == math.ceil(cfg.convert*cfg.steps)):
            elapsed = now()-t0
            frac = elapsed/cfg.seconds if cfg.seconds else step/cfg.steps
            if frac >= probe_at and frac < .99:
                with torch.no_grad():
                    net.eval()
                    y = net(sample[:,:-1].clamp_min(0),bank())
                    dev = F.cross_entropy(y.flatten(0,1),sample[:,1:].flatten())
                    net.train()
                    history.append([step,elapsed,float(dev),bank.kind])
                    probe_at = next(probe_times)
            if len(trace) <= frac*20 or frac >= 1 or step == 1:
                trace.append([step,elapsed,float(loss_sum)/recent,lr,bank.kind])
                recent = 0
                loss_sum.zero_()
    train_s = now()-t0
    assert bank.kind not in ('post','postvq')
    with torch.no_grad():
        blob,ledger,ref = export(net,bank,top)
        te = now()
        audit = []
        top2,student,w2 = reload(blob,device,audit)
        tl = now()
        def diff(a,b):
            assert a.numel()==b.numel()
            if not a.numel():
                return [0,0.,0]
            a,b = a.cpu().contiguous(), b.cpu().contiguous()
            return [int((a.view(torch.uint8)!=b.view(torch.uint8)).sum()),
                    float((a.float()-b.float()).abs().max()) if a.numel() else 0.,
                    int((~torch.isfinite(b)).sum())]
        src = bank(export=True)
        src = (src,) if bank.kind=='dense' else src
        print('verify',arm,'top_max',np.abs(top-top2).max(),'w_bytes_max_bad',diff(ref,w2),
              'parts',[diff(a,b) for a,b in zip(src,audit)],flush=True)
        assert np.array_equal(top,top2) and diff(ref,w2)==[0,0.,0],arm
        assert all(diff(a,b)==[0,0.,0] for a,b in zip(src,audit)),arm
        assert all(diff(p.half().float(),q)==[0,0.,0] for p,q in zip(net.parameters(),student.parameters())),arm
        docs = evaluate(student,w2,panel,info)
        end = now()
        hist = usage(bank,before)
        decoded_bytes = (w2.numel()+sum(p.numel() for p in student.parameters()))*4
        params = sum(p.numel() for p in [*net.parameters(),*bank.parameters()])
        nll = sum(d[3] for d in docs)/sum(d[1] for d in docs)
        if capture is not None:
            capture.append(blob)
        return dict(arm=arm,train_s=train_s,convert_s=cost,export_s=te-t0-train_s,
                    load_s=tl-te,eval_s=end-tl,total_s=end-t0,steps=step,labels=step*cfg.batch*T,
                    trace=trace,history=history,dense_steps=dense_steps,
                    order_sha=prefix.hexdigest(),decoded_bytes=decoded_bytes,
                    opt_state_bytes=sum(v.numel()*v.element_size() for state in adam.state.values()
                                        for v in state.values() if isinstance(v,torch.Tensor)),ledger=ledger,bytes=len(blob),sha=sha(blob),hist=hist,
                    peak_alloc=torch.cuda.max_memory_allocated() if gpu else None,
                    params=params,hard_equal=True,nll=nll,ppl=math.exp(nll),docs=docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root',default='.')
    ap.add_argument('--out',required=True)
    ap.add_argument('--seed',type=int,default=31001)
    ap.add_argument('--depth',type=int,default=4)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--steps',type=int,default=12)
    ap.add_argument('--seconds',type=float,default=0)
    ap.add_argument('--lr',type=float,default=.002)
    ap.add_argument('--addr',type=float,default=2.)
    ap.add_argument('--arms',default=','.join(WIDTH))
    ap.add_argument('--scale',type=float,default=.25)
    ap.add_argument('--convert',type=float,default=.6)
    ap.add_argument('--dim',type=int,choices=(128,256),default=128)
    ap.add_argument('--drop',type=float,default=0.)
    ap.add_argument('--rms',action='store_true')
    ap.add_argument('--grid',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    cfg = ap.parse_args()
    if cfg.rms and not cfg.grid:
        ap.error('--rms requires --grid')
    layout(cfg.dim)
    if Path(cfg.out).exists():
        raise FileExistsError(cfg.out)
    torch.set_num_threads(2)
    start = clock()
    dataset = data(cfg.root,'cpu' if cfg.cpu else 'cuda')
    # Pay one common warm-up per job. It never updates candidate parameters.
    dev = dataset[1].device
    x = nn.Parameter(torch.zeros(8,device=dev))
    x.sum().backward()
    torch.optim.AdamW([x],fused=not cfg.cpu).step()
    if not cfg.cpu:
        with torch.no_grad(), torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            net = Net(cfg.depth).to(dev)
            bank = Bank('private',cfg.depth,grid=cfg.grid,rms=cfg.rms).to(dev)
            net(dataset[1][:cfg.batch,:-1],bank())
        torch.cuda.synchronize()
        del net,bank
    r = dict(cfg=vars(cfg),source=sha(Path(__file__).read_bytes()),data=dataset[-1],
             setup_s=clock()-start,torch=torch.__version__,runs=[])
    for arm in cfg.arms.split(','):
        result = train(cfg,arm,dataset)
        r['runs'].append(result)
        print(arm,result['steps'],result['train_s'],result['nll'],result['bytes'],flush=True)
    r['elapsed_s'] = clock()-start
    payload = json.dumps(r,allow_nan=False)
    with open(cfg.out,'x') as f:
        f.write(payload)


if __name__ == '__main__':
    main()
