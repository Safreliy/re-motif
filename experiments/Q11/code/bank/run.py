"""Q11 B. Only fit dev. Run via cache_bootstrap.py bank1/run.py --job ID."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter as clock, time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pilot'))
import causal as m

SOURCE = '883ed1ee7661f39b1b4a88e13eaa370e77206d79de262e5192fa2fc05b49b05e'
assert m.sha(Path(m.__file__).read_bytes()) == SOURCE
SEEDS = [32201, 32207, 32213, 32219]
ARMS = ['private', 'random', 'live', 'frozen', 'clone']
JOBS = {'q11-b-smoke': (32200, ARMS, 0, 32)}
for i, seed in enumerate(SEEDS):
    for k in range(5):
        arm = ARMS[(k + 2*i) % 5]
        JOBS[f'q11-b-{seed}-{arm}'] = (seed, [arm], 600, 0)


def bits(x):
    return np.packbits(x.detach().cpu().numpy().reshape(-1), bitorder='little').tobytes()


class Routed(m.Bank):
    """Independent routes for each of two 16x2 tables of each odd group."""
    def __init__(self, arm, depth, seed):
        super().__init__('private', depth, grid=True)
        self.arm = arm
        self.adapt = arm in ('live', 'clone')
        self.started = False
        self.events = []
        shape = (self.g//2, 2)
        self.register_buffer('route', torch.zeros(shape, dtype=torch.bool))
        self.register_buffer('eligible', torch.zeros_like(self.route))
        self.register_buffer('conflict', torch.zeros_like(self.route))
        self.register_buffer('score', torch.zeros(shape))
        self.register_buffer('cost', torch.zeros(shape))
        self.register_buffer('shuffle', torch.rand(shape, generator=torch.Generator().manual_seed(seed+123)))
        if self.adapt:
            self.logit = nn.Parameter(torch.zeros(shape))
        if arm == 'clone':
            self.copy = nn.Parameter(torch.zeros_like(self.book[::2]))

    def tables(self):
        if not self.started:
            return self.book
        even, odd = self.book[::2], self.book[1::2]
        donor = self.copy if self.arm == 'clone' else even
        gate = self.route.float()
        if self.adapt and torch.is_grad_enabled():
            soft = self.logit.sigmoid()
            gate = gate + (soft-soft.detach())
        # Exact hard forward, STE on gate only. Donor receives both gradients in live.
        selected = torch.where(self.route[...,None,None], donor, odd)
        if self.adapt and torch.is_grad_enabled():
            selected = selected + (gate-gate.detach())[...,None,None]*(donor-odd).detach()
        return torch.stack((even, selected), 1).flatten(0, 1)

    def forward(self, observe=False, export=False):
        if export:
            return self.snapshot()
        if self.arm == 'private':
            return super().forward()
        xy = self.coord.view(self.g, 2*m.D, 2)
        x, y = ((xy.detach()/self.unit)+8).clamp_(0,15).long().unbind(2)
        i, j = (x>>2)+(y&12), (x&3)+((y&3)<<2)
        g = torch.arange(self.g,device=x.device)[:,None]
        t = self.tables()
        if observe:
            self.observed = (t,)
            t.retain_grad()
        vals = t[g,0,i]+t[g,1,j]+(xy-xy.detach())
        return torch.bmm(vals, self.maps).view(self.shape)

    @torch.no_grad()
    def snapshot(self):
        ids, _, maps, _ = super().forward(export=True)
        return ids, self.tables().half().float(), maps, maps.new_empty((0,4,2))

    @torch.no_grad()
    def observe(self):
        # Relative RMS change in the table's actual contribution to FFN weights,
        # with live assignments and local maps. Compare with an adjacent donor.
        grad = self.observed[0].grad.flatten(2)
        cos = F.cosine_similarity(grad[::2], grad[1::2], dim=2, eps=1e-12)
        self.observed = None
        ids = super().forward(export=True)[0][1::2].long()
        donor = self.copy if self.started and self.arm=='clone' else self.book[::2]
        def energy(x):
            z = torch.gather(x, 2, ids[...,None].expand(-1,-1,-1,2))
            z = torch.bmm(z.flatten(1,2), self.maps[1::2]).view_as(z)
            return z.square().mean((2,3))
        err = (energy(donor-self.book[1::2])/energy(self.book[1::2]).clamp_min(1e-12)).sqrt()
        self.cost.lerp_(err, .5)
        self.score.lerp_(cos, .5)
        return cos, err

    @torch.no_grad()
    def update(self, step, frac, adam):
        cos, err = self.observe()
        old = self.route.clone()
        forced = torch.zeros_like(old)
        proposals = torch.zeros_like(old)
        if not self.started and frac >= .20:
            # Best half within each digit class. Random control has equal cardinality.
            rank = self.shuffle if self.arm=='random' else self.cost - .25*self.score
            self.eligible.scatter_(0, rank.argsort(0)[:len(rank)//2], True)
            self.route.copy_(self.eligible)
            proposals.copy_(self.route)
            if self.adapt:
                self.logit.fill_(.025)
            if self.arm == 'clone':
                self.copy.copy_(self.book[::2])
            self.started = True
        elif self.started and self.adapt:
            # A negative logit can restore a local component. Two successive
            # conflicting readings ban reuse for that component until export.
            bad = old & ((cos < -.10) | (err > .60))
            forced = bad & self.conflict
            self.conflict.copy_(bad)
            self.eligible.logical_and_(~forced)
            self.route.copy_(self.eligible & (self.logit >= 0))
            split = old & ~self.route
            donor = self.copy if self.arm=='clone' else self.book[::2]
            # Split preserves effective functions exactly. Drop stale Adam moments.
            local = self.book[1::2]
            local.copy_(torch.where(split[...,None,None], donor, local))
            for key in ('exp_avg', 'exp_avg_sq'):
                adam.state[self.book][key][1::2].masked_fill_(split[...,None,None], 0)
        def digest(x):
            return bits(x).hex()
        self.events.append(dict(step=step, frac=frac, cos=float(cos.mean()),
            residual=float(err.mean()), routed=int(self.route.sum()),
            proposed=int(proposals.sum()), split=int((old & ~self.route).sum()),
            merged=int((~old & self.route).sum()), forced=int(forced.sum()),
            learned=int(((old ^ self.route) & ~forced & ~proposals).sum()),
            routed_residual=float(err[self.route].mean()) if self.route.any() else None,
            routed_cos=float(cos[self.route].mean()) if self.route.any() else None,
            logit_grad=float(self.logit.grad.abs().sum()) if self.adapt and self.logit.grad is not None else None,
            mask=digest(self.route), rollback=digest(forced)))


@torch.no_grad()
def pack(net, bank, top):
    # Base bytes follow Q10. A distinct version marks bit-mask format.
    raw, ledger, _ = m.export(net,bank,top)
    ids, tables, maps, delta = bank.snapshot()
    shared = bank.route if bank.arm != 'clone' else torch.zeros_like(bank.route)
    keep = torch.ones(tables.shape[:2], dtype=torch.bool, device=tables.device)
    keep[1::2] = ~shared
    payload = tables[keep].cpu().numpy().astype('<f2').tobytes()
    n = ledger['book']
    p = len(raw) - n - ledger['maps']
    mask = bits(shared)
    if shared.any():
        raw = bytes([raw[0]+16])+raw[1:p]+mask+payload+raw[p+n:]
        ledger.update(route_mask=len(mask), book=len(payload))
    else:
        raw = raw[:p]+payload+raw[p+n:]
    assert len(raw)==sum(ledger.values())
    return raw, ledger, (ids,tables,maps,delta), shared


def decode(raw, device):
    # Standalone, no access to learned bank, plan, ledger or route state.
    v, depth, kind = raw[:3]
    assert v in (3,4,19,20) and kind==0
    d = 128 if v%16==3 else 256
    assert d==m.D
    g = depth*2*d
    mask = np.zeros((g//2,2),bool)
    if v>=16:
        p = len(raw)-g*8
        # embedding + positions + 4 attention matrices per block + norms
        prefix = 3+447*4+2*((m.V+m.T)*d+depth*(4*d*d+4*d)+2*d)+g*2*d
        mask = np.unpackbits(np.frombuffer(raw,'u1',g//8,prefix),bitorder='little').reshape(-1,2).astype(bool)
        keep = np.ones((g,2),bool)
        keep[1::2] = ~mask
        stored = np.frombuffer(raw[prefix+g//8:p],'<f2').reshape(-1,16,2)
        assert len(stored)==keep.sum()
        full = np.empty((g,2,16,2),'<f2')
        full[keep] = stored
        full[1::2][mask] = full[::2][mask]
        raw = bytes([v-16])+raw[1:prefix]+full.tobytes()+raw[p:]
    parts = []
    top, student, w = m.reload(raw, device, parts)
    return top, student, w, parts, mask


def stats(ids, before, mask):
    a = ids.cpu().numpy()
    hits = np.zeros((*a.shape[:2],16),np.int32)
    np.add.at(hits, (np.arange(len(a))[:,None,None],np.arange(2)[None,:,None],a),1)
    used = hits>0
    common = used[::2] & used[1::2] & mask[...,None]
    active = int(used.sum()-common.sum())
    p = hits/a.shape[-1]
    return dict(address_sha=m.sha(a.tobytes()), changed=int((a!=before.cpu().numpy()).sum()),
                addresses=a.size, entropy_bits=float(-(p*np.log2(p.clip(1e-20))).sum(2).mean()),
                shared_tables=int(mask.sum()), stored_vectors=int(used.size-mask.sum()*16),
                active_vectors=active, multi_group_vectors=int(common.sum()),
                multi_group_fraction=float(common.sum()/active),
                shared_hits=int(((hits[::2]+hits[1::2])*common).sum()))


def train(data, seed, arm, seconds, steps, depth=6, batch=128):
    top,pool,panel,info,_ = data
    dev = pool.device
    gpu = pool.is_cuda

    def now():
        if gpu:
            torch.cuda.synchronize()
        return clock()

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = now()
    net = m.Net(depth,.15).to(dev)
    bank = Routed(arm,depth,seed).to(dev)
    groups = [dict(params=net.parameters(), mult=1., weight_decay=.05)]
    for k,v in bank.named_parameters():
        mult = dict(coord=1.,maps=2.,book=.125,copy=.125,logit=4.)[k]
        groups.append(dict(params=[v],mult=mult,weight_decay=.05 if k=='coord' else 0.))
    adam = torch.optim.AdamW(groups,lr=.002,betas=(.9,.98),fused=gpu)
    pars = [*net.parameters(),*bank.parameters()]
    before = bank.snapshot()[0]
    order = np.empty(0,np.int64)
    sha = hashlib.sha256()
    trace = []
    step = 0
    frac = 0.
    tick = 1
    while frac<1:
        if len(order)<batch:
            order = np.concatenate((order,rng.permutation(len(pool))))
        idx,order = order[:batch],order[batch:]
        sha.update(idx.astype('<i8').tobytes())
        z = pool[torch.as_tensor(idx,device=dev)]
        lr = .002*min((frac+.005)/.08,1)*(.55+.45*math.cos(math.pi*frac))
        for group in groups:
            group['lr'] = lr*group['mult']
        adam.zero_grad(set_to_none=True)
        obs = frac >= tick/20
        w = bank(obs)
        with torch.autocast(device_type=dev.type,enabled=gpu,dtype=torch.bfloat16):
            logits = net(z[:,:-1],w)
            loss = F.cross_entropy(logits.flatten(0,1),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pars,1.)
        adam.step()
        step += 1
        if obs:
            if arm!='private':
                bank.update(step,frac,adam)
            trace.append([step,frac,float(loss.detach()),lr])
            tick += 1
            print(arm,step,round(frac,3),round(float(loss.detach()),5),flush=True)
        if step<=2 or step%4==0 or obs or steps:
            elapsed = now()-start
            frac = elapsed/seconds if seconds else step/steps
    ts = now()
    raw, ledger, parts, shared = pack(net,bank,top)
    te = now()
    top2, student, w, restored, mask = decode(raw,dev)
    tl = now()
    assert np.array_equal(top,top2) and np.array_equal(shared.cpu().numpy(),mask)
    assert all(torch.equal(a,b) for a,b in zip(parts,restored))
    assert all(torch.equal(a.half().float(),b) for a,b in zip(net.parameters(),student.parameters()))
    assert torch.equal(m.unpack('private',bank.shape,parts),w) and torch.isfinite(w).all()
    student.eval()
    tv = now()
    docs = m.evaluate(student,w,panel,info)
    end = now()
    hist = stats(restored[0],before,mask)
    assert hist['changed']>0 and all(i%11==6 for i,*_ in docs)
    nll = sum(d[3] for d in docs)/sum(d[1] for d in docs)
    return dict(arm=arm,steps=step,labels=step*batch*m.T,order_sha=sha.hexdigest(),
                trace=trace,events=bank.events,hist=hist,ledger=ledger,bytes=len(raw),
                params=sum(p.numel() for p in pars),decoded_bytes=4*(w.numel()+sum(p.numel() for p in student.parameters())),
                opt_state_bytes=sum(v.numel()*v.element_size() for s in adam.state.values()
                                    for v in s.values() if isinstance(v,torch.Tensor)),
                peak_alloc=torch.cuda.max_memory_allocated() if gpu else None,
                sha=m.sha(raw),hard_equal=True,train_s=ts-start,export_s=te-ts,load_s=tl-te,
                check_s=tv-tl,eval_s=end-tv,total_s=end-start,nll=nll,ppl=math.exp(nll),docs=docs)


def execute(job):
    start = time()
    seed,arms,seconds,steps = JOBS[job]
    path = Path(job+'.json')
    assert not path.exists()
    m.layout(256)
    torch.set_num_threads(2)
    data = m.data('.','cuda')
    net = m.Net(6).cuda()
    bank = Routed('private',6,seed).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        net(data[1][:128,:-1],bank()).float().mean().backward()
    torch.optim.AdamW(net.parameters(),fused=True).step()
    torch.cuda.synchronize()
    del net,bank
    result = dict(job=job,seed=seed,seconds=seconds,steps=steps,source=SOURCE,
                  runner=m.sha(Path(__file__).read_bytes()),torch=torch.__version__,
                  started=start,data=data[-1],setup_s=time()-start,runs=[])
    for arm in arms:
        r = train(data,seed,arm,seconds,steps)
        result['runs'].append(r)
        print(arm,r['steps'],r['ppl'],r['bytes'],r['hist'],flush=True)
    result['ended'] = time()
    with path.open('x') as f:
        f.write(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job',choices=list(JOBS),required=True)
    execute(parser.parse_args().job)
