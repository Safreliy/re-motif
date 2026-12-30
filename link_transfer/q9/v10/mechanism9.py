"""Q9 direct layer codec. Training and decoding share the same hard BF16 path."""
import hashlib
import math
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import q8
import mechanism as old
from q8 import require, BF

CAP = 196608
TILE = 4
HEADER = struct.Struct("<4s6H")
DEPTHS = {"vq_both": (4, 6), "vq_mid": (4, 4), "vq_low": (2, 4)}
SHARED = ("shared", "random_shared", "static", "adaptive")
BULK = {"bulk": "private", "bulk_shared": "shared", "bulk_local": "private_local"}
ARMS = ("private", "private_local", "norot", "product", "frozen", "plain", "refit", "steer", "steer_shared") + SHARED + tuple(BULK)
# Format flags: two low bits for codec, then selector, diagonal, product, local affine
SELECT, DIAG, PRODUCT, LOCAL, AXES = 4, 8, 16, 32, 64


def digest(t):
    return hashlib.sha256(t.cpu().numpy().astype("<i4", copy=False).tobytes()).hexdigest()


def row_count(cfg, i):
    if cfg.get("row_counts") is not None:
        return cfg["row_counts"][cfg["layers"].index(i)]
    return cfg["rows"]


def budget(cfg, i=None):
    """Reserve private cost even if sharing. Keep promotions and physical rows identical."""
    rows = row_count(cfg, i)
    require(0 < rows <= 3072 and rows % 8 == 0, "row count")
    depths = DEPTHS[cfg["codec"]]
    bank = rows//TILE * 4 * (32 + sum(2**b for b in depths))
    owner = 2*(rows//TILE)
    # Original affine and VQ coefficients cost two BF16 per 64.
    index_delta = rows * 1024 * ((8 + sum(depths))//2 - 7)//8
    selector = 384 if cfg.get("placement", "fixed") != "fixed" else 0
    cap = cfg.get("cap", CAP)
    require(0 < cap <= CAP, "invalid cap")
    result = cap - HEADER.size - owner - bank - index_delta - selector
    if rows == 3072:
        require(result >= 0 and cfg.get("placement", "fixed") == "fixed", "full coverage cap")
        return 0
    require(result >= 768 + 128, "insufficient room for a mixed mask and promotion")
    if cfg.get("placement", "fixed") in ("fixed", "marked"):
        # If mask promotions would make the requested rows unavailable, leave headroom.
        result = min(result, 768 + (3072-rows)*128)
    return result


def grid(side, device):
    line = torch.arange(side, device=device).float() - (side-1)/2
    return torch.cartesian_prod(line, line)


def diag_fit(z, target):
    z = z.reshape(-1, 32, 2)
    return (z*target.float().view_as(z)).sum(1)/z.square().sum(1).clamp_min(1e-15)


def initial(w, j, importance, codec="vq_both", arm="private"):
    """Hard lattice initialization. For the reference use the original Q8 algorithm."""
    depth = DEPTHS[codec][j]
    if depth >= 4 and arm not in ("plain", "norot"):
        return old.vector_init(w, int(depth == 6), importance)
    # Generalize to 3 bits/dimension and controlled one-orientation ablations.
    n, width = len(w)//TILE, w.size(1)
    side = 1 << (depth//2)
    levels = 4 * side
    target = w.float().view(-1, 32, 2)
    iw = importance.repeat(len(w)).view_as(target)
    x, y = target.unbind(-1)
    best = torch.full_like(x[:, 0], float("inf"))
    for a in range(1 if arm in ("plain", "norot") else 4):
        c, s = math.cos(a*math.pi/8), math.sin(a*math.pi/8)
        p = torch.stack((c*x+s*y, c*y-s*x), 2)
        mx = p.abs().amax((1, 2), keepdim=True).clamp_min(1e-9)
        for clip in (1., .94):
            ix = ((p/(clip*mx)+1)*((levels-1)/2)).round().clamp(0, levels-1)
            z = (ix-(levels-1)/2)/side
            coef = old.complex_fit(z, target).to(BF)
            err = ((old.complex_apply(z, coef).to(BF).float()-target).square()*iw).sum((1, 2))
            if not a and clip == 1.:
                chosen, coeff = ix, coef
            chosen = torch.where((err < best)[:, None, None], ix, chosen)
            coeff = torch.where((err < best)[:, None], coef, coeff)
            best = torch.minimum(err, best)
    code = chosen.long().view(n, -1, 2)
    idx = tuple(r[..., 0]*k+r[..., 1] for r, k in ((code//side, 4), (code % side, side)))
    t = torch.cat((grid(4, w.device), grid(side, w.device)/side)).expand(n, -1, -1).clone()
    r, s = coeff.float().unbind(-1)
    den = (r*r+s*s).clamp_min(1e-15)[:, None]
    ideal = torch.stack(((x*r[:, None]+y*s[:, None])/den, (y*r[:, None]-x*s[:, None])/den), 2)
    for k, index in enumerate(idx):
        err = ideal.view(n, -1, 2) - old.atoms(t.flatten(1), idx)
        slots = t[:, :16] if k == 0 else t[:, 16:]
        key = index.unsqueeze(2).expand_as(err)
        acc = torch.zeros_like(slots).scatter_add_(1, key, err)
        count = torch.zeros_like(slots).scatter_add_(1, key, torch.ones_like(err))
        slots.add_((acc/(count+16)).clamp(-.25/side, .25/side))
    fit = diag_fit if arm == "norot" else old.complex_fit
    coeff = fit(old.atoms(t.to(BF).float().flatten(1), idx), target)
    return t.flatten(1), idx, coeff.view(len(w), width//64, 2)


def factorize(coarse):
    # Least-squares projection of a private 4 x 4 coarse grid onto two 1D axes.
    grid = coarse.view(len(coarse), 2, 4, 4, 2)
    return torch.stack((grid[..., 0].mean(3), grid[..., 1].mean(2)), dim=2)


def expand_grid(axes):
    x, y = axes.unbind(2)
    return torch.stack(torch.broadcast_tensors(x[..., None], y[..., None, :]), -1).flatten(2, 3)


def lookup(t, index):
    return t.gather(1, index[..., None].expand(-1, -1, 2))


def synth(coarse, fine, ids, coeff, flags, local=None, gradient=None):
    """coarse [clients,16,2], fine [clients,K,2]. Scalar product mode uses flat LUTs."""
    width = coeff.size(1)*64
    if flags & PRODUCT:
        # Independent scalar addresses, no additive dictionary. Interleave sub-tables.
        n = len(coarse)
        lut = torch.cat((coarse.flatten(1), fine.flatten(1)), 1).to(BF).float()
        levels = int(math.isqrt(fine.size(1)))*4
        key = scalar_key(ids, lut.size(1), levels)
        z = lut.gather(1, key).reshape(n, -1, 2)
    else:
        a = lookup(coarse.to(BF).float(), ids[0])
        if flags & LOCAL:
            # An independent 2x2 map and translation on the *coarse* contribution per row.
            r = local.to(BF).float().reshape(-1, 1, 6).unbind(-1)
            x, y = a.view(-1, width//2, 2).unbind(-1)
            a = torch.stack((x*r[0]+y*r[1]+r[2], x*r[3]+y*r[4]+r[5]), -1).view_as(a)
        z = a + lookup(fine.to(BF).float(), ids[1])
    if gradient is not None and z.requires_grad:
        def accumulate(g):
            gradient.add_(g)
        z.register_hook(accumulate)
    if flags & DIAG:
        z = z.view(-1, 32, 2)*coeff.to(BF).float().view(-1, 1, 2)
    else:
        z = old.complex_apply(z, coeff)
    return z.reshape(-1, width).to(BF)


def scalar_key(ids, scalars, levels):
    # position % groups selects a disjoint LUT. Each scalar uses log2(levels) paid bits.
    n, length = ids[0].shape
    groups = scalars//levels
    require(groups*levels == scalars, "product shape")
    group = torch.arange(2*length, device=ids[0].device) % groups
    return torch.stack(ids, -1).view(n, -1) + group*levels


def product_init(w, t, idx, c, importance):
    n = len(t)
    levels = 4*math.isqrt(t.size(1)//2-16)
    side = levels//4
    ids = (idx[0]//4*side + idx[1]//side, idx[0]%4*side + idx[1]%side)
    key = scalar_key(ids, t.size(1), levels)
    center = (torch.arange(t.size(1), device=t.device) % levels - (levels-1)*.5)/side
    lut = center.expand(n, -1).clone()
    # Regress scalar entries onto the same normalized targets, with Q8-like shrinkage.
    x, y = w.float().view(-1, 32, 2).unbind(-1)
    a, b = c.to(BF).float().view(-1, 1, 2).unbind(-1)
    z = torch.stack((x*a+y*b, y*a-x*b), -1)/(a*a+b*b).clamp_min(1e-15)[..., None]
    iw = importance.repeat(len(w)).view_as(key)
    err = z.view_as(key)-lut.gather(1, key)
    acc = torch.zeros_like(lut).scatter_add_(1, key, err*iw)
    count = torch.zeros_like(lut).scatter_add_(1, key, iw)
    lut += (acc/(count+16)).clamp(-.25/side, .25/side)
    c = old.complex_fit(lut.to(BF).float().gather(1, key), w).view_as(c)
    return lut, ids, c


def refit(w, t, idx, c, importance):
    """One coordinate descent pass on paid addresses with fixed hard coefficients."""
    n = len(t)
    bank = t.to(BF).float().view(n, -1, 2)
    tables = (bank[:, :16], bank[:, 16:])
    a, b = c.to(BF).float().reshape(n, -1, 1, 2).expand(-1, -1, 32, -1).reshape(n, -1, 1, 2).unbind(-1)
    target = w.float().view(n, -1, 1, 2)
    iw = importance.repeat(len(w)).view_as(target)
    out = list(idx)
    for k in (0, 1):
        other = lookup(tables[1-k], out[1-k])
        # Bound the scratch size even for coverage expansion.
        parts = []
        for sl in range(0, n, 16):
            s = slice(sl, sl+16)
            x, y = (tables[k][s, None] + other[s, :, None]).unbind(-1)
            trial = torch.stack((x*a[s]-y*b[s], x*b[s]+y*a[s]), -1).to(BF).float()
            err = ((trial-target[s]).square()*iw[s]).sum(-1)
            winner = err.argmin(-1)
            prior = out[k][s]
            before = err.gather(2, prior[..., None]).squeeze(2)
            parts.append(torch.where(err.amin(-1) < before, winner, prior))
        out[k] = torch.cat(parts)
    return tuple(out)


# Also used in the allocator for evaluating a candidate direct replacement.
synthesize = old.synthesize


def group_clients(gradient, energy, fanout, seed, random):
    """Greedy groups, starting with large activations, maximizing cosine coherence."""
    n = len(energy)
    require(2 <= fanout <= n, "fanout")
    unit = F.normalize(gradient, dim=1)
    corr = (unit @ unit.T).cpu().numpy()
    if random:
        perm = np.random.default_rng(seed).permutation(n)
    else:
        free = np.ones(n, dtype=bool)
        perm = []
        for i in np.argsort(-energy.cpu().numpy(), kind="stable"):
            if not free[i]:
                continue
            score = corr[i].copy()
            for _ in range(min(fanout, n-len(perm))):
                perm.append(i)
                free[i] = False
                score[~free] = -np.inf
                i = int(score.argmax())
                score += corr[i]
        perm = np.asarray(perm)
    owner = np.empty(n, dtype=np.int64)
    owner[perm] = np.arange(n)//fanout
    linked = np.triu(owner[:, None] == owner[None, :], 1)
    return torch.as_tensor(owner, device=gradient.device), float(corr[linked].mean())


def regroup(i, arm, x, down, w, coarse, fine, ids, coeff, cfg):
    """Group in shared-parameter space using gradients of exact selected-block SSE."""
    n = len(coarse)
    d = down.float()
    g, u = [x @ synth(coarse[:, j], fine[j], ids[j], coeff[j], 0).float().T for j in (0, 1)]
    target = F.silu(x @ w[0].float().T)*(x @ w[1].float().T)
    h = F.silu(g)*u
    residual = (h-target) @ d.T
    dh = residual @ d
    # Backpropagate through down, product, SiLU and local complex map to coarse slots.
    sig = g.sigmoid()
    grad = []
    for j, deriv in enumerate((u*sig*(1+g*(1-sig)), F.silu(g))):
        gx, gy = ((dh*deriv).T @ x).view(-1, 32, 2).unbind(-1)
        a, b = coeff[j].to(BF).float().view(-1, 1, 2).unbind(-1)
        z = torch.stack((gx*a+gy*b, gy*a-gx*b), -1).view(n, -1, 2)
        grad.append(torch.zeros_like(coarse[:, j]).scatter_add_(
            1, ids[j][0].unsqueeze(-1).expand_as(z), z))
    energy = (h.square().mean(0)*d.square().sum(0)).view(n, TILE).sum(1)
    fanout = cfg.get("fanout", 4)
    owner, cos = group_clients(torch.cat(grad, 1).flatten(1), energy, fanout,
                               cfg["seed"] + 1009*i, arm == "random_shared")
    live = (n+fanout-1)//fanout
    mass = (energy+1e-12).sqrt()
    den = mass.new_zeros(live).index_add_(0, owner, mass)
    weight = (mass/den[owner])[:, None, None, None]
    bank = coarse.new_zeros(live, 2, 16, 2).index_add_(0, owner, weight*coarse)
    g2, u2 = [x @ synth(bank[owner, j], fine[j], ids[j], coeff[j], 0).float().T for j in (0, 1)]
    joint = F.silu(g2)*u2
    report = dict(group_cos=cos, fit_tokens=len(x), specialist_splits=0,
                  private_sse=float(residual.square().sum()),
                  grouped_sse=float(((joint-target) @ d.T).square().sum()))
    if arm == "adaptive":
        # Specialist trials use full down-output SSE. For each group take at most
        # one, with positive marginal improvement. Accept jointly only on improvement.
        e = (joint-target) @ d.T
        delta = (h-joint).T.reshape(n, TILE, -1)
        proj = (e @ d).T.reshape_as(delta)
        dt = d.T.reshape(n, TILE, -1)
        sq = ((delta @ delta.transpose(1, 2))*(dt @ dt.transpose(1, 2))).sum((1, 2))
        gain = -2*(delta*proj).sum((1, 2))-sq
        highest = gain.new_full((live,), -torch.inf).scatter_reduce_(0, owner, gain, "amax")
        trial = ((gain == highest[owner]) & (gain > 0)).nonzero().flatten()
        # Break ties deterministically. Retain at least one original member.
        chosen = torch.full((live,), n, device=x.device, dtype=torch.long)
        chosen.scatter_reduce_(0, owner[trial], trial, "amin")
        take = chosen[(chosen < n) & (torch.bincount(owner, minlength=live) > 1)]
        trial_h = joint.view(len(x), n, TILE).clone()
        trial_h[:, take] = h.view_as(trial_h)[:, take]
        score = float(((trial_h.view_as(h)-target) @ d.T).square().sum())
        report.update(split_candidates=len(take), trial_sse=score)
        if len(take) and score < report["grouped_sse"]:
            bank = torch.cat((bank, coarse[take]))
            owner[take] = torch.arange(live, len(bank), device=x.device)
            report["specialist_splits"] = len(take)
    return owner, bank, report


def flags_for(arm, cfg):
    flags = list(DEPTHS).index(cfg["codec"])
    if cfg.get("placement", "fixed") != "fixed":
        flags |= SELECT
    if arm == "norot":
        flags |= DIAG
    if arm == "product":
        flags |= PRODUCT
    if arm == "private_local":
        flags |= LOCAL | AXES
    elif cfg.get("reinvest", False):
        require(arm in ("shared", "random_shared", "static", "steer_shared") and cfg.get("fanout", 4) == 4,
                "reinvestment needs four-way sharing")
        flags |= LOCAL
    return flags


def partition(selected, mask, rows):
    require(selected.shape == (rows,) and selected.dtype == torch.long, "selector shape")
    require(selected.min() >= 0 and selected.max() < mask.size(1)
            and (selected[1:] > selected[:-1]).all(), "selector range/order")
    keep = torch.ones_like(mask[0])
    keep[selected] = False
    require(not mask[:, selected].any(), "selector overlapped promoted rows")
    return keep


def assemble(rest, selected, rest_index, block):
    w = block.new_empty((len(rest)+len(block), block.size(1)))
    return w.index_copy_(0, rest_index, rest).index_copy_(0, selected, block)


class Layer(nn.Module):
    @torch.no_grad()
    def __init__(self, i, arm, pair, weights, xs, cfg, selected):
        super().__init__()
        self.arm, self.i = arm, i
        self.flags = flags_for(arm, cfg)
        self.codec = cfg["codec"]
        self.depths = DEPTHS[self.codec]
        self.total, self.width = pair.gate.code.shape
        self.mask = pair.mask
        self.rows = len(selected)
        require(self.rows % 8 == 0 and 0 < self.rows <= self.total, "invalid count")
        self.full = self.rows == self.total
        require(not self.full or not self.flags & SELECT, "full coverage needs no selector")
        self.n = self.rows//TILE
        self.selected = selected
        self.keep = partition(selected, self.mask, self.rows)
        self.rest_index = self.keep.nonzero().flatten()
        self.high = int(self.mask.sum())
        self.coords, self.fine, self.local = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        self.rest = nn.ModuleList()
        self.base, self.norm, self.ids = [], [], []
        self.changes = [0, 0]
        self.grouping = {}
        self.gradients = []
        self.dynamic = arm in ("steer", "steer_shared")
        coarse = []
        x = xs.reshape(-1, self.width)[:256].float()
        v = x.square().mean(0)
        importance = v/v.mean().clamp_min(1e-12)+.01
        w = [m[selected] for m in weights[:2]]
        for j, q in enumerate((pair.gate, pair.up)):
            t, idx, c = initial(w[j], j, importance, self.codec, arm)
            if arm == "product":
                t, idx, c = product_init(w[j], t, idx, c, importance)
            elif arm == "refit":
                revised = refit(w[j], t, idx, c, importance)
                self.changes[j] = int(((idx[0] != revised[0]) | (idx[1] != revised[1])).sum())
                idx = revised
            self.ids.append(idx)
            self.base.append(c)
            self.norm.append(c.norm(dim=2, keepdim=True))
            self.coords.append(nn.Parameter(torch.zeros_like(c)))
            if self.flags & LOCAL:
                require(self.flags & AXES or self.n % 4 == 0, "reinvestment needs complete groups")
                pattern = x.new_tensor([1., 0., 0., 0., 1., 0.])
                self.local.append(nn.Parameter(pattern.repeat(self.rows, 1)))
            coarse.append(t[:, :32].reshape(self.n, 16, 2).contiguous())
            self.fine.append(nn.Parameter(t[:, 32:].reshape(self.n, -1, 2).contiguous(),
                                          requires_grad=arm != "frozen"))
            if self.dynamic:
                self.gradients.append(x.new_zeros((*idx[0].shape, 2)))
            if not self.full:
                rest = q8.Quant(q.code[self.keep], q.offset[self.keep], q.scale[self.keep])
                self.rest.append(old.Projection(rest, None, 0, None, None))
        t = torch.stack(coarse, 1)
        self.owner = torch.arange(self.n, device=x.device)
        if arm in SHARED or arm == "steer_shared":
            self.owner, t, self.grouping = regroup(i, arm, x, weights[2][:, selected], w, t,
                                                   self.fine, self.ids, self.base, cfg)
        if self.flags & AXES:
            t = factorize(t)
        self.coarse = nn.Parameter(t, requires_grad=arm not in ("static", "frozen"))
        self.live = len(t)
        self.ledger = self.inventory()

    def coeff(self, j):
        return (self.base[j]+self.norm[j]*self.coords[j]).to(BF)

    def forward(self, blocks=None):
        c = None if blocks is not None else self.coarse.index_select(0, self.owner)
        if blocks is None and self.flags & AXES:
            c = expand_grid(c)
        out = []
        for j in (0, 1):
            block = blocks[j] if blocks is not None else synth(c[:, j], self.fine[j], self.ids[j], self.coeff(j), self.flags,
                          self.local[j] if self.flags & LOCAL else None,
                          self.gradients[j] if self.dynamic else None)
            if self.full:
                out.append(block)
            else:
                rest = self.rest[j].quant().decode()
                join = assemble if blocks is None else _Join.apply
                out.append(join(rest, self.selected, self.rest_index, block))
        return tuple(out)

    @torch.no_grad()
    def move(self):
        """At most 1/64 of the fine addresses per phase. No teacher or prior codebook."""
        result = []
        for j, g in enumerate(self.gradients):
            idx = self.ids[j][1]
            side = 1 << (self.depths[j]//2)
            # Propose the valid one-lattice-step direction with most negative
            # accumulated derivative. Price the actual BF16 table displacement.
            x, y = idx//side, idx % side
            gx, gy = g.unbind(-1)
            dx = (x-gx.sign().long()).clamp(0, side-1)-x
            dy = (y-gy.sign().long()).clamp(0, side-1)-y
            tx = gx.abs()*(dx != 0)
            ty = gy.abs()*(dy != 0)
            alt = idx+torch.where(tx > ty, side*dx, dy)
            table = self.fine[j].to(BF).float()
            diff = lookup(table, alt)-lookup(table, idx)
            gain = -(g*diff).sum(-1)
            score = gain/diff.square().sum(-1).clamp_min(1e-9)
            # Global per projection, not forced swaps. Slots may be revisited.
            values, top = score.flatten().topk(idx.numel()//64, sorted=False)
            take = top[values > 0]
            idx.view(-1)[take] = alt.flatten()[take]
            self.changes[j] += len(take)
            result.append(dict(n=len(take), linear_gain=float(gain.flatten()[take].sum())))
            g.zero_()
        self.ledger = self.inventory()
        return result


    def occupancy(self, j):
        ids = self.ids[j]
        if self.flags & PRODUCT:
            size = (16 + (1 << self.depths[j]))*2
            key = scalar_key(ids, size, 1 << ((4+self.depths[j])//2))
            occ = torch.zeros((self.n, size), device=self.owner.device, dtype=torch.bool)
            occ.scatter_(1, key, True)
            return dict(scalar_slots=occ.numel(), scalar_used=int(occ.sum()),
                        multi_client_entries=0, multi_client_refs=0)
        # One reference from two clients counts, a thousand from a single one do not.
        hist = torch.zeros((self.n, 16), device=self.owner.device, dtype=torch.long)
        hist.scatter_add_(1, ids[0], torch.ones_like(ids[0]))
        clients = hist.new_zeros((self.live, 16)).index_add_(0, self.owner, (hist > 0).long())
        multi = clients[self.owner] > 1
        fine = hist.new_zeros((self.n, 1 << self.depths[j]))
        fine.scatter_(1, ids[1], 1)
        axis = {}
        if self.flags & AXES:
            used = clients.view(self.n, 4, 4) > 0
            axis = dict(axis_slots=8*self.n, axis_used=int(used.any(1).sum()+used.any(2).sum()))
        return dict(coarse_slots=clients.numel(), coarse_used=int((clients > 0).sum()), **axis,
                    fine_slots=fine.numel(), fine_used=int(fine.sum()),
                    multi_client_entries=int((clients > 1).sum()),
                    clients_using_shared_entries=int(((hist > 0) & multi).any(1).sum()),
                    multi_client_refs=int((hist*multi).sum()), refs_per_stage=ids[0].numel(),
                    clients_per_entry=torch.bincount(clients.flatten()).tolist())

    def inventory(self):
        occ = [self.occupancy(j) for j in (0, 1)]
        base = self.total*self.width
        rows, width = self.rows, self.width
        rest = (self.total-rows)*width + self.high*width//8
        # Quantized residual rows here refer only to physically disjoint positions.
        depth = 8 + sum(self.depths)
        parts = dict(header=HEADER.size, mask_bytes=0 if self.full else self.total//4,
                     selector_bytes=self.total//8 if self.flags & SELECT else 0,
                     address_bytes=2*self.n, bank_bytes=2*(self.coarse.numel()+sum(
                         p.numel() for p in self.fine)),
                     local_bytes=2*sum(p.numel() for p in self.local), mixed_bytes=rest,
                     coeff_bytes=2*rows*width//16, index_bytes=rows*width*depth//16)
        size = sum(parts.values())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        fan = torch.bincount(self.owner, minlength=self.live)
        return dict(layer=self.i, mode=self.arm, codec=self.codec, flags=self.flags,
                    rows_sha256=digest(self.selected), owner_sha256=digest(self.owner),
                    mask_sha256=hashlib.sha256(self.mask.byte().cpu().numpy().tobytes()).hexdigest(), clients=self.n, live=self.live,
                    fanout_histogram=torch.bincount(fan).tolist(), occupancy=occ,
                    shared_clients=int((fan[fan > 1]).sum()), changed_addresses=list(self.changes),
                    gradient_bytes=sum(g.numel()*g.element_size() for g in self.gradients),
                    shared=2*sum(o["multi_client_refs"] for o in occ), grouping=self.grouping,
                    represented=2*rows*width, target=2*base, replaced_rows=rows, channels=2,
                    legacy_bytes_replaced=0, high_rows=self.high, trainable=trainable,
                    frozen_scalars=frozen, trainable_direct=trainable-sum(
                        p.numel() for p in self.rest.parameters()), pair_bytes=size,
                    extra=size-base, within_cap=size <= base+CAP, **parts)

    @torch.no_grad()
    def write(self, f):
        start = f.tell()
        f.write(HEADER.pack(b"QM91", self.i, self.total, self.width, self.rows, self.live, self.flags))
        if not self.full:
            q8.write_tensor(f, q8.bitpack(self.mask))
        if self.flags & SELECT:
            q8.write_tensor(f, q8.bitpack(~self.keep))
        q8.write_tensor(f, self.owner.short())
        q8.write_tensor(f, self.coarse.to(BF))
        for j, depth in enumerate(self.depths):
            if not self.full:
                q8.write_quant(f, self.rest[j].quant(), self.mask[j, self.keep], 3+j)
            q8.write_tensor(f, self.fine[j].to(BF))
            q8.write_tensor(f, self.coeff(j))
            if self.flags & LOCAL:
                q8.write_tensor(f, self.local[j].to(BF))
            lengths = ((4+depth)//2,)*2 if self.flags & PRODUCT else (4, depth)
            for index, bits in zip(self.ids[j], lengths):
                for b in range(bits):
                    q8.write_tensor(f, q8.bitpack((index >> b) & 1))
        require(f.tell()-start == self.ledger["pair_bytes"], "direct byte ledger")


@torch.no_grad()
def read(f, i, device):
    start = f.tell()
    magic, layer, total, width, rows, live, flags = HEADER.unpack(f.read(HEADER.size))
    if magic == b"QVQ1":
        f.seek(start)
        return old.read(f, i, device)
    require(magic == b"QM91" and layer == i and 0 <= i < 28, "Q9 layer header")
    require(0 < rows <= total <= 3072 and total % 8 == rows % 8 == 0
            and 0 < width <= 1024 and width % 64 == 0, "Q9 dimensions")
    n = rows//TILE
    require(0 < live <= n and flags < 128 and flags & 3 < len(DEPTHS), "Q9 flags")
    require((flags & (LOCAL | PRODUCT | DIAG)) in (0, LOCAL, PRODUCT, DIAG)
            and (not flags & AXES or (flags & LOCAL and live == n))
            and (not flags & LOCAL or flags & AXES or live*4 == n)
            and (not flags & (PRODUCT | DIAG) or live == n), "Q9 table layout")
    depths = list(DEPTHS.values())[flags & 3]
    full = rows == total
    require(not full or not flags & SELECT, "redundant selector")
    mask = (torch.zeros((2, total), device=device, dtype=torch.bool) if full else
            q8.bitread(f, (2, total), device).bool())
    if flags & SELECT:
        selected = q8.bitread(f, (total,), device).nonzero().flatten()
        keep = partition(selected, mask, rows)
    else:
        selected, keep = old.vq_rows(mask, rows)
    index = keep.nonzero().flatten()
    owner = q8.read_tensor(f, (n,), device, torch.int16).long()
    require(owner.min() >= 0 and owner.max() < live and len(owner.unique()) == live, "Q9 owner")
    if flags & AXES:
        coarse = expand_grid(q8.read_tensor(f, (live, 2, 2, 4), device)[owner])
    else:
        coarse = q8.read_tensor(f, (live, 2, 16, 2), device)[owner]
    out = []
    for j, depth in enumerate(depths):
        if not full:
            rest = q8.read_quant(f, mask[j, keep], 3+j, width).decode()
        fine = q8.read_tensor(f, (n, 1 << depth, 2), device)
        coeff = q8.read_tensor(f, (rows, width//64, 2), device)
        local = q8.read_tensor(f, (rows, 6), device) if flags & LOCAL else None
        lengths = ((4+depth)//2,)*2 if flags & PRODUCT else (4, depth)
        shape = (n, TILE*width//2)
        ids = [sum(q8.bitread(f, shape, device) << b for b in range(bits)).long()
               for bits in lengths]
        block = synth(coarse[:, j], fine, ids, coeff, flags, local)
        mat = block if full else assemble(rest, selected, index, block)
        require(mat.isfinite().all(), "Q9 nonfinite weight")
        out.append(mat)
    return tuple(out)



class _Join(torch.autograd.Function):
    """Complementary indices are a partition, so the transpose just gathers."""
    @staticmethod
    def forward(ctx, rest, selected, rest_index, block):
        ctx.save_for_backward(selected, rest_index)
        return assemble(rest, selected, rest_index, block)

    @staticmethod
    def backward(ctx, grad):
        selected, rest_index = ctx.saved_tensors
        return grad.index_select(0, rest_index), None, None, grad.index_select(0, selected)


class Batch:
    """Only coalesce the VQ computations. No old codes, source weights or mixed rows."""
    def __init__(self, items):
        self.keys, self.layers = zip(*items)
        self.rows = [layer.rows for layer in self.layers]
        first = self.layers[0]
        self.flags = first.flags
        require(all(layer.flags == first.flags and not layer.dynamic and layer.width == first.width
                    and layer.depths == first.depths for layer in self.layers), "incompatible batch")
        owners = []
        start = 0
        for layer in self.layers:
            owners.append(layer.owner + start)
            start += layer.live
        self.owner = torch.cat(owners)
        self.ids, self.base, self.norm = [], [], []
        for j in (0, 1):
            ids = tuple(torch.cat([layer.ids[j][k] for layer in self.layers]) for k in (0, 1))
            self.ids.append(ids)
            self.base.append(torch.cat([layer.base[j] for layer in self.layers]))
            self.norm.append(torch.cat([layer.norm[j] for layer in self.layers]))
            # Share backing storage between the vectorized and single-layer paths.
            offset = 0
            for layer in self.layers:
                sel = slice(offset, offset+layer.rows)
                layer.base[j], layer.norm[j] = self.base[j][sel], self.norm[j][sel]
                tile = slice(offset//TILE, (offset+layer.rows)//TILE)
                layer.ids[j] = tuple(t[tile] for t in ids)
                offset += layer.rows

    def compute(self):
        c = torch.cat([m.coarse for m in self.layers]).index_select(0, self.owner)
        if self.flags & AXES:
            c = expand_grid(c)
        result = []
        for j in (0, 1):
            coords = torch.cat([m.coords[j] for m in self.layers])
            coeff = (self.base[j]+self.norm[j]*coords).to(BF)
            fine = torch.cat([m.fine[j] for m in self.layers])
            local = torch.cat([m.local[j] for m in self.layers]) if self.flags & LOCAL else None
            result.append(synth(c[:, j], fine, self.ids[j], coeff, self.flags, local).split(self.rows))
        return dict(zip(self.keys, zip(*result)))


class Agent(nn.Module):
    def __init__(self, arm, pairs, weights, xs, cfg):
        super().__init__()
        require(arm in ARMS and len(pairs), "invalid mechanism")
        variant = arm
        arm = BULK.get(arm, arm)
        self.batches, self.pending = {}, {}
        self.lr = cfg.get("lr", .002)
        self.bank_lr = cfg.get("bank_lr") or self.lr
        self.coord_lr = cfg.get("coord_lr") or self.lr
        policy = cfg.get("placement", "fixed")
        if policy in ("fixed", "marked"):
            rows = {i: old.vq_rows(p.mask, row_count(cfg, i))[0] for i, p in pairs.items()}
        else:
            require(cfg.get("row_counts") is None, "row_counts only with fixed or marked")
            import feedback
            rows = feedback.allocate(pairs, weights, xs, cfg)
        require(sum(map(len, rows.values())) == sum(row_count(cfg, i) for i in pairs), "coverage")
        self.layers = nn.ModuleDict({str(i): Layer(i, arm, p, weights[i], xs[i], cfg, rows[i])
                                     for i, p in pairs.items()})
        require(sum(m.ledger["extra"] for m in self.layers.values()) <= cfg.get("cap", CAP)*len(pairs),
                "aggregate cap")
        if not policy.startswith("global"):
            require(all(m.ledger["within_cap"] for m in self.layers.values()), "layer cap")

        if variant in BULK:
            items = list(self.layers.items())
            for off in range(0, len(items), 8):
                group = items[off:off+8]
                self.batches[group[0][0]] = Batch(group)
                for _, layer in group:
                    layer.ledger.update(mode=variant, batch_layers=len(group))

    def weights(self, i):
        key = str(i)
        layer = self.layers[key]
        if not self.batches:
            return layer()
        # The model calls layers in order, once per forward. Consume each view
        # immediately. Single-layer and out-of-order calls remain valid.
        if key in self.batches:
            self.pending.clear()
            batch = self.batches[key]
            blocks = batch.compute()
            for name, pair in blocks.items():
                target = self.layers[name]
                versions = tuple(p._version for p in target.parameters())
                self.pending[name] = (torch.is_grad_enabled(), versions, pair)
        if self.pending and next(iter(self.pending)) == key:
            grad, versions, pair = self.pending.pop(key)
            if grad == torch.is_grad_enabled() and versions == tuple(p._version for p in layer.parameters()):
                return layer(pair)
        self.pending.clear()
        return layer()

    def write(self, f, i):
        self.layers[str(i)].write(f)

    def stats(self):
        return {i: m.ledger for i, m in self.layers.items()}

    def param_groups(self):
        groups = []
        for name, rate, components in (("mixed", self.lr, ("rest",)),
                                       ("bank", self.bank_lr, ("coarse", "fine")),
                                       ("coords", self.coord_lr, ("coords", "local"))):
            params = [p for layer in self.layers.values() for key, p in layer.named_parameters()
                      if p.requires_grad and key.split(".")[0] in components]
            if params:
                groups.append(dict(name=name, params=params, lr=rate))
        return groups

    def event(self, step, opt):
        # The runner invokes phases at 0/8,...,6/8. Phase zero cannot use gradients.
        if step and any(m.dynamic for m in self.layers.values()):
            return {i: m.move() for i, m in self.layers.items()}
        return None


def build(arm, pairs, weights, xs, cfg):
    return Agent(arm, pairs, weights, xs, cfg)
