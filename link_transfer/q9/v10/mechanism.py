"""Direct Q8 row codebooks. Training requires q8_policy, decoding only q8."""
import struct
import torch
import torch.nn.functional as F
from torch import nn
import q8
from q8 import BF, require

HEADER = struct.Struct('<4s6H')
SIZES = {'gate': 8, 'both': 24}
ARMS = ('A','B','C','C_stay','C_rand','D','D_rand','D_hold','D_split','D_active')
ALIASES = dict(C_tied='C_stay', C_random='C_rand', D_random='D_rand')


def budget(cfg):
    codec = cfg.get('codec','gate')
    name = codec.removesuffix('_reinvest')
    if name in VQ:
        rows,channels = VQ[name]
        n = rows//TILE
        k = vector_size(channels)
        overhead = rows*channels*128
    else:
        n,k,overhead = 3072,SIZES[name],0
    live = n
    if name != codec:
        arm = ALIASES.get(cfg['arm'],cfg['arm'])
        live -= {'B':n//4,'C_stay':n//4,'D_active':n//8}[arm]
    return 196608 - HEADER.size - 2*n - live*2*k - overhead


def lookup(code, high):
    return (code >> high.byte()[:,None]).long()


def decode(code, index, offset, scale, centroids):
    c = code.float()
    if centroids.shape[1]:
        c = c + centroids.to(BF).float().gather(1,index)
    return (offset.float()[...,None] + scale.float()[...,None]*c.view(len(c),-1,64)).view_as(code).to(BF)


def read(f,i,device):
    magic, layer, n, width, k, live, high = HEADER.unpack(f.read(HEADER.size))
    if magic==b'QVQ1':
        require(layer==i and 0<n<=3072 and 0<width<=1024 and width%64==n%8==0,'VQ dimensions')
        return vq_read(f,i,n,width,k,live,high,device)
    require(magic == b'QLT1' and i == layer and k in SIZES.values(), 'bad LUT header')
    require(0 < n <= 3072 and 0 < width <= 1024 and n%8 == width%64 == 0, 'LUT shape')
    require(n//2 <= live <= n, 'bank size')
    pair = q8.Pair.read(f,'mixed',n,width,device)
    require(int(pair.mask.sum()) == high, 'mask mismatch')
    owner = q8.read_tensor(f,(n,),device,torch.int16).long()
    require(owner.min() >= 0 and owner.max() < live and owner.unique().numel()==live,'bad owner')
    bank = q8.read_tensor(f,(live,k),device)
    require(bank.isfinite().all(), 'invalid LUT')
    lut = bank.index_select(0,owner)
    return tuple(decode(q.code,lookup(q.code,m),q.offset,q.scale,t)
                 for q,m,t in zip((pair.gate,pair.up),pair.mask,(lut[:,:8],lut[:,8:])))


class Projection(nn.Module):
    def __init__(self,q,high,k,teacher,importance):
        super().__init__()
        self.q, self.k = q,k
        self.a = q.offset.float()
        self.b = q.scale.float()
        self.da = nn.Parameter(torch.zeros_like(self.a))
        self.db = nn.Parameter(torch.zeros_like(self.b))
        self.index = lookup(q.code,high) if k else None
        if k:
            # Shrink small bins towards zero. Residual in units of a local quantization step.
            r = ((teacher.float()-q.decode().float()).view(len(high),-1,64) /
                 self.b.clamp_min(1e-9)[...,None]).view_as(teacher)
            def group(v):
                return v.new_zeros(len(v),k).scatter_add_(1,self.index,v)
            w = importance.expand_as(r)
            self.init = (group(w*r)/(group(w)+8.)).clamp(-.35,.35)
        else:
            self.init = self.a[:,:0]

    def affine(self):
        return (self.a+self.b*self.da).to(BF), (self.b*(1+self.db/8)).to(BF)

    def forward(self,t):
        return decode(self.q.code,self.index,*self.affine(),t)

    def quant(self):
        return q8.Quant(self.q.code,*self.affine())

    def compensate(self,ids,t,target,importance):
        # Regress new local coordinates onto old decoded weights for each 64-group.
        if not self.k:
            return
        c = self.q.code[ids].float()+t.to(BF).float().gather(1,self.index[ids])
        c,y = c.view(len(ids),-1,64),target.float().view(len(ids),-1,64)
        w = importance.view(1,-1,64)
        w = w/w.sum(-1,keepdim=True)
        mu,avg = (w*c).sum(-1),(w*y).sum(-1)
        z = c-mu[...,None]
        b = self.b[ids].clamp_min(1e-9)
        slope = (w*z*(y-avg[...,None])).sum(-1)/(w*z.square()).sum(-1).clamp_min(1e-8)
        slope = (slope/b).clamp(.75,1.25)*b
        self.da[ids] = (avg-slope*mu-self.a[ids])/b
        self.db[ids] = 8*(slope/b-1)


class Layer(nn.Module):
    def __init__(self,i,pair,weights,x,k):
        super().__init__()
        require(pair.mode == 'mixed','need a mixed pair')
        self.i,self.mask = i,pair.mask
        self.n,self.width = pair.gate.code.shape
        self.k = k
        self.ids = torch.arange(self.n,device=x.device)
        self.owner = self.ids.clone()
        self.links = self.ids[:0].reshape(0,2)
        self.previous = None
        self.x = x.reshape(-1,self.width)[:256].float()
        self.down = weights[2].float().T.contiguous()
        v = self.x.square().mean(0)
        self.importance = v/v.mean().clamp_min(1e-12)+.01
        self.g = Projection(pair.gate,self.mask[0],8,weights[0],self.importance)
        self.u = Projection(pair.up,self.mask[1],k-8,weights[1],self.importance)
        self.bank = nn.Parameter(torch.cat((self.g.init,self.u.init),1))
        self.high = int(self.mask.sum())
        self.tap = None

    def forward(self):
        t = self.bank.index_select(0,self.owner)
        if t.requires_grad:
            t.retain_grad()
            self.tap = t
        return self.g(t[:,:8]), self.u(t[:,8:])

    def product(self,weights):
        gate,up = weights
        return F.silu(self.x@gate.float().T)*(self.x@up.float().T)

    def stats(self):
        n,k,l = self.n,self.k,len(self.links)
        extra = HEADER.size+n//4+self.high*self.width//8+2*n+2*k*(n-l)

        return dict(layer=self.i, within_cap=extra<=196608, clients=n, atoms=n-l, shared_clients=2*l,
                    clients_per_atom=n/(n-l), k=k, high_rows=self.high,
                    represented=n*self.width*(1+(k>8)), target=2*n*self.width,
                    shared=2*l*self.width*(1+(k>8)), exceptions=0,
                    header=HEADER.size, address_bytes=2*n, lut_bytes=2*k*(n-l),
                    extra=extra, pair_bytes=n*self.width+extra)

    def write(self,f):
        active,inverse = self.owner.unique(sorted=True,return_inverse=True)
        require(len(active)==self.n-len(self.links),'dead atom accounting')
        start = f.tell()
        require(self.stats()['within_cap'],'export overspend')
        f.write(HEADER.pack(b'QLT1',self.i,self.n,self.width,self.k,len(active),self.high))
        q8.Pair('mixed',self.mask,self.g.quant(),self.u.quant()).write(f)
        q8.write_tensor(f,inverse.to(torch.int16))
        q8.write_tensor(f,self.bank[active].to(BF))
        require(f.tell()-start==self.stats()['pair_bytes'],'pair ledger mismatch')

    def damage(self,old,pairs):
        # Squared output change after W_down, exact for each simultaneous two-row edit.
        ids = pairs.flatten()
        diff = self.product(tuple(w[ids] for w in self()))-old[:,ids]
        a,b = diff.view(len(diff),-1,2).unbind(-1)
        p,q = self.down[pairs].unbind(1)
        return ((a*a).sum(0)*(p*p).sum(1)+(b*b).sum(0)*(q*q).sum(1)
                +2*(a*b).sum(0)*(p*q).sum(1)).clamp_min(0)

    def fuse(self,pairs,apply):
        require(pairs.flatten().unique().numel()==2*len(pairs),'non-disjoint')
        ids = pairs.flatten()
        left,right = pairs.T
        weights = self()
        prod = self.product(weights)
        old = self.bank[ids].clone()
        params = [self.g.da,self.g.db,self.u.da,self.u.db]
        prior = [p[ids].clone() for p in params]
        owner = self.owner[ids].clone()
        # Relative output energy determines the common point in normalized coordinates.
        energy = prod[:,ids].square().mean(0)*self.down[ids].square().sum(1)
        alpha = (energy+1e-12).sqrt().view(-1,2)
        alpha = alpha/alpha.sum(1,keepdim=True)
        t = self.bank[self.owner[ids]].reshape(-1,2,self.k)
        self.bank[left] = (t*alpha[...,None]).sum(1)
        self.owner[left] = left
        self.owner[right] = left
        raw = self.damage(prod,pairs)
        lut = self.bank[self.owner[ids]]
        self.g.compensate(ids,lut[:,:8],weights[0][ids],self.importance)
        self.u.compensate(ids,lut[:,8:],weights[1][ids],self.importance)
        trial = self.damage(prod,pairs)
        take = (trial<raw).repeat_interleave(2)
        for p,orig in zip(params,prior):
            p[ids] = torch.where(take[:,None],p[ids],orig) if apply else orig
        if apply:
            self.links = self.previous = pairs
        else:
            self.bank[ids] = old
            self.owner[ids] = owner
        return dict(raw_sse=float(raw.sum()),best_sse=float(torch.minimum(raw,trial).sum()),
                    compensated=int((trial<raw).sum()), trials=2*len(pairs))

    def features(self,w):
        return self.product(w).T

    def probe_rows(self,j):
        return self.ids==j

    def split(self,pairs):
        left,right = pairs.T
        require(torch.equal(self.owner[right],left),'non-parent')
        before = self()
        self.bank[right] = self.bank[left]
        self.owner[right] = right
        self.links = self.links[~torch.isin(self.links[:,1],right)]
        after = self()
        require(all(torch.equal(x,y) for x,y in zip(before,after)),'split drift')
        # Perturb a real clone, verify all decoded rows, then roll it back.
        j = right[:1]
        saved = self.bank[j].clone()
        self.bank[j] += 1.
        changed = torch.stack([(x!=y).any(1) for x,y in zip(before,self())])
        self.bank[j] = saved
        require(torch.equal(changed.any(0),self.probe_rows(j)),'clone isolation')
        require(all(torch.equal(x,y) for x,y in zip(before,self())),'probe rollback')
        return dict(exact=True,isolated=int(j.item()))

    def event(self,arm,phase,seed):
        import q8_policy as policy
        grad = None if phase == 0 else self.tap.grad
        require(phase == 0 or grad is not None,'missing client gradients before event')
        seed = seed + 1009*self.i + phase*100003
        n = self.n//4
        if phase in (0,1,4):
            active = (arm=='B' if phase==0 else
                      arm.startswith('D') or (phase==1 and arm.startswith('C')))
            mode = ('sham' if not active else 'random' if arm.endswith('_rand') else
                    'hold' if phase==4 and arm=='D_hold' else 'ranked')
            w = self()
            features = torch.cat([F.normalize(self.features(w),dim=1),
                                  F.normalize(self.down,dim=1)],1)
            edges,policy_log = policy.pairs(features,grad,n,seed,mode,self.previous)
            if active:
                require(len(self.links)==0,'overlap')
            changes = self.fuse(edges,active)
            self.proposed = edges
            action = 'merge'
        else:
            partial = phase in (2,5)
            active = ((arm.startswith('D') and not (phase==6 and arm=='D_active'))
                      or (phase==3 and arm in ('C','C_rand')))
            mode = ('sham' if not active else 'random' if arm in ('D_rand','D_split') else 'ranked')
            pool = self.links if active else self.proposed
            edges,policy_log = policy.split_order(pool,grad,n//2 if partial else len(pool),seed,mode)
            changes = self.split(edges) if active else {}
            action = 'split' if partial else 'release'
        return dict(action=action if active else 'sham_'+action,policy=policy_log,
                    edges=edges.tolist() if active else [],
                    births=len(edges) if active and action!='merge' else 0,
                    deaths=len(edges) if active and action=='merge' else 0,
                    after=self.stats(),**changes)



# VQ format. Each client comprises four aligned SwiGLU rows. No old codes,
# offsets or scales are retained for the rows replaced in each projection.
TILE = 4
VQ = {'vq':(384,1),'vq_both':(384,2),'vq_wide':(768,1)}
DEPTHS = ((4,4),(4,6))


def vector_size(channels):
    return sum(2*(2**a+2**b) for a,b in DEPTHS[:channels])


def vq_rows(mask,rows):
    # A deterministic subset of unpromoted rows, identifiable from paid mask alone.
    index = (~mask.any(0)).nonzero().flatten()[:rows]
    require(len(index)==rows,'insufficient baseline rows')
    keep = torch.ones_like(mask[0])
    keep[index] = False
    return index,keep


def atoms(t,idx):
    # Address two different learned 2D tables per short vector.
    return sum(table.gather(1,j.long().unsqueeze(-1).expand(-1,-1,2))
               for table,j in zip((t[:,:32].reshape(len(t),16,2),
                                   t[:,32:].reshape(len(t),-1,2)),idx))


def complex_apply(z,c):
    a,b = c.to(BF).float().reshape(-1,1,2).unbind(-1)
    x,y = z.view(-1,32,2).unbind(-1)
    return torch.stack((x*a-y*b,x*b+y*a),-1)


def synthesize(t,idx,c,width):
    z = atoms(t.to(BF).float(),idx)
    return complex_apply(z,c).reshape(-1,width).to(BF)


def vq_read(f,layer,n,width,rows,channels,live,device):
    require((rows,channels) in VQ.values() or n<3072,'VQ layout')
    require(channels in (1,2) and 0<rows<n and rows%(8*TILE)==0,'VQ size')
    clients = rows//TILE
    require(clients//2<=live<=clients,'VQ capacity')
    mask = q8.bitread(f,(2,n),device).bool()
    selected,keep = vq_rows(mask,rows)
    owner = q8.read_tensor(f,(clients,),device,torch.int16).long()
    require(owner.min()>=0 and owner.max()<live and owner.unique().numel()==live,'VQ map')
    bank = q8.read_tensor(f,(live,vector_size(channels)),device)[owner]
    out = []
    for j in range(2):
        if j>=channels:
            out.append(q8.read_quant(f,mask[j],3+j,width).decode())
            continue
        rest = q8.read_quant(f,mask[j,keep],3+j,width).decode()
        coeff = q8.read_tensor(f,(rows,width//64,2),device)
        shape = clients,TILE*width//2
        ids = [sum(q8.bitread(f,shape,device)<<b for b in range(depth)) for depth in DEPTHS[j]]
        mat = rest.new_empty((n,width))
        mat[keep] = rest
        mat[selected] = synthesize(bank[:,vector_size(j):vector_size(j+1)],ids,coeff,width)
        out.append(mat)
    return tuple(out)


def complex_fit(z,target):
    x,y = z.reshape(-1,32,2).unbind(-1)
    u,v = target.float().reshape(-1,32,2).unbind(-1)
    denom = (x*x+y*y).sum(-1).clamp_min(1e-12)
    return torch.stack(((x*u+y*v).sum(-1),(x*v-y*u).sum(-1)),1)/denom[:,None]


def vector_init(w,j,importance):
    # Construct from BF16 only. Four orientations, weighted hard decode selection.
    a,b = DEPTHS[j]
    side = 2**(b//2)
    levels = 4*side
    width = w.shape[1]
    target = w.float().view(-1,32,2)
    iw = importance.repeat(len(w)).view_as(target)
    x,y = target.unbind(-1)
    best = torch.full_like(x[:,0],float('inf'))
    for cosine,sine in ((1.,0.),(.92387953,.38268343),(.70710678,.70710678),(.38268343,.92387953)):
        p = torch.stack((cosine*x+sine*y,cosine*y-sine*x),2)
        absmax = p.abs().amax((1,2),keepdim=True).clamp_min(1e-9)
        for clip in (1.,.94):
            ix = ((p/(clip*absmax)+1)*((levels-1)/2)).round().clamp(0,levels-1)
            z = (ix-(levels-1)/2)/side
            c = complex_fit(z,target).to(BF)
            score = ((complex_apply(z,c).to(BF).float()-target).square()*iw).sum((1,2))
            if cosine==1. and clip==1.:
                chosen,coef = ix,c
            take = score<best
            best = torch.minimum(score,best)
            chosen = torch.where(take[:,None,None],ix,chosen)
            coef = torch.where(take[:,None],c,coef)
    n = len(w)//TILE
    code = chosen.long().view(n,-1,2)
    indices = tuple(r[...,0]*s+r[...,1] for r,s in ((code//side,4),(code%side,side)))
    def grid(size):
        line = torch.arange(size,device=w.device).float()-(size-1)/2
        return torch.cartesian_prod(line,line)
    bank = torch.cat((grid(4),grid(side)/side)).expand(n,-1,-1).clone()
    # Residual means with shrinkage toward the lattice ensure consistent addresses
    # across clients while allowing each of them to start from a different bank.
    r,s = coef.float().unbind(-1)
    den = (r*r+s*s).clamp_min(1e-15)[:,None]
    ideal = torch.stack(((x*r[:,None]+y*s[:,None])/den,(y*r[:,None]-x*s[:,None])/den),2)
    for k,index in enumerate(indices):
        err = ideal.view(n,-1,2)-atoms(bank.flatten(1),indices)
        slots = bank[:,:16] if k==0 else bank[:,16:]
        key = index.unsqueeze(2).expand_as(err)
        acc = torch.zeros_like(slots).scatter_add_(1,key,err)
        count = torch.zeros_like(slots).scatter_add_(1,key,torch.ones_like(err))
        slots.add_((acc/(count+16)).clamp(-.25/side,.25/side))
    coeff = complex_fit(atoms(bank.to(BF).float().flatten(1),indices),target)
    return bank.flatten(1),indices,coeff.view(len(w),width//64,2)


class Vectors(Layer):
    def __init__(self,i,pair,weights,x,codec,rows_override=None):
        nn.Module.__init__(self)
        self.i,self.mask = i,pair.mask
        rows,self.channels = VQ[codec]
        self.rows = rows_override or rows
        self.total,self.width = pair.gate.code.shape
        self.n = self.rows//TILE
        self.selected,self.keep = vq_rows(self.mask,self.rows)
        self.ids = torch.arange(self.n,device=x.device)
        self.owner = self.ids.clone()
        self.links = self.ids[:0].reshape(0,2)
        self.previous = self.tap = None
        self.x = x.reshape(-1,self.width)[:256].float()
        self.d = weights[2].float().T[self.selected]
        self.down = self.d.reshape(self.n,-1)
        v = self.x.square().mean(0)
        importance = v/v.mean().clamp_min(1e-12)+.01
        self.high = int(self.mask.sum())
        self.rest = nn.ModuleList()
        self.coords = nn.ParameterList()
        self.base,self.norm,self.indices,banks = [],[],[],[]
        for j,q in enumerate((pair.gate,pair.up)):
            if j<self.channels:
                t,idx,c = vector_init(weights[j][self.selected],j,importance)
                banks.append(t)
                self.indices.append(idx)
                self.base.append(c)
                self.norm.append(c.norm(dim=2,keepdim=True))
                self.coords.append(nn.Parameter(torch.zeros_like(c)))
                q = q8.Quant(q.code[self.keep],q.offset[self.keep],q.scale[self.keep])
            self.rest.append(Projection(q,None,0,None,None))
        self.bank = nn.Parameter(torch.cat(banks,1))

    def coeff(self,j):
        return (self.base[j]+self.norm[j]*self.coords[j]).to(BF)

    def forward(self):
        t = self.bank.index_select(0,self.owner)
        if t.requires_grad:
            t.retain_grad()
            self.tap = t
        out = []
        for j,p in enumerate(self.rest):
            rest = p.quant().decode()
            if j<self.channels:
                z = synthesize(t[:,vector_size(j):vector_size(j+1)],self.indices[j],self.coeff(j),self.width)
                w = rest.new_empty((self.total,self.width))
                w[self.keep],w[self.selected] = rest,z
                out.append(w)
            else:
                out.append(rest)
        return tuple(out)

    def product(self,weights):
        g,u = (w[self.selected].float() for w in weights)
        return F.silu(self.x@g.T)*(self.x@u.T)

    def features(self,w):
        return self.product(w).reshape(len(self.x),self.n,TILE).transpose(0,1).flatten(1)

    def damage(self,prod,pairs):
        delta = (self.product(self())-prod).view(len(self.x),self.n,TILE)
        h = delta[:,pairs].permute(1,0,2,3).flatten(2)
        d = self.d.view(self.n,TILE,-1)[pairs].flatten(1,2)
        # Evaluate exact within-pair output error without materializing token x hidden per pair.
        return ((h.transpose(1,2)@h)*(d@d.transpose(1,2))).sum((1,2)).clamp_min(0)

    def fuse(self,pairs,apply):
        ids = pairs.flatten()
        left,right = pairs.T
        weights = self()
        prod = self.product(weights)
        old = self.bank[ids].clone()
        owner = self.owner[ids].clone()
        energy = (prod.square().mean(0)*self.d.square().sum(1)).view(self.n,TILE).sum(1)
        alpha = (energy[pairs]+1e-12).sqrt()
        t = self.bank[self.owner[pairs]]
        self.bank[left] = (t*(alpha/alpha.sum(1,keepdim=True))[...,None]).sum(1)
        self.owner[left] = left
        self.owner[right] = left
        raw = self.damage(prod,pairs)
        prior = [p.clone() for p in self.coords]
        for j,p in enumerate(self.coords):
            b = self.bank[self.owner,vector_size(j):vector_size(j+1)].to(BF).float()
            z = atoms(b,self.indices[j])
            c = complex_fit(z,weights[j][self.selected]).view_as(p)
            p.copy_((c-self.base[j])/self.norm[j].clamp_min(1e-12))
        trial = self.damage(prod,pairs)
        take = torch.zeros(self.n,device=ids.device,dtype=torch.bool)
        take[ids] = (trial<raw).repeat_interleave(2)
        for p,orig in zip(self.coords,prior):
            p.copy_(torch.where(take.repeat_interleave(TILE)[:,None,None],p,orig) if apply else orig)
        if apply:
            self.links = self.previous = pairs
        else:
            self.bank[ids] = old
            self.owner[ids] = owner
        return dict(raw_sse=float(raw.sum()),best_sse=float(torch.minimum(raw,trial).sum()),
                    compensated=int((trial<raw).sum()),trials=2*len(pairs))

    def probe_rows(self,j):
        return torch.isin(torch.arange(self.total,device=j.device),self.selected.reshape(self.n,TILE)[j])

    def stats(self):
        n,k,l = self.n,vector_size(self.channels),len(self.links)
        extra = HEADER.size+self.total//4+(self.high+self.channels*self.rows)*self.width//8+2*n+2*k*(n-l)
        replaced = self.channels*self.rows*self.width
        return dict(layer=self.i,clients=n,atoms=n-l,shared_clients=2*l,clients_per_atom=n/(n-l),
                    represented=replaced,target=2*self.total*self.width,shared=2*l*TILE*self.width*self.channels,
                    exceptions=0,replaced_rows=self.rows,channels=self.channels,legacy_bytes_replaced=0,
                    header=HEADER.size,address_bytes=2*n,bank_bytes=2*k*(n-l),
                    coeff_bytes=replaced//16,index_bytes=self.rows*self.width*(4 if self.channels==1 else 9)//8,
                    high_rows=self.high,extra=extra,pair_bytes=self.total*self.width+extra,within_cap=extra<=196608)

    def write(self,f):
        active,inverse = self.owner.unique(sorted=True,return_inverse=True)
        require(len(active)==self.n-len(self.links) and self.stats()['within_cap'],'VQ export')
        start = f.tell()
        f.write(HEADER.pack(b'QVQ1',self.i,self.total,self.width,self.rows,self.channels,len(active)))
        q8.write_tensor(f,q8.bitpack(self.mask))
        q8.write_tensor(f,inverse.to(torch.int16))
        q8.write_tensor(f,self.bank[active].to(BF))
        for j,p in enumerate(self.rest):
            mask = self.mask[j,self.keep] if j<self.channels else self.mask[j]
            q8.write_quant(f,p.quant(),mask,3+j)
            if j<self.channels:
                q8.write_tensor(f,self.coeff(j))
                for index,depth in zip(self.indices[j],DEPTHS[j]):
                    for b in range(depth):
                        q8.write_tensor(f,q8.bitpack((index>>b)&1))
        require(f.tell()-start==self.stats()['pair_bytes'],'VQ byte ledger')


class Agent(nn.Module):
    def __init__(self,arm,pairs,weights,xs,cfg):
        super().__init__()
        self.arm = ALIASES.get(arm,arm)
        require(self.arm in ARMS and cfg['steps']>=8,'arm or steps')
        self.seed,self.lr = cfg['seed'],cfg.get('lr',.002)
        self.phases = {j*cfg['steps']//8:j for j in range(7)}
        codec = cfg.get('codec','gate').removesuffix('_reinvest')
        self.layers = nn.ModuleDict({str(i):Vectors(i,p,weights[i],xs[i],codec) if codec in VQ else
                                     Layer(i,p,weights[i],xs[i],SIZES[codec])
                                     for i,p in pairs.items()})

    def param_groups(self):
        return [dict(params=list(self.parameters()),lr=self.lr)]

    def weights(self,i):
        return self.layers[str(i)]()

    @torch.no_grad()
    def event(self,step,opt):
        # Caller resets optimizer state for all arms (including mixed) after phases 1..6.
        if step in self.phases:
            phase = self.phases[step]
            return dict(step=step,phase=phase,layers={
                i:m.event(self.arm,phase,self.seed) for i,m in self.layers.items()})

    @torch.no_grad()
    def write(self,f,i):
        self.layers[str(i)].write(f)

    def stats(self):
        return {i:m.stats() for i,m in self.layers.items()}


def build(arm,pairs,weights,xs,cfg):
    return Agent(arm,pairs,weights,xs,cfg)
