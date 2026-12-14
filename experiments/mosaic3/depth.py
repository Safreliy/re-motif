"""Exploratory four-stage blocks. Isolated from model.py and the GPU training code."""
import math

import torch
from torch import nn

if __package__:
    from .model import select
else:
    from model import select


class Deep(nn.Module):
    """A block has two serial L2s and one external route per placement.

    Levels 1/2/3 select eight independent row addresses, two L2 IDs or one L3 ID.
    A heterogeneous L2 optionally omits its second private hidden unit.
    """
    def __init__(self, level, mixed, seed, map_seed, library=None, W=64, L=2, K=16,
                 M=32, D=64, C=5):
        super().__init__()
        if level not in (1, 2, 3) or min(K,M,D) < 2 or W < 32 or W % 4:
            raise ValueError("level, dictionary size or width")
        self.level, self.mixed = level, mixed
        self.W, self.L, self.K, self.M, self.D, self.C = W,L,K,M,D,C
        self.T = len(map_seed)
        self.source = library is None
        gen = torch.Generator().manual_seed(seed)

        def sample(salt, *shape):
            return torch.stack([torch.randn(*shape, generator=torch.Generator().manual_seed(
                int(s) + salt)) for s in map_seed])

        def shared(key, shape, scale):
            if self.source:
                tensor = torch.randn(*shape, generator=gen)*scale
                setattr(self, key if key == "bank" else key+"_logits", nn.Parameter(tensor))
            else:
                v = library[key]
                expected = shape if key == "bank" else shape[:-1]
                if tuple(v.shape) != expected:
                    raise ValueError(key)
                self.register_buffer(key, v.detach().clone())

        shared("bank", (K,2), 1.3/math.sqrt(2))
        if level >= 2:
            shared("defs", (M,2,2,K), .1)
        if level >= 3:
            shared("pairs", (D,2,M), .1)
        if mixed:
            if level >= 2:
                shared("width", (M,2), .1)
            else:
                self.width_logits = nn.Parameter(.1*sample(47,L,W,2,2))
        shape = [(2,2,2,K), (2,M), (D,)][level-1]
        self.addr_logits = nn.Parameter(.1*sample(43,L,W,*shape))
        self.route_logits = nn.Parameter(.1*sample(29,L,W,4))
        self.head = nn.Parameter(sample(11,W,C)/math.sqrt(W))
        self.bias = nn.Parameter(torch.zeros(self.T,C))
        self.steps = [(1,2,4,8)[j%4] for j in range(L)]
        i = torch.arange(W)
        src = [torch.stack([(i+v)%W for v in (d, 2 if d == 1 else 1, W//4+1, W//2+1)],-1)
               for d in self.steps]
        self.register_buffer("src",torch.stack(src))

    def hard(self,key):
        return getattr(self,key+"_logits").argmax(-1) if hasattr(self,key+"_logits") else getattr(self,key)

    @torch.no_grad()
    def library(self):
        keys = []
        if self.level >= 2:
            keys.append("defs")
            if self.mixed:
                keys.append("width")
        if self.level == 3:
            keys.append("pairs")
        return dict(bank=self.bank.detach().clone(),**{k:self.hard(k).clone() for k in keys})

    def addresses(self):
        ids = self.hard("addr")
        l3 = ids if self.level == 3 else None
        l2 = self.hard("pairs")[ids] if self.level == 3 else ids if self.level == 2 else None
        rows = self.hard("defs")[l2] if self.level >= 2 else ids
        width = torch.ones_like(rows[...,0,0])
        if self.mixed:
            width = self.hard("width")[l2] if self.level >= 2 else self.hard("width")
        return rows, width+1, l2, l3

    def weights(self,tau,mode):
        # Each L2 table entry packs eight numbers. A width-1 entry zeros the
        # second row of the first primitive, so tanh(0) kills that private unit.
        if mode == "hard":
            rows,width,_,_ = self.addresses()
            u = self.bank[rows]
            gate = width-1
        else:
            p = select(self.addr_logits,tau,mode)
            if self.level == 1:
                u = p @ self.bank
            else:
                u = ((select(self.defs_logits,tau,mode) @ self.bank)
                     if self.source else self.bank[self.defs])
            gate = None
            if self.mixed:
                gate = (select(self.width_logits,tau,mode)[...,1]
                        if hasattr(self,"width_logits") else self.width)
        if self.mixed:
            mask = torch.ones_like(u)
            mask[...,0,1,:] = gate[...,None]
            u = u * mask
        if mode == "hard" or self.level == 1:
            return u
        dictionary = u.flatten(1)
        if self.level == 3:
            pairs = ((select(self.pairs_logits,tau,mode) @ dictionary)
                     if self.source else dictionary[self.pairs])
            dictionary = pairs.flatten(1)
        return (p @ dictionary).reshape(self.T,self.L,self.W,2,2,2,2)

    def forward(self,x,tau=1.,mode="ste"):
        weights = self.weights(tau,mode).flatten(3,4)
        routes = self.hard("route") if mode == "hard" else select(self.route_logits,tau,mode)
        for j,d in enumerate(self.steps):
            if mode == "hard":
                idx = self.src[j].expand(self.T,-1,-1).gather(-1,routes[:,j,:,None])
                other = x.gather(-1,idx.transpose(1,2).expand_as(x))
            else:
                other = sum(torch.roll(x,-s,-1)*routes[:,j,None,:,i]
                            for i,s in enumerate((d,2 if d==1 else 1,self.W//4+1,self.W//2+1)))
            z = torch.stack([x, other],-1)
            for k in range(4):
                z = torch.einsum("tnwi,twoi->tnwo",z,weights[:,j,:,k])
                if k < 3:
                    z = z.tanh()
            x = ((z[...,0]+torch.roll(z[...,1],d,-1))/math.sqrt(2)).tanh()
        return x @ self.head + self.bias[:,None]

    def penalty(self):
        if not self.source:
            return 0.
        # Marginal entropy per block placement, including all definition slots.
        def h(p):
            z = p.softmax(-1).reshape(-1,p.size(-1)).mean(0)
            return -(z*z.clamp_min(1e-12).log2()).sum()
        n = self.T*self.L*self.W
        bits = (8,2,1)[self.level-1]*h(self.addr_logits)
        if self.level >= 2:
            bits = bits + (4*self.M/n)*h(self.defs_logits)
        if self.level == 3:
            bits = bits + (2*self.D/n)*h(self.pairs_logits)
        if self.mixed:
            bits = bits + (2 if self.level == 1 else self.M/n)*h(self.width_logits)
        return .001*bits

    def bits(self):
        k,m,d = [(a-1).bit_length() for a in (self.K,self.M,self.D)]
        shared = dict(header=256,bank=self.K*64,
                      defs=self.M*(4*k+int(self.mixed)) if self.level >= 2 else 0,
                      pairs=self.D*2*m if self.level >= 3 else 0)
        n = self.W*self.L
        task = dict(labels=8*self.C,head=32*(self.W+1)*self.C,routes=2*n,
                    indices=n*(8*k+2*int(self.mixed),2*m,d)[self.level-1])
        return dict(shared=shared,task=task,total={str(t):sum(shared.values())+t*sum(task.values())
                                                   for t in (1,16,100)})
