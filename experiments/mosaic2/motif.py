"""Hard discrete inference, soft relaxation and straight-through training."""
import math
import torch
from torch import nn
from .graph import Graph


def init(shape,seed,gain,fans):
    bound = math.sqrt(1.5)*gain
    w = torch.empty(shape).uniform_(-bound,bound,generator=torch.Generator().manual_seed(seed))
    return w*(2/torch.tensor(fans)).sqrt()


class Mosaic(nn.Module):
    def __init__(self,geometry,width,depth,k,tasks,mode,seed,bank=None,gain=1.5,
                 *,address='tile',layout_seed=0,map_seed=None):
        super().__init__()
        self.mode,self.address,self.k = mode,address,k
        self.config = dict(geometry=geometry,width=width,depth=depth,k=k,address=address,
                           layout_seed=layout_seed,mode=mode)
        g = self.graph = Graph(geometry,width,depth,'tile' if address=='patch' else address,layout_seed)
        if address=='patch':
            if geometry not in ('B','A','C','dilate','skip','bridge','perm') or g.E%8:
                raise ValueError('patch needs pairs of 2x2 placements')
            g.S += g.E//8
        if mode=='independent':
            self.weights = nn.Parameter(init((tasks,g.E),seed,gain,[g.fans[i] for i in g.coefficients]))
            return
        if mode=='transfer':
            self.register_buffer('bank',bank.detach().reshape(1,k,g.D).clone())
        elif mode in ('source','random','joint'):
            w = init((tasks if mode=='joint' else 1,k,g.D),seed,gain,g.fans)
            if mode=='random':
                self.register_buffer('bank',w)
            else:
                self.bank = nn.Parameter(w)
        else:
            raise ValueError(mode)
        if map_seed is None:
            map_seed = seed+1
        def rand(n,s):
            size = g.S*k + (g.E if address=='patch' else 0)
            return torch.randn(n,size,generator=torch.Generator().manual_seed(int(s)))*.1
        if isinstance(map_seed,int):
            logits = rand(tasks,map_seed)
        else:
            if len(map_seed)!=tasks:
                raise ValueError('one map seed per task')
            logits = torch.cat([rand(1,s) for s in map_seed])
        if address=='patch':
            logits,routes = logits.split([g.S*k,g.E],1)
            self.routes = nn.Parameter(routes.reshape(tasks,-1,8).to(self.bank))
        self.logits = nn.Parameter(logits.reshape(tasks,g.S,k).to(self.bank))

    def indices(self):
        if self.mode=='independent':
            return None
        ids = self.logits.argmax(-1)
        if self.address=='patch':
            ids = torch.cat([ids,self.routes.argmax(-1)],1)
        return ids

    def effective_slots(self,indices):
        """A patch selects one scalar among every eight consecutive edges."""
        g = self.graph
        if self.address!='patch':
            return g.slot
        r = self.routes.size(1)
        pos = torch.arange(r,device=indices.device)
        return g.slot.expand(len(indices),-1).scatter(
            1,8*pos+indices[:,g.S:],(g.P+pos).expand(len(indices),-1))

    def decode(self,indices):
        if self.mode=='independent':
            return self.weights
        g = self.graph
        slots = self.effective_slots(indices)
        ids = (indices.index_select(1,slots) if slots.ndim==1 else indices.gather(1,slots))
        if len(self.bank)==1:
            return self.bank[0][ids,g.coord]
        return self.bank[torch.arange(len(ids),device=ids.device)[:,None],ids,g.coord]

    @staticmethod
    def probability(z,tau,selection):
        probs = (z/tau).softmax(-1)
        if selection=='ste':
            hard = torch.zeros_like(probs).scatter_(-1,z.argmax(-1,keepdim=True),1.)
            probs = hard+(probs-probs.detach())
        return probs

    def forward(self,x,tau=1.,selection='ste'):
        if selection=='hard' or self.mode=='independent':
            return self.graph(x,self.decode(self.indices()))
        if selection not in ('soft','ste'):
            raise ValueError(selection)
        g = self.graph
        blocks = self.probability(self.logits,tau,selection) @ self.bank
        flat = blocks[:,g.slot,g.coord]
        if self.address=='patch':
            gate = self.probability(self.routes,tau,selection).flatten(1)
            alt = blocks[:,g.P:].repeat(1,1,2).flatten(1)
            flat = flat*(1-gate)+alt*gate
        return g(x,flat)

    def cost(self):
        g = self.graph
        free = self.mode=='independent'
        parts = dict(indices=0 if free else g.S*(self.k-1).bit_length(),shape=0,route=3*g.E//8 if not free and self.address=="patch" else 0)
        return dict(map_bits=sum(parts.values()),map_breakdown=parts,
                    bank_bits=0 if free else 32*self.k*g.D,
                    params=g.E if free else self.k*g.D,mac=g.E)

    @torch.no_grad()
    def export(self,task=0):
        ids = self.indices()
        spec = self.graph.spec()
        if self.address=='patch' and ids is not None:
            spec['slots'] = self.effective_slots(ids)[task].tolist()
        return dict(graph=spec,config=self.config,
                    weights=self.decode(ids)[task].tolist(),
                    bank=None if ids is None else self.bank[task%len(self.bank)].tolist(),
                    indices=None if ids is None else ids[task].tolist())
