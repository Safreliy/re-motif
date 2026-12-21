"""Shared SwiGLU dictionary. Each parameter is physically stored once."""
import torch
from torch import nn
import torch.nn.functional as F


class Bank(nn.Module):
    def __init__(self, gate, up, down, idx, coeff, left=None, right=None, owners=None, bias=None):
        super().__init__()
        self.register_buffer("idx", idx.long())
        for key, val in zip(("gate","up","down","coeff"), (gate,up,down,coeff)):
            setattr(self, key, nn.Parameter(val.float()))

        if bias is not None:
            self.register_buffer('bias',bias)
        if owners is not None:
            self.register_buffer('owners',owners.long())
        if left is not None:
            self.left = nn.Parameter(left.float())
            self.right = nn.Parameter(right.float())

    def packed(self):
        return {k: v.detach().to(dtype=torch.int16 if k in ('idx','owners') else torch.bfloat16, copy=True)
                for k,v in self.state_dict().items()}

    def experts(self,x,ids,coeff=None):
        t,k = ids.shape
        j,c,h = self.gate.shape
        x = x.to(self.gate.dtype)
        mid = F.silu(x @ self.gate.flatten(0,1).T) * (x @ self.up.flatten(0,1).T)
        links = (self.coeff if coeff is None else coeff)[ids]
        mask = links.new_zeros(t,k,j).scatter(2,self.idx[ids],links)
        z = mid.view(t,1,j,c) * mask.to(mid.dtype).unsqueeze(-1)
        pred = (z.flatten(2) @ self.down.flatten(0,1)).float()
        if hasattr(self,'left'):
            latent = (x @ self.left.flatten(0,1).T).view(t,len(self.idx),-1)
            selector = F.one_hot(ids,num_classes=len(self.idx)).to(latent.dtype)
            pred = pred + ((latent[:,None]*selector[...,None]).flatten(2) @ self.right.flatten(0,1)).float()
        if hasattr(self,'bias'):
            pred = pred+self.bias[ids].float()
        return pred

    def forward(self,x,ids,weights):
        if torch.is_grad_enabled():
            return (self.experts(x,ids)*weights.unsqueeze(-1)).sum(1)
        return torch.cat([(self.experts(xx,ii)*ww.unsqueeze(-1)).sum(1)
                          for xx,ii,ww in zip(x.split(256),ids.split(256),weights.split(256))])


@torch.no_grad()
def initialize(teacher, x, width=16, own=80, cross=3, random=False):
    g,u,d = teacher
    e,m,h = g.shape
    assert own % width == 0 and cross <= (e-1)*(own//width)
    x = x.to(g.dtype).expand(e,-1,-1)
    z = F.silu(x @ g.mT) * (x @ u.mT)
    y = z @ d.mT
    score = z.float().square().mean(1)*d.float().square().sum(1)
    take = score.topk(own).indices.unsqueeze(-1).expand(-1,-1,h)
    params = [v.gather(1,take).reshape(-1,width,h) for v in (g,u,d.mT)]
    if random:
        params = [torch.randn_like(v.float())*v.float().std() for v in params]
    home = torch.arange(e*own//width,device=g.device).view(e,-1)
    other = torch.stack([home[:,i%home.size(1)].roll(i//home.size(1)+1 if cross>home.size(1) else i+1) for i in range(cross)],1) if cross else home[:,:0]
    idx = torch.cat((home,other),1)
    coeff = torch.ones_like(idx,dtype=torch.float)
    coeff[:,home.size(1):] = .1
    return Bank(*params,idx,coeff), y.transpose(0,1).float()


@torch.no_grad()
def link(bank,x,y,home,cap=0):
    """Score each foreign block by squared projection onto owner residual."""
    e,s = bank.idx.shape
    j,c,h = bank.gate.shape
    assert s>home and (not cap or cap*home>=s-home)
    dev = x.device
    x = x.float()
    owner = bank.idx[:,:home]
    mask = bank.coeff.new_zeros(e,j).scatter(1,owner,1.)
    dot = x.new_zeros(e,j)
    norm = x.new_zeros(j)
    for xx,yy in zip(x.split(8),y.split(8)):
        act = F.silu(xx@bank.gate.flatten(0,1).T)*(xx@bank.up.flatten(0,1).T)
        outputs = torch.bmm(act.view(len(xx),j,c).transpose(0,1),bank.down).flatten(1)
        err = yy.transpose(0,1).reshape(e,-1) - mask@outputs
        dot += err@outputs.T
        norm += outputs.square().sum(1)
    norm.clamp_min_(1e-20)
    score = dot.abs()/norm.sqrt()
    score.scatter_(1,owner,-1)
    if cap:
        # Assign in passes, one edge/expert/pass. Cap foreign fan-in.
        order = score.argsort(descending=True).cpu().tolist()
        assigned = [[] for _ in range(e)]
        left = [cap]*j
        for _ in range(s-home):
            for i in range(e):
                v = next((v for v in order[i] if v//home!=i and left[v] and v not in assigned[i]),None)
                if v is None:
                    raise ValueError("Increase foreign assignment cap")
                assigned[i].append(v)
                left[v] -= 1
        extra = torch.tensor(assigned,device=dev)
    else:
        extra = score.topk(s-home).indices
    bank.idx[:,home:] = extra
    bank.coeff[:,home:] = (dot/norm).gather(1,extra).clamp(-.5,.5)


def factory(change,i,source):
    state = torch.load(change['bank'],map_location='cuda',weights_only=True)
    return Bank(**state).bfloat16().eval().requires_grad_(False)


@torch.no_grad()
def stream_targets(teacher,base,x,step,group=8):
    """Fresh shared inputs per step, covering every expert once per cycle."""
    e = len(teacher[0])
    assert e%group==0
    start = (step*group)%e
    ids = torch.arange(start,start+group,device=x.device).expand(len(x),group)
    def run(weights):
        g,u,d = [w[start:start+group] for w in weights]
        xx = x.to(g.dtype).expand(group,-1,-1)
        y = (F.silu(xx@g.mT)*(xx@u.mT))@d.mT
        return y.transpose(0,1).float()
    target = run(teacher)
    if base is not None:
        target.sub_(run(base))
    return ids,target
