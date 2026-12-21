"""A fixed packed DP path plus a jointly trained nonlinear residual dictionary."""
import torch
from torch.nn.functional import silu
from .bank import Bank


@torch.no_grad()
def regress(bank,x,common,base,random,bias=None):
    """Regress an initial private down onto common-input residuals."""
    g,u,d = base
    e,_,h = g.shape
    xx = x.to(g.dtype).expand(e,-1,-1)
    common.sub_((silu(xx@g.mT)*(xx@u.mT)@d.mT).transpose(0,1))
    if not random:
        xx = xx.float()
        z = silu(xx@bank.gate.view(e,-1,h).mT)*(xx@bank.up.view(e,-1,h).mT)
        cov = z.mT@z
        damp = cov.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1e-16)*.1
        cov.diagonal(dim1=1,dim2=2).add_(damp[:,None])
        target = common if bias is None else common-bias.float()
        bank.down.copy_(torch.linalg.solve(cov,z.mT@target.transpose(0,1)).reshape_as(bank.down))


@torch.no_grad()
def prepare(a,teacher,tr,dv,losses=None):
    from mosaic20.controls.local import plans, predict, cost, quant_budget, STEPS
    e,m,h = teacher[0].shape
    links = a.own//a.width + a.cross
    reserve = e*(2*h*(3*a.own+2*a.rank)+4*links)
    if getattr(a,'offset',0):
        reserve += e*h*2
    if a.blocks:
        reserve += (a.blocks-e)*6*h*a.own + 2*a.blocks
    if hasattr(a,'fixed'):
        assert len(a.fixed['bits'])==e and not getattr(a,'preserve',False)
        options = [(a.base,a.fixed['bits'])]
    elif losses is not None:
        from mosaic20.controls.local import solve
        options = solve(losses,a.budget-reserve)
    else:
        options = plans(teacher,tr,a.budget-reserve)
    bits = next(v for k,v in options if k==a.base)
    if getattr(a,'preserve',False):
        from mosaic20.controls.preserve import preserve
        assert a.base=='dp6' and losses is not None
        full = dict(solve(losses,a.full_budget))['dp6']
        bits = preserve(losses,full,a.budget-reserve)
        assert len(bits)==len(full) and all((b==q==0 or 2<=b<=q) for b,q in zip(bits,full))
    base = tuple(torch.zeros_like(w) for w in teacher)
    for q in sorted(set(bits)-{0}):
        ix = [j for j,b in enumerate(bits) if b==q]
        for i in range(0,len(ix),8):
            ids = ix[i:i+8]
            ws,_ = quant_budget(tuple(w[ids] for w in teacher),len(ids)*49152*cost(q),128,STEPS[q])
            for w,v in zip(base,ws):
                w[ids] = v
    def residual(data):
        x,ids,p,y = data
        out = torch.empty_like(y,dtype=torch.float,device=teacher[0].device)
        x,ids,p = [v.to(out.device) for v in (x,ids,p)]
        for xx,ii,yy,dst in zip(x.split(1024),ids.split(1024),y.split(1024),out.split(1024)):
            dst.copy_(yy)
            dst.sub_(predict(base,xx,ii))
        return x,ids,p,out
    rt,rd = residual(tr),residual(dv)
    def energy(data):
        x,ids,p,y = data
        return sum(torch.stack((yy.float().square().sum(),(pp[:,:,None]*yy.float()).sum(1).square().sum()))
                   for yy,pp in zip(y.split(1024),p.split(1024))).to(teacher[0].device)
    size = sum(49152*cost(b)+int(b>0) for b in bits)
    assert size+reserve<=a.budget
    return rt,rd,base,dict(bits=bits,base_bytes=size,reserve=reserve,base_nmse=(energy(rd)/energy(dv)).tolist())


class Hybrid(torch.nn.Module):
    def __init__(self,dp,bank):
        super().__init__()
        self.dp,self.bank = dp,bank

    def forward(self,x,ids,p):
        return (self.dp(x,ids,p).float()+self.bank(x,ids,p)).to(x.dtype)


@torch.no_grad()
def factory(change,i,source):
    from mosaic19.controls.packed import DPExperts
    state = torch.load(change['bank'],map_location='cuda',weights_only=True)
    bits = state.pop('bits')
    dp = DPExperts(zip(source.gate_up_proj.split(8),source.down_proj.split(8)),bits)
    if set(state)=={'bias'} or change.get('ablate')=='offset':
        from .offset import Offset
        return Hybrid(dp,Offset(state['bias'])).eval().requires_grad_(False)
    bank = Bank(**state).bfloat16()
    mode = change.get('ablate','none')
    if mode!='none':
        from .compact import foreign
        ext = foreign(bank)
        if mode=='off':
            bank.coeff.masked_fill_(ext,0.)
        elif mode=='perm':
            if hasattr(bank,'owners'):
                bank.coeff[ext] = bank.coeff[ext].roll(1)
            else:
                first = len(bank.gate)//len(bank.idx)
                bank.coeff[:,first:] = bank.coeff[:,first:].roll(1,0)
        elif mode=='no_offset':
            bank.bias.zero_()
        elif mode=='base':
            return dp
        else:
            raise ValueError(mode)
    return Hybrid(dp,bank).eval().requires_grad_(False)
