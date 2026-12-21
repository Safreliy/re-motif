"""Rank private blocks by attainable routed SSE decrease on train only."""
import torch
from torch.nn.functional import silu


@torch.no_grad()
def scores(bank,tr,bias=None,batch=512):
    """Score each initialized source block, assuming one per expert.

    For routing coefficient p, compare target r and r-B_i.
    This is diagonal in assignments, ignoring cross terms in mixture SSE.
    No fitted parameters or persistent tensors are added.
    """
    x,ids,p,residual = tr
    e,c,h = bank.gate.shape
    assert e==len(bank.idx) and x.shape[1]==h
    score = torch.zeros(e,dtype=torch.float64,device='cpu')
    for i in range(0,len(x),batch):
        a = x[i:i+batch].float()
        j = ids[i:i+batch].long()
        v = residual[i:i+batch].to(device=a.device,dtype=torch.float32)
        if bias is not None:
            v = v-bias[j].float()
        z = silu(a@bank.gate.float().flatten(0,1).T)*(a@bank.up.float().flatten(0,1).T)
        mid = z.view(len(a),e,c)[torch.arange(len(a),device=j.device)[:,None],j]
        pred = torch.bmm(mid.reshape(-1,1,c),bank.down.float()[j.flatten()]).view_as(v)
        decrease = (pred*(2*v-pred)).sum(-1)*p[i:i+batch].float().square()
        score.scatter_add_(0,j.flatten().cpu(),decrease.flatten().double().cpu())
    assert torch.isfinite(score).all()
    return score.to(x.device)
