"""Document-level next-token metrics with bounded logit memory."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def score(head, hidden, ids, chunk=32):
    """hidden maps variant to [1,T,H], always includes teacher."""
    targets = ids.flatten()[1:]
    if not len(targets):
        raise ValueError("Need at least two tokens")
    acc = {k: torch.zeros(3, device=targets.device, dtype=torch.float64) for k in hidden}
    for offset in range(0,len(targets),chunk):
        block = slice(offset,min(offset+chunk,len(targets)))
        gold = targets[block]
        ref = F.log_softmax(head(hidden["teacher"][0,block]).float(),-1)
        for name,h in hidden.items():
            lp = ref if name=="teacher" else F.log_softmax(head(h[0,block]).float(),-1)
            acc[name][0] += F.nll_loss(lp,gold,reduction="sum")
            acc[name][1] += (ref.exp()*(ref-lp)).sum()
            acc[name][2] += (lp.argmax(-1)==gold).sum()
    return {k:dict(targets=len(targets),nll=v[0].item(),kl_sum=v[1].item(),correct=int(v[2]))
            for k,v in acc.items()}


def aggregate(rows):
    n = sum(r["targets"] for r in rows)
    return dict(targets=n,ppl=math.exp(sum(r["nll"] for r in rows)/n),
                kl=sum(r["kl_sum"] for r in rows)/n, accuracy=sum(r["correct"] for r in rows)/n)
