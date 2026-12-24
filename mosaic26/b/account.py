"""Unique parameter counts and per-token forward matrix FLOPs.

Includes all dense masked multiplies. SDPA is ideal triangular. Active counts
exclude zero-gated private experts and unselected recipes. Active A deltas
depend on the routed pair, so return bounds over masks with <=12 edits/layer.
"""
import json
from .model import LM
import torch


def account(kind,d=512,layers=10,length=256,depth=2,link='sum',transfer=False,reuse=True,scale=38,halves=False):
    cfg=locals().copy()
    with torch.device('meta'):
        model=LM(**cfg)
    params=sum(p.numel() for p in model.parameters())
    buffers=sum(b.numel()*b.element_size() for b in model.buffers())
    ff=model.blocks[0].ff
    routed=hasattr(ff,'router')
    w=ff.up.out_features
    private=w-getattr(ff,'shared',0) if routed else 0
    recipe=48 if hasattr(ff,'recipe') else 0
    reserve=48 if hasattr(ff,'spec') else 0
    node=0
    if hasattr(ff,'node'):
        u=ff.node.in_features
        node=u*u
        if transfer is True or str(transfer).endswith('_aligned'):
            node+=4*u*min(8,u)
    inactive=private*d+recipe//2+reserve
    low=params-(length-1)*d-inactive*layers
    core=4*d*d+4*d*routed+(length+1)*d
    total=core+2*d*w+depth*node
    ideal=total-private*d
    if recipe and not reuse:
        total+=d*(w-private)+depth*node
    def flops(cost):
        return 2*(256*d+layers*cost)
    return dict(config=cfg,params=params,buffers_bytes=buffers,
                reserve=layers*reserve,active_min=low,
                active_max=low+layers*(12 if reserve else 0),
                executed=flops(total),ideal=flops(ideal))


if __name__=='__main__':
    for kind in ('dense','moe','mid','tree','spec','full','wide'):
        print(json.dumps(account(kind,halves=kind in ('spec','full'))))
    for mode in ('shared','independent_aligned','shared_aligned'):
        print(json.dumps(account('full',transfer=mode,halves=True)))

    for scale in (32,48):
        for kind in ('dense','moe','mid','tree','spec','full'):
            print(json.dumps(account(kind,scale=scale,halves=kind in ('spec','full'),
                                     transfer='shared_aligned' if kind=='full' else False)))
