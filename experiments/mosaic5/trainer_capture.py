"""CUDA graph for a complete, fixed-shape ST transfer step. No RNG inside replay."""
import torch
import torch.nn.functional as F
from controls import augment

def updates(m,x,y,steps,b,sampled,aug_ids):
    assert steps>=8
    opt = torch.optim.AdamW([dict(params=[m.routes],lr=.04),
                             dict(params=m.head.parameters(),lr=.01)],fused=True,capturable=True)
    owner=torch.cuda.current_stream()
    side=torch.cuda.Stream()
    side.wait_stream(owner)
    with torch.cuda.stream(side):
        # Keep the eager minibatch generator, memory format and sequence.
        def batch(i):
            ix=torch.randint(len(x),(b,),device='cuda')
            sampled[i].copy_(ix)
            z=x[ix]
            if aug_ids is not None:
                z=augment(z,None,aug_ids[i])
            return z,y[ix]
        xb,yb=batch(0)
        def step():
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(xb),yb)
            loss.backward()
            opt.step()
            return loss.detach()
        step()
        for i in range(1,5):
            z,t=batch(i)
            xb.copy_(z)
            yb.copy_(t)
            step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=side):
            last=step()
        for i in range(5,steps):
            z,t=batch(i)
            xb.copy_(z)
            yb.copy_(t)
            graph.replay()
    owner.wait_stream(side)
    return last
