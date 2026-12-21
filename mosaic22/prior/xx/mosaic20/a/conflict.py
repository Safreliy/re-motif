"""Conflict test across random expert halves, projected per physical block."""
import torch


def backward(loss,taps,mats,side,project=True):
    """Preserve the true routed loss derivative, splitting by expert ID.

    Each tap is (output [T,K,H], ids [T,K]). Compute independent vector
    Jacobian products to avoid BF16 subtraction artifacts. Private parameters
    and the coefficient optimizer always receive the unmodified gradients.
    """
    outputs,ids = zip(*taps)
    grads = torch.autograd.grad(loss,outputs,retain_graph=True)
    partial = torch.autograd.grad(outputs,mats,
                                  [g*side[idx,None] for g,idx in zip(grads,ids)],
                                  retain_graph=True)
    second = torch.autograd.grad(outputs,mats,
                                 [g*(~side[idx,None]) for g,idx in zip(grads,ids)],
                                 retain_graph=True)
    loss.backward()
    with torch.no_grad():
        def dot(a,b):
            return sum((x*y).sum((1,2)) for x,y in zip(a,b))
        ab = dot(partial,second)
        aa,bb = dot(partial,partial),dot(second,second)
        live = (aa>1e-20)&(bb>1e-20)
        active = live&(ab<0)
        conflict = torch.where(active,ab,0.)
        if project:
            for p,a,b in zip(mats,partial,second):
                p.grad.addcmul_(a,(-conflict/aa.clamp_min(1e-20))[:,None,None])
                p.grad.addcmul_(b,(-conflict/bb.clamp_min(1e-20))[:,None,None])
        cosine = ab/(aa*bb).clamp_min(1e-38).sqrt()
        return torch.stack([live.sum(),active.sum(),cosine.masked_fill(~live,0.).sum()])


def owner_only(loss,taps,inputs,bank,foreign):
    """Keep the routed forward and coefficient derivatives exactly unchanged.

    Apply the original output cotangents to a second pass through the owner
    edges. This excludes all foreign-edge derivatives of G,U,D even when
    several experts occur together in a nonlinear mixture objective.
    """
    outputs,ids = zip(*taps)
    cotangents = torch.autograd.grad(loss,outputs,retain_graph=True)
    loss.backward()
    coefficients = bank.coeff.detach().masked_fill(foreign,0.)
    with torch.autocast(bank.gate.device.type,dtype=torch.bfloat16,enabled=bank.gate.is_cuda):
        owned = [bank.experts(x,ii,coefficients) for x,ii in zip(inputs,ids)]
    mats = (bank.gate,bank.up,bank.down)
    gradients = torch.autograd.grad(owned,mats,cotangents)
    for p,grad in zip(mats,gradients):
        p.grad = grad
