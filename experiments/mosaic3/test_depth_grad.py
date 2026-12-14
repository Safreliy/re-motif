"""Complex-step derivative checks on a separate NumPy implementation of L3."""
import unittest

import numpy as np
import torch

if __package__:
    from .depth import Deep
else:
    from depth import Deep


def evaluate(p,base,tau,mode,level,mixed):
    def choice(name):
        k = name+"_logits"
        anchor = base[k]
        def prob(a):
            u = np.exp((a-anchor.max(-1,keepdims=True))/tau)
            return u/u.sum(-1,keepdims=True)
        if mode=="ste":
            one = np.eye(anchor.shape[-1])[anchor.argmax(-1)]
            return one + (prob(p[k])-prob(anchor))
        return prob(p[k])

    # Real and perturbed executions follow the same primitive indexing, with
    # a separate table interpolation at each level.
    def address(name,dictionary):
        return np.tensordot(choice(name),dictionary,axes=([-1],[0]))

    weights = address("defs" if level>=2 else "addr",p["bank"]).astype(np.complex128)
    if mixed:
        weights[...,0,1,:] *= choice("width")[...,1,None]
    if level==3:
        weights = address("pairs",weights)
    if level>=2:
        weights = address("addr",weights)
    x = p["x"]
    sources = choice("route")
    for l in range(2):
        d = 1+l
        offsets = (d,3-d,9,17)
        second = sum(sources[:,l,None,:,k]*np.roll(x,-s,axis=2) for k,s in enumerate(offsets))
        z = np.stack((x,second),-1)
        for half in (0,1):
            for stage in (0,1):
                w = weights[:,l,:,half,stage]
                z = z[...,0,None]*w[:,None,:,:,0]+z[...,1,None]*w[:,None,:,:,1]
                if (half,stage)!=(1,1):
                    z = np.tanh(z)
        x = np.tanh((z[:,:,:,0]+np.roll(z[:,:,:,1],d,axis=2))/np.sqrt(2.))
    return x@p["head"]+p["bias"][:,None]


class DepthGrad(unittest.TestCase):
    def test_directional(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(731)
        for level in (1,2,3):
            for mixed in (False,True):
                for mode in ("soft","ste"):
                    net = Deep(level,mixed,787,[211,333],W=32,L=2,K=5,M=6,D=7,C=3).double()
                    x = torch.tensor(rng.normal(size=(2,4,32)),requires_grad=True)
                    probe = rng.normal(size=(2,4,3))
                    tau = .47
                    result = net(x,tau=tau,mode=mode)
                    (result*torch.from_numpy(probe)).sum().backward()
                    tensors = dict(net.named_parameters(),x=x)
                    base = {k:v.detach().numpy() for k,v in tensors.items()}
                    expected = evaluate(base,base,tau,mode,level,mixed)
                    np.testing.assert_allclose(expected,result.detach().numpy(),rtol=1e-12,atol=1e-12)
                    for key,tensor in tensors.items():
                        delta = rng.normal(size=tuple(tensor.shape))
                        p = dict(base,**{key:base[key]+1.e-23j*delta})
                        dy = evaluate(p,base,tau,mode,level,mixed).imag/1.e-23
                        expected = (dy*probe).sum()
                        actual = (tensor.grad.numpy()*delta).sum()
                        np.testing.assert_allclose(actual,expected,atol=2e-11,rtol=2e-10,
                                                  err_msg=f"{key=} {mode=} {level=} {mixed=}")


if __name__=="__main__":
    unittest.main()
