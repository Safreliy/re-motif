"""Independent NumPy execution and complex-step derivatives for Mosaic III.

No training code needed for an exported model. Only self_test imports torch.
"""
import json
import math
import numpy as np


def offsets(layer, width):
    d = (1, 2, 4, 8)[layer % 4]
    return np.array([d, 2 if d == 1 else 1, width//4 + 1, width//2 + 1])


def decode(net):
    """Expand all references to [layer, position, stage, output, input]."""
    W, L, K, M = (net[k] for k in ('W','L','K','M'))
    if net['free']:
        result = np.asarray(net['weights'])
    else:
        def addresses(name, shape, upper):
            a = np.asarray(net[name])
            if a.shape != shape or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=upper:
                raise ValueError(name)
            return a
        if net['hier']:
            defs = addresses('defs',(M,2,2),K)
            rows = defs[addresses('indices',(L,W),M)]
        else:
            rows = addresses('indices',(L,W,2,2),K)
        bank = np.asarray(net['bank'])
        if bank.shape != (K,2):
            raise ValueError('bank')
        result = bank[rows]
    if result.shape != (L,W,2,2,2) or not np.isfinite(result).all():
        raise ValueError('weights')
    return result


def wiring(net):
    W,L = net['W'],net['L']
    routes = np.asarray(net['routes'])
    if (routes.shape != (L,W) or routes.dtype.kind not in 'iu' or
        routes.min()<0 or routes.max()>3 or (net['route']=='fixed' and np.any(routes))):
        raise ValueError('routes')
    for l,r in enumerate(routes):
        steps = offsets(l,W)
        yield (np.arange(W)+steps[r])%W, (np.arange(W)+steps[0])%W


def infer(net, x):
    """Evaluate scalar edges directly. Inputs already pooled, [n,W]."""
    x = np.asarray(x,dtype=np.float64)
    for (src,dst), (a,b) in zip(wiring(net), decode(net).swapaxes(1,2)):
        z = np.tanh(x[:,:,None]*a[:,:,0] + x[:,src,None]*a[:,:,1])
        y = z[:,:,:1]*b[:,:,0] + z[:,:,1:]*b[:,:,1]
        combined = y[:,:,0].copy()
        combined[:,dst] += y[:,:,1]
        x = np.tanh(combined/math.sqrt(2))
    return x @ np.asarray(net['head']) + net['bias']


def paths(net):
    """Nonzero scalar-edge reachability. No claim about numerical cancellation."""
    W = net['W']
    reach = np.eye(W,dtype=bool)
    min_fanin = []
    for (src,dst), (a,b) in zip(wiring(net), decode(net).swapaxes(1,2)):
        pair = np.stack([reach,reach[src]],axis=1)
        intermediate = (a!=0) @ pair
        outputs = (b!=0) @ intermediate
        reach = outputs[:,0].copy()
        reach[dst] |= outputs[:,1]
        min_fanin.append(int(reach.sum(1).min()))
    final = (np.asarray(net['head']).T!=0) @ reach
    return dict(min_fanin=min_fanin,inputs=int(final.any(0).sum()),
                per_class=final.sum(1).tolist(), fully_live=bool(final.all()))


def relaxed(params, base, tau, hier, ste):
    """Analytic continuation of a single task, with STE anchored at real base."""
    def probabilities(k):
        def p(x):
            v = np.exp((x-base[k].max(-1,keepdims=True))/tau)
            return v/v.sum(-1,keepdims=True)
        if not ste:
            return p(params[k])
        hard = np.eye(base[k].shape[-1])[base[k].argmax(-1)]
        return hard + (p(params[k])-p(base[k]))

    bank = params['bank']
    if hier:
        if 'defs' in params:
            bank = bank[params['defs']]
        else:
            bank = probabilities('def_logits') @ bank
    u = np.tensordot(probabilities('addr_logits'),bank,axes=([-1],[0]))
    x = params['x']
    W = x.shape[-1]
    for l,r in enumerate(probabilities('route_logits')):
        shifts = offsets(l,W)
        y = np.zeros(x.shape,dtype=np.complex128)
        for i,prob in enumerate(r):
            port = x[:,(i+shifts)%W] @ prob
            pair = np.stack([x[:,i],port],axis=-1)
            a,b = u[l,i]
            output = np.tanh(pair @ a.T) @ b.T
            y[:,i] += output[:,0]
            y[:,(i+shifts[0])%W] += output[:,1]
        x = np.tanh(y/math.sqrt(2))
    return x @ params['head'] + params['bias']


def self_test():
    import torch
    from model import Mosaic
    torch.set_num_threads(1)
    rng = np.random.default_rng(7331)
    errors = {}
    def check(label,a,b):
        diff = float(np.max(np.abs(a-b)))
        if not diff < 1e-10:
            raise AssertionError((label,diff))
        errors[label] = max(errors.get(label,0.),diff)

    x = torch.tensor(rng.normal(size=(2,3,16)),requires_grad=True)
    opts = dict(W=16,T=2,L=4,C=3,K=5,M=7)
    checks = 0
    for hier in (False, True):
        for route in ('fixed','learned','random'):
            for state in ('source','transfer','free'):
                if hier and state=='free':
                    continue
                net = Mosaic(**opts,hier=hier,route=route,seed=723,free=state=='free').double()
                if state=='transfer':
                    net = Mosaic(**opts,hier=hier,route=route,seed=42,library=net.library(),head=False).double()
                y = net(x,selection='hard').detach().numpy()
                check('compiled',y,net.compile_hard()(x).detach().numpy())
                check('ste_hard',y,net(x).detach().numpy())
                for t in range(2):
                    g = json.loads(json.dumps(net.export(t)))
                    check('decode',decode(g),net.decode()[t].detach().numpy())
                    check('hard',infer(g,x.detach().numpy()[t]),y[t])
                    assert paths(g)['inputs']==opts['W']
                    checks += 1
                if route!='learned' or state=='free':
                    continue
                variables = dict(net.named_parameters(),x=x)
                base = {name:z.detach().numpy() if name in ('bank','def_logits') else z[1].detach().numpy()
                        for name,z in variables.items()}
                for k in ('bank','head','bias','defs'):
                    if hasattr(net,k) and k not in base:
                        z = getattr(net,k).detach().numpy()
                        base[k] = z if k in ('bank','defs') else z[1]
                for mode,tau in [('soft',.36),('ste',.79)]:
                    probe = rng.normal(size=y[1].shape)
                    out = net(x,tau=tau,selection=mode)[1]
                    check(mode,out.detach().numpy(),relaxed(base,base,tau,hier,mode=='ste'))
                    grads = torch.autograd.grad((out*torch.tensor(probe)).sum(),tuple(variables.values()))
                    for key,grad in zip(variables,grads):
                        grad = grad.numpy() if key in ('bank','def_logits') else grad.numpy()[1]
                        for _ in range(2):
                            direction = rng.normal(size=grad.shape)
                            params = dict(base)
                            params[key] = base[key]+1j*1e-24*direction
                            dy = relaxed(params,base,tau,hier,mode=='ste').imag/1e-24
                            check(mode+'_'+key,(probe*dy).sum(), (direction*grad).sum())
    print(json.dumps(dict(torch=str(torch.__version__),numpy=np.__version__,hard_models=checks,
                          max_abs=errors),indent=2,sort_keys=True))


if __name__=='__main__':
    self_test()
