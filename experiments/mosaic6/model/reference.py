"""VI CPU float64 scalar oracle and smoke tests. Run with python -m ...model.reference."""
from collections import Counter
import json
import torch
from . import build, restore


def scalar_conv(x, w, stride=1, pad=0):
    """Single image. Independent of fast address compiler and torch convolutions."""
    n = (x.shape[-1] + 2*pad - w.shape[-1])//stride + 1
    ys = []
    for out in w:
        for i in range(n):
            for j in range(n):
                ys.append(sum(x[k,r,c] * kernel[dy,dx]
                              for k,kernel in enumerate(out)
                              for dy in range(len(kernel))
                              for dx in range(len(kernel))
                              if 0 <= (r := stride*i+dy-pad) < x.shape[-2]
                              and 0 <= (c := stride*j+dx-pad) < x.shape[-1]))
    return torch.stack(ys).reshape(len(w),n,n)


def norm(x, b):
    # Eval normalization as in V/reference.py.
    scale = b.weight / torch.sqrt(b.running_var+b.eps)
    return (x-b.running_mean[:,None,None])*scale[:,None,None]+b.bias[:,None,None]


def interpret(m, x, task, copies):
    """Use only task roots and definitions, one separate leaf per primitive call."""
    assert not m.training and len(x)==1 and m.pool==1

    def call(t,z):
        d = m.defs[t]
        if d['kind']=='kernel':
            w = m.bank[t].detach().clone().requires_grad_()
            copies.append((t,w))
            return scalar_conv(z,w,pad=1)
        a = call(d['left'],z)
        if m.inner in ('silu_p','silu_q') and m.inner[-1]!=d['kind'].lower():
            pass
        elif m.inner in ('silu','silu_p','silu_q'):
            a = a*torch.sigmoid(m.gain*a)
        elif m.inner=='gate':
            a = 2*a*torch.sigmoid(m.gain*a)
        elif m.inner=='relu':
            a = torch.clamp_min(a,0)
        else:
            assert m.inner=='identity'
        return (m.skip*z+call(d['right'],a))/(1+m.skip**2)**.5

    x = norm(scalar_conv(x[0],m.patch[0].weight,2),m.patch[1])
    x = x*torch.sigmoid(x)
    roots = iter(m.tasks[task]['map'])
    for i,layer in enumerate(m.mix):
        if i==min(2,m.levels-1):
            x = (x[:,::2,::2]+x[:,1::2,::2]+x[:,::2,1::2]+x[:,1::2,1::2])/4
        y = torch.cat([call(next(roots),part) for part in x.split(m.group)])
        x = x+norm(scalar_conv(y,layer[0].weight),layer[1])
        x = x*torch.sigmoid(x)
    h = m.head(task)
    return torch.stack([sum(x[k].mean()*a for k,a in enumerate(row))+b
                        for row,b in zip(h.weight,h.bias)])[None]


def compare(inner, gain=1., skip=1.):
    torch.manual_seed(620)
    m = build(dict(width=4,levels=3,group=2,pool=1,inner=inner,gain=gain,skip=skip),7)
    m.add_task('t',3,17)
    m._set('t',[32,33,32,34,33,32])
    p = m.proposals('t',3,127)[0]
    m.commit_proposal('t',p)
    m.double().eval()
    with torch.no_grad():
        for b in [m.patch[1],*(l[1] for l in m.mix)]:
            b.running_var.uniform_(.7,1.5)
            b.running_mean.normal_(0,.1)
            b.bias.normal_(0,.1)
    x = torch.randn(1,3,8,8,dtype=torch.double,requires_grad=True)
    fast = m(x,'t')
    copies = []
    slow = interpret(m,x,'t',copies)
    g = torch.randn_like(fast)
    shared = [x]+[v for v in m.parameters() if v is not m.bank]
    grads = torch.autograd.grad(fast,shared+[m.bank],g)
    ref = torch.autograd.grad(slow,shared+[w for _,w in copies],g)
    total = torch.zeros_like(m.bank)
    for (idx,_),grad in zip(copies,ref[len(shared):]):
        total[idx] += grad
    repeat = max(Counter(i for i,_ in copies).values())
    assert repeat>1 and len(copies)==18 and total.abs().max()>1e-8
    def error(a,b):
        torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-11)
        return (a-b).detach().abs().max().item()
    return dict(inner=inner,repeat=repeat,logits=error(fast,slow),bank=error(grads[-1],total),
                others=max(error(a,b) for a,b in zip(grads[:-1],ref)))


def lifecycle():
    m = build(dict(width=16,group=4),12).add_task('source',50,15).eval()
    x = torch.randn(2,3,32,32)
    prior = m(x,'source')
    m.bootstrap_bn()
    m.patch[1].running_mean.fill_(1.)
    m.mix[0][1].running_var.fill_(.2)
    m = restore(m.export()).eval().bootstrap_bn()
    torch.testing.assert_close(prior,m(x,'source'),rtol=0,atol=0)
    for i in range(9):
        task = str(i)
        m.add_task(task,5,91+i)
        before = m(x,task)
        for growth in (False,True):
            ps = m.proposals(task,8,90+i,growth=growth)
            seen = set()
            for p in ps:
                m.apply_proposal(task,p)
                seen.add(tuple(m.masks()[task][:,:3].flatten().tolist()))
            assert len(seen)==len(ps)
            m.apply_proposal(task,None)
            torch.testing.assert_close(before,m(x,task),rtol=0,atol=0)
        m.commit_proposal(task,ps[-1])
    m.anchor()
    m.bank.add_(1.)
    m.protect(1.)
    torch.testing.assert_close(prior,m(x,'source'))
    r = restore(m.export()).eval()
    torch.testing.assert_close(r(x,task),m(x,task),rtol=0,atol=0)
    r.intervene={-1:'zero'} # use recursive call path, no matching type
    torch.testing.assert_close(r(x,task),m(x,task))
    r.intervene={len(m.defs)-1:'identity'}
    assert (r(x,task)-m(x,task)).abs().max()>1e-8
    t = len(r.defs)-1
    p = r.defs[t]['left']
    a = r.defs[p]['left']
    edits = [{t:'zero'}, {p:'zero'}, {a:'zero'}, {t:'identity'}, {p:'identity'},
             {t:'ancestor'}, {t:32,32:t}, {a:(a+1)%16,(a+1)%16:a},
             {t:'identity',p:'identity',a:'zero'}]
    errors = []
    for edit in edits:
        r.intervene = edit
        fast = r(x,task)
        r.intervene = {-1:'noop',**edit}
        slow = r(x,task)
        torch.testing.assert_close(fast,slow)
        errors.append(float((fast-slow).abs().max()))
    m_original = m(x,task)
    m.seal(task,'bank')
    m.bank.add_(.1)
    m.patch[1].running_mean.add_(.4)
    m.mix[1][1].weight.mul_(.3)
    r = restore(m.export()).eval()
    changed = r(x,task)
    assert not torch.equal(changed,m_original)
    with r.recall(task):
        torch.testing.assert_close(r(x,task),m_original,rtol=0,atol=0)
    torch.testing.assert_close(r(x,task),changed,rtol=0,atol=0)
    return dict(tasks=len(m.tasks),types=len(m.defs),edits=len(edits),max_error=max(errors),
                recall=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    results = [compare('identity'),compare('silu'),compare('gate',1.5,.5),compare('relu')]
    results.extend([compare('silu_p'),compare('silu_q')])
    with torch.no_grad():
        results.append(lifecycle())
    print(json.dumps(results))
