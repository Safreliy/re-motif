"""Fixed open transfer screen. Primary downstream pair is Q3 gate / Q4 up."""
import itertools
import json
import math
from pathlib import Path
import sys

import torch as t
from torch.nn import functional as F
from safetensors import safe_open

from capture import FILES, LAYER, N, finish, mlp, verify

BITS = range(2, 6)
PAIRS = list(itertools.product(BITS, repeat=2))
UNSEEN = [p for p in PAIRS if (p[1]-p[0]) % 4 == 1]
SEEN = [p for p in PAIRS if p not in UNSEEN]
PRIMARY = (3, 4)
RANK = 4


def quant(w, bits):
    g = w.reshape(-1, 64)
    lo = g.amin(1, keepdim=True)
    step = ((g.amax(1, keepdim=True)-lo)/(2**bits-1)).clamp_min(1e-8)
    codes = ((g-lo)/step).round().clamp(0, 2**bits-1)
    return (lo.bfloat16().float() + codes*step.bfloat16().float()).reshape_as(w)


def operator(x, y, rank=RANK):
    """Truncated SVD of the whitened ridge problem, primal or sample space."""
    x, y = x.double(), y.double()
    ridge = .1*x.square().sum()/min(x.shape)
    if len(x) >= x.shape[1]:
        gram = x.T @ x
        cross = x.T @ y
        w = t.linalg.solve(gram + ridge*t.eye(len(gram)), cross)
        v = t.linalg.eigh(cross.T @ w)[1][:, -rank:]
    else:
        e, u = t.linalg.eigh(x @ x.T)
        e = e.clamp_min(0)
        rotated = u.T @ y
        w = (x.T @ u) @ (rotated / (e + ridge)[:, None])
        whitened = (e/(e + ridge)).sqrt()[:, None]*rotated
        v = t.linalg.svd(whitened, full_matrices=False)[2][:rank].T
    return (w @ v).half().float(), v.T.half().float()


def factors(p):
    return t.tensor([int(p[i] == k) for i in (0, 1) for k in BITS], dtype=t.float64)


def prior(pair):
    d = t.stack([factors(p) for p in SEEN])
    c = factors(pair) @ t.linalg.pinv(d)
    assert t.allclose(c @ d, factors(pair))
    return c


def adapt(phi, y, c):
    a = phi.flatten(0,1).double()
    g = a.T @ a
    reg = .03*g.diag().mean()
    return t.linalg.solve(g + reg*t.eye(len(g)), a.T @ y.flatten().double() + reg*c)


def language(d, h, outputs, labels):
    results = {}
    with safe_open(d/'model.safetensors', framework='pt', device='cpu') as f:
        for name, predicted in outputs.items():
            nll = finish(f, h+predicted.view_as(h), labels)
            results[name] = dict(ppl=math.exp(nll.double().mean().item()),
                                 mean_nll_by_article=nll.double().mean(1).tolist())
            print(name, results[name]['ppl'], flush=True)
    return results


@t.inference_mode()
def run(d):
    t.set_num_threads(4)
    verify(d)
    a = t.load(d/'activation.pt', weights_only=True, map_location='cpu')
    assert a['files'] == FILES and a['layer'] == LAYER
    x = a['z'].flatten(0,1)
    assert x.shape == (64*N, 1024) and PRIMARY in UNSEEN
    gate, up, down = a['weights']
    fit = slice(0, 32*N)
    query = slice(48*N, 64*N)
    full = mlp(x, gate, up, down)
    # Each operator sees exactly one permitted pair and only train contexts.
    g = {b: F.silu(x @ quant(gate,b).T) for b in BITS}
    u = {b: x @ quant(up,b).T for b in BITS}
    bank = []
    for i,j in SEEN:
        residual = full[fit] - (g[i][fit]*u[j][fit]) @ down.T
        bank.append(operator(x[fit], residual))
    print('bank frozen', len(bank), flush=True)
    phi = t.stack([x @ w @ v for w,v in bank], -1)
    report = dict(files=FILES, layer=LAYER, primary=PRIMARY, rank=RANK,
                  seen=SEEN, unseen=UNSEEN, bank_bytes=12*2*1024*RANK*2, link_bytes=24,
                  extra_gate_bits=1536*1024, train_articles=32, support_articles=16,
                  validation_articles=16, targets_per_article=N, local={})
    for i,j in UNSEEN:
        c = prior((i,j))
        low = (g[i]*u[j]) @ down.T
        base = low[query]
        err = full-low
        alternatives = {'uncorrected': base, 'factor0': base + phi[query] @ c.half().float()}
        for n in (4,16):
            ids = t.arange(32,32+n)*N + 31
            assert ids.max() < query.start
            src, target = phi[ids], err[ids]
            best = (src-target[...,None]).square().sum((0,1)).argmin()
            alternatives[f'donor{n}'] = base+phi[query,:,best]
            left,right = operator(x[ids], target)
            alternatives[f'private{n}'] = base+x[query] @ left @ right
            for kind,center in [('zero',t.zeros_like(c)), ('factor',c)]:
                w = adapt(src, target, center)
                alternatives[f'{kind}{n}'] = base+phi[query] @ w.half().float()
        # Receives the equivalent payload in extra bits, no side index needed.
        if (i,j) == PRIMARY:
            mix = g[i][query].clone()
            mix[:, :1536] = g[i+1][query, :1536]
            alternatives['mixed'] = (mix*u[j][query]) @ down.T
        key = f'{i}/{j}'
        report['local'][key] = {name: ((pred-full[query]).square().sum() /
                                err[query].square().sum()).item() for name,pred in alternatives.items()}
        print(key, report['local'][key], flush=True)
        if (i,j) == PRIMARY:
            outputs = {'original':full[query], **{k:alternatives[k] for k in
                       ('uncorrected','factor0','factor16','zero16','mixed','private16','donor16')}}
    report['language'] = language(d,a['h'],outputs,a['ids'][48:,1:])
    return report


if __name__ == '__main__':
    result = run(Path(sys.argv[1]))
    Path(__file__).with_name('results.json').write_text(
        json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8', newline='\n')
