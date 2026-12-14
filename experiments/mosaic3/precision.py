"""Evaluate the single different CIFAR20 query using high precision decimal arithmetic."""
import decimal
from decimal import Decimal as D
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from controls import pixels
import data
import reference

KEY = 'main_cifar_ff_202_20_2_18'
QUERY_ID = 4892


def precise_input(im):
    # W64 CIFAR bins are disjoint 4 by 4 pixels, channels first.
    return [D(int(im[:,a:a+4,b:b+4].sum()))/D(6120)-D(1)
            for a in range(0,32,4) for b in range(0,32,4)]


def precise(net,x):
    def tanh(z):
        e = (2*z).exp()
        return (e-1)/(e+1)
    def dot(a,b):
        return sum(D(float(u))*v for u,v in zip(a,b))
    weights = reference.decode(net)
    for i,l in enumerate(weights):
        d = 1 << (i%4)
        nxt = [D(0)]*64
        for j,(a,b) in enumerate(l):
            k = (j+d)%64
            h = [tanh(dot(row,(x[j],x[k]))) for row in a]
            nxt[j] += dot(b[0],h)
            nxt[k] += dot(b[1],h)
        x = [tanh(z/D(2).sqrt()) for z in nxt]
    return np.array([float(dot(row,x)+D(v)) for row,v in zip(zip(*net['head']),net['bias'])])


def dense(net,x):
    # Fixed-route model, as a separate dense PyTorch CPU implementation.
    w = net['W']
    for i,layer in enumerate(reference.decode(net)):
        a = x.new_zeros(w,2*w)
        b = x.new_zeros(2*w,w)
        for j,(u,v) in enumerate(layer):
            pair = [j,(j+(1<<(i%4)))%w]
            a[pair,2*j:2*j+2] = torch.tensor(u.T,dtype=x.dtype)
            b[2*j:2*j+2,pair] = torch.tensor(v.T,dtype=x.dtype)/2**.5
        x = ((x@a).tanh()@b).tanh()
    return (x@torch.tensor(net['head'],dtype=x.dtype)+torch.tensor(net['bias'],dtype=x.dtype)).numpy()


def check(root,main):
    torch.set_num_threads(1)
    with gzip.open(main/'models.jsonl.gz','rt') as f:
        net = next(json.loads(line) for line in f if KEY in line)
    assert net['id']==KEY and net['route']=='fixed' and not np.any(net['routes'])
    x,y,ids = data.load(root,'cifar',18,'test')
    pos = list(ids).index(QUERY_ID)
    assert y[pos]==2
    inputs = pixels(torch.from_numpy(x),64)
    decimal.getcontext().prec = 60
    rational = precise_input(x[pos])
    fp32 = [D(float(z)) for z in inputs[pos]]
    exact64 = np.array([float(z) for z in rational])
    vals = dict(exact_pool_decimal60=precise(net,rational),
                fp32_pool_decimal60=precise(net,fp32),
                exact_pool_numpy64=reference.infer(net,exact64[None])[0],
                fp32_pool_numpy64=reference.infer(net,inputs[pos:pos+1].numpy())[0],
                fp32_pool_torch64=dense(net,inputs.double())[pos],
                fp32_pool_torch32=dense(net,inputs)[pos],
                fp32_pool_torch32_single=dense(net,inputs[pos:pos+1])[0])
    assert np.max(abs(vals['exact_pool_decimal60']-vals['exact_pool_numpy64']))<1e-9
    assert np.max(abs(vals['fp32_pool_decimal60']-vals['fp32_pool_torch64']))<1e-9
    return dict(key=KEY,id=QUERY_ID,label=int(y[pos]),torch=str(torch.__version__),
                max_pool_diff=float(np.max(abs(inputs[pos].numpy()-exact64))),
                rows={k:dict(logits=v.tolist(),pred=int(v.argmax()),gap_2_minus_0=float(v[2]-v[0]))
                      for k,v in vals.items()})


if __name__=='__main__':
    print(json.dumps(check(sys.argv[1],Path(sys.argv[2])),indent=2,sort_keys=True))
