"""Groupwise symmetric Q2/4/8 storage for learned maps, CPU decode at switch.

Addresses and membership stay exact. Gains are coded as deltas from one.
Each tensor ends at a block boundary. Runtime still executes baked dense FFNs.
"""
import math
import torch


def _center(name):
    return int(name in {"pre","post","gain","scale"})


def encode_map(spec,bits,block=64):
    if bits not in (2,4,8) or block<=0 or block%8:
        raise ValueError("expected Q2, Q4 or Q8 and block size divisible by 8")
    if "codec" in spec:
        raise ValueError("already packed")
    layers,fields,values = {},[],[]
    for i,layer in spec["layers"].items():
        layers[i] = {}
        for name,x in layer.items():
            if not x.is_floating_point():
                layers[i][name] = x
                continue
            if x.dtype != torch.float16 or not x.isfinite().all():
                raise ValueError("expected finite fp16 adapter")
            values.append(torch.nn.functional.pad(
                x.float().flatten()-_center(name),(0,(-x.numel())%block)))
            fields.append((i,name,tuple(x.shape)))
    if not values:
        raise ValueError("no coefficients")
    x = torch.cat(values).reshape(-1,block)
    bound = 2**(bits-1)-1
    # Keep absmax rather than the step in fp16 to avoid underflow.
    amax = x.abs().amax(-1).half()
    scale = amax.float().clamp_min(1e-12)[:,None]/bound
    q = ((x/scale).round().clamp(-bound,bound)+bound).byte()
    k = 8//bits
    shifts = torch.arange(k,dtype=torch.uint8)*bits
    data = (q.view(-1,k)<<shifts).sum(-1).byte()
    return dict(spec,layers=layers,codec=dict(name="delta-symmetric-v1",bits=bits,block=block,
                                             fields=fields,amax=amax,data=data))


def decode_map(spec):
    if "codec" not in spec:
        return spec
    out = spec.copy()
    c = out.pop("codec")
    if c["name"]!="delta-symmetric-v1":
        raise ValueError("unsupported codec")
    bits, block = c["bits"], c["block"]
    if bits not in (2,4,8) or block<=0 or block%8:
        raise ValueError("bad codec dimensions")
    out["layers"] = {i:layer.copy() for i,layer in spec["layers"].items()}
    bound = 2**(bits-1)-1
    shifts = torch.arange(8//bits,dtype=torch.uint8)*bits
    q = (c["data"][:,None]>>shifts) & (2**bits-1)
    x = (q.float().view(-1,block)-bound)*(c["amax"].float()[:,None]/bound)
    start = 0
    for i,name,shape in c["fields"]:
        n = math.prod(shape)
        length = (n+block-1)//block
        value = x[start:start+length].flatten()[:n].view(shape)+_center(name)
        out["layers"][i][name] = value.half()
        start += length
    if start != len(x):
        raise ValueError("coefficient length mismatch")
    return out
