"""Grouped midrise quantizer with bit planes for odd precisions."""
import torch

STEPS = {2:5,3:4,4:2,5:2,6:2}


def pack(w,bits):
    stride = 1 if bits%2 else (4 if bits==4 else 2)
    lanes = 8//stride
    x = w.float().unflatten(-1,(-1,128))
    half = 1<<(bits-1)
    step = x.abs().amax(-1,True)/(half-.5)
    for _ in range(STEPS[bits]):
        q = (x/step.clamp_min(1e-20)).floor_().add_(.5).clamp_(.5-half,half-.5)
        step = (x*q).sum(-1,True)/q.square().sum(-1,True)
    scale = step.bfloat16()
    u = (x/scale.float().clamp_min(1e-20)).floor_().add_(half).clamp_(0,2*half-1).byte()
    u = u.unflatten(-1,(lanes,-1))
    shift = torch.arange(lanes,dtype=torch.uint8,device=w.device)[:,None]*stride
    parts = [((((u>>i)&((1<<stride)-1))<<shift).sum(-2,dtype=torch.uint8))
             for i in range(0,bits,stride)]
    return torch.cat(parts,-1),scale


def unpack(data,scale,bits):
    stride = 1 if bits%2 else (4 if bits==4 else 2)
    shift = torch.arange(8//stride,dtype=torch.uint8,device=data.device)[:,None]*stride
    codes = 0
    for j,block in enumerate(data.chunk(bits//stride,-1)):
        codes = codes + (((block.unsqueeze(-2)>>shift)&((1<<stride)-1))<<(j*stride))
    return ((codes.flatten(-2).bfloat16()-(2**(bits-1)-.5))*scale).flatten(-2)
