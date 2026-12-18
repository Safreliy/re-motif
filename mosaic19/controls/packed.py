"""Packed variable-precision experts, streamed from FP8 source."""
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .packed_dp import STEPS, pack, unpack


class Group(nn.Module):
    def __init__(self,bits,ids,gu,d):
        super().__init__()
        self.bits = bits
        self.register_buffer('ids',torch.tensor(ids,device=gu.device,dtype=torch.uint8))
        for prefix,src in [('g',gu),('d',d)]:
            shape = (len(ids),src.size(1),src.size(2)//128)
            self.register_buffer(prefix,src.new_empty((*shape,bits*16),dtype=torch.uint8))
            self.register_buffer(prefix+'s',src.new_empty((*shape,1),dtype=torch.bfloat16))

    def fill(self,start,gu,d):
        end = start+len(gu)
        self.g[start:end],self.gs[start:end] = pack(gu,self.bits)
        self.d[start:end],self.ds[start:end] = pack(d,self.bits)

    def evaluate(self,idx,x):
        gu = unpack(self.g[idx],self.gs[idx],self.bits)
        g,u = torch.bmm(x,gu.transpose(1,2)).chunk(2,-1)
        d = unpack(self.d[idx],self.ds[idx],self.bits)
        return torch.bmm(F.silu(g)*u,d.transpose(1,2))


class DPExperts(nn.Module):
    def __init__(self,chunks,bits):
        super().__init__()
        assert len(bits)<=256 and set(bits)<=set(STEPS)|{0}
        self.count = len(bits)
        self.groups = nn.ModuleList()
        offsets = {q:0 for q in STEPS}
        start = 0
        for gu,d in chunks:
            if not start:
                for q in STEPS:
                    ids = [i for i,b in enumerate(bits) if b==q]
                    if ids:
                        self.groups.append(Group(q,ids,gu,d))
            end = start+len(gu)
            assert end<=self.count and len(d)==len(gu)
            for group in self.groups:
                q = group.bits
                local = [i for i,b in enumerate(bits[start:end]) if b==q]
                if local:
                    group.fill(offsets[q],gu[local],d[local])
                    offsets[q] += len(local)
            start = end
        assert start==self.count and all(offsets[q]==bits.count(q) for q in STEPS)

    def forward(self,x,ids,p):
        flat = ids.flatten().long()
        order = flat.argsort()
        counts = torch.zeros(self.count,dtype=torch.long,device=x.device)
        counts.scatter_add_(0,flat,torch.ones_like(flat))
        starts = counts.cumsum(0)-counts
        # Skipped experts contribute zero. Padding writes use disjoint scratch.
        temp = x.new_zeros((flat.numel()+8*len(x),x.size(1)))
        for group in self.groups:
            expert = group.ids.long()
            lengths,rank = counts[expert].sort(descending=True)
            for pos,width in enumerate(lengths[::8].tolist()):
                if not width:
                    break
                idx = rank[8*pos:8*pos+8]
                chosen = expert[idx]
                offset = torch.arange(width,device=x.device)[None,:]
                valid = offset<counts[chosen,None]
                pairs = order[(starts[chosen,None]+offset).masked_fill(~valid,0)]
                y = group.evaluate(idx,x[pairs//ids.size(1)])
                pad = torch.arange(pairs.numel(),device=x.device).view_as(pairs)+flat.numel()
                temp[torch.where(valid,pairs,pad)] = y*p.flatten()[pairs,None].to(x.dtype)
        sorted_slots = ids.argsort(1)+torch.arange(len(ids),device=x.device)[:,None]*ids.size(1)
        return sum(temp[sorted_slots].unbind(1))


def load_dp(root,layer_index,device='cuda',plan='summaries/dp_plan.json'):
    from mosaic19.inference.stream import real_chunks
    from mosaic19.model19 import BASE
    bits = json.loads(Path(plan).read_text(encoding='utf8'))[str(layer_index)]
    assert len(bits)==256 and all(type(q) is int for q in bits)
    chunks = real_chunks(root,f'{BASE}layers.{layer_index}.',device)
    result = DPExperts(chunks,bits)
    size = sum(t.nbytes for t in result.buffers())
    assert 0<size<=268500992
    return result
