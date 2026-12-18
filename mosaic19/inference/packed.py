"""Groupwise symmetric mid-rise quantizer. Weights are packed on device."""
import torch
from torch import nn
from torch.nn import functional as F

GROUP = 128


def pack(x, bits):
    assert x.shape[-1] % GROUP == 0 and bits in (2, 3, 4, 5, 6, 8)
    w = x.float().reshape(*x.shape[:-1], -1, GROUP)
    half = 2**(bits-1)
    scale = w.abs().amax(-1, keepdim=True) / (half-.5)
    for _ in range({2:5,3:4,4:2,5:2,6:2,8:0}[bits]):
        q = (w/scale.clamp_min(1e-24)).floor_().clamp_(-half, half-1).add_(.5)
        scale = (w*q).sum(-1,keepdim=True)/q.square().sum(-1,keepdim=True)
    scale = scale.bfloat16()
    codes = (w/scale.float().clamp_min(1e-24)).floor_().add_(half).clamp_(0,2*half-1).byte()
    stride = {3:1,5:1,6:2}.get(bits,bits)
    lanes = 8//stride
    codes = codes.unflatten(-1,(lanes,-1))
    shifts = torch.arange(lanes,device=x.device,dtype=torch.uint8)[:,None]*stride
    data = torch.cat([(((codes >> b) & ((1<<stride)-1)) << shifts).sum(-2,dtype=torch.uint8)
                      for b in range(0,bits,stride)],-1)
    return data, scale


def unpack(data, scale, bits):
    stride = {3:1,5:1,6:2}.get(bits,bits)
    shifts = torch.arange(8//stride,device=data.device,dtype=torch.uint8)[:,None]*stride
    codes = 0
    for i, plane in enumerate(data.chunk(bits//stride,-1)):
        codes = codes + (((plane.unsqueeze(-2) >> shifts) & ((1<<stride)-1)) << (i*stride))
    return ((codes.flatten(-2).bfloat16()-(2**(bits-1)-.5))*scale).flatten(-2)


class Packed(nn.Module):
    def __init__(self, w, bits, device='cuda', embed=False):
        super().__init__()
        self.bits, self.embed = bits,embed
        shape = (*w.shape[:-1], w.shape[-1]//GROUP)
        self.register_buffer('data',torch.empty(*shape,16*bits,device=device,dtype=torch.uint8))
        self.register_buffer('scale',torch.empty(*shape,1,device=device,dtype=torch.bfloat16))
        for start in range(0,w.shape[0],max(1,4194304//w[0].numel())):
            s = slice(start,start+max(1,4194304//w[0].numel()))
            self.data[s], self.scale[s] = pack(w[s].to(device),bits)

    def upgrade(self, w, selected):
        """Store two low planes in existing q2 bytes, one sparse high plane."""
        assert self.bits == 2
        self.register_buffer('extra',self.data.new_empty(len(selected),*self.data.shape[1:-1],16))
        batch = max(1,4194304//w[0].numel())
        for i in range(0,len(selected),batch):
            idx = selected[i:i+batch]
            codes,step = pack(w[idx],3)
            a,b,c = codes.chunk(3,-1)
            # q3 uses 8 lanes of 16. q2 uses 4 lanes of 32.
            # Interleave bit0 and bit1 as successive two-bit digits.
            even = (a&85) | ((b&85)<<1)
            odd = ((a&170)>>1) | (b&170)
            self.data[idx] = torch.cat((even,odd),-1)
            self.scale[idx] = step
            self.extra[i:i+batch] = c

    def rows(self, idx, rank=None):
        if rank is not None:
            local = idx.to(self.data.device)
            slots = rank.to(self.data.device)
            base = self.data[local].to(idx.device)
            scale = self.scale[local].to(idx.device)
            extra = self.extra[slots.clamp_min(0)].to(idx.device)
            # Decode low two bits, then add +2/-2 before multiplying
            # by the scale. Multiplying earlier would round twice.
            low = (base.unsqueeze(-2) >> (torch.arange(4,device=idx.device,dtype=torch.uint8)[:,None]*2)) & 3
            high = (extra.unsqueeze(-2) >> torch.arange(8,device=idx.device,dtype=torch.uint8)[:,None]) & 1
            shift = high.flatten(-2).bfloat16()*4-2
            v = low.flatten(-2).bfloat16()-1.5
            return ((v + shift*(rank>=0)[:,None,None,None])*scale).flatten(-2)

        if torch.is_tensor(idx) and self.data.device != idx.device:
            # Packed CPU experts. Transfer just these rows in original order.
            rows = idx.cpu()
            codes = self.data.index_select(0,rows).to(idx.device)
            scales = self.scale.index_select(0,rows).to(idx.device)
            return unpack(codes,scales,self.bits)
        return unpack(self.data[idx],self.scale[idx],self.bits)

    def forward(self,x):
        if self.embed:
            return self.rows(x)
        chunk = max(1,8388608//(self.scale.shape[-2]*GROUP))
        if chunk >= len(self.scale):
            return F.linear(x,self.rows(slice(None)))
        return torch.cat([F.linear(x,self.rows(slice(i,i+chunk))) for i in range(0,len(self.scale),chunk)],-1)


class Experts(nn.Module):
    def __init__(self, gu, down, bits, device='cuda', selected=None):
        super().__init__()
        self.gu = Packed(gu,bits,device)
        self.down = Packed(down,bits,device)
        self.register_buffer('rank',None)
        if selected is not None:
            if len(set(selected)) != len(selected) or not selected or min(selected)<0 or max(selected)>=len(gu):
                raise ValueError('Invalid list of upgraded experts')
            idx = torch.tensor(selected,dtype=torch.long,device=device)
            self.rank = torch.full((len(gu),),-1,device=device,dtype=torch.int16)
            self.rank[idx] = torch.arange(len(idx),device=device,dtype=torch.int16)
            self.gu.upgrade(gu,idx)
            self.down.upgrade(down,idx)

    def slots(self,idx):
        if self.rank is None:
            return None
        return self.rank[idx.to(self.rank.device)].to(device=idx.device,dtype=torch.long)

    def forward(self,x,ids,p):

        p = p.to(x.dtype)
        # Accumulate in ascending expert order, including cache decode.
        if x.shape[0] == 1:
            idx,slot = ids[0].sort()
            rank = self.slots(idx)
            g,u = (self.gu.rows(idx,rank) @ x.T).chunk(2,1)
            y = (self.down.rows(idx,rank) @ (F.silu(g)*u)).squeeze(-1)
            return sum((y*p[0,slot,None]).unbind()).unsqueeze(0)

        # Group concurrent experts of similar occupancy into batches of eight.
        # Only shape metadata is synchronized to the host.
        flat = ids.flatten()
        order = flat.argsort()
        counts = torch.zeros(len(self.gu.data),device=x.device,dtype=torch.long)
        counts.scatter_add_(0,flat,torch.ones_like(flat))
        starts = counts.cumsum(0)-counts
        lengths,active = counts.sort(descending=True)
        for i,width in enumerate(lengths[::8].tolist()):
            if width == 0:
                break
            idx = active[8*i:8*i+8]
            offsets = torch.arange(width,device=x.device)[None,:]
            valid = offsets < counts[idx,None]
            pair = order[(starts[idx,None]+offsets).masked_fill(~valid,0)]
            tokens = x[pair//ids.shape[1]]
            rank = self.slots(idx)
            g,u = torch.bmm(tokens,self.gu.rows(idx,rank).transpose(1,2)).chunk(2,-1)
            y = torch.bmm(F.silu(g)*u,self.down.rows(idx,rank).transpose(1,2))
            # Write even padding to distinct locations to avoid racing scatters.
            padded = torch.arange(pair.numel(),device=x.device).view_as(pair)+flat.numel()
            if i == 0:
                partial = x.new_empty((flat.numel()+pair.numel(),x.shape[-1]))
            partial[torch.where(valid,pair,padded)] = y*p.flatten()[pair,None]
        by_expert = ids.argsort(1) + torch.arange(len(ids),device=x.device)[:,None]*ids.shape[1]
        return sum(partial[by_expert].unbind(1))
