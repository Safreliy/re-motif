"""Resident B3 inference using a sparse union of routes, without expanding the bank."""
import torch
from torch import nn
from torch.nn import functional as F
from .packed import unpack


class PackedBank(nn.Module):
    def __init__(self,state,group=4):
        super().__init__()
        if group<1:
            raise ValueError(group)
        self.group = group
        self.cap = 0
        self.call_log = None
        self.ordered = False
        self.parts = []
        offset = 0
        for bits in (6,5,4,3,2):
            key = f'gate_q{bits}'
            if key not in state:
                continue
            end = offset + len(state[key])
            self.parts.append((bits,offset,end))
            offset = end
        self.k = offset
        assert len(state['gain'])==self.k and state['ids'].shape==state['coef'].shape
        assert 0 <= state['ids'].min() and state['ids'].max()<self.k
        expected = {'ids','coef','gain'} | {f'{w}_{field}{b}' for b,_,_ in self.parts
                                            for w in ('gate','up','down') for field in ('q','s')}
        if set(state)!=expected:
            raise ValueError(f'Incompatible B3 keys: {set(state)^expected}')
        for k,v in state.items():
            self.register_buffer(k,v)

    def weights(self,name,bits,idx):
        return unpack(getattr(self,f'{name}_q{bits}')[idx],getattr(self,f'{name}_s{bits}')[idx],bits)

    def aggregate(self,ids,p):
        # Accumulate p*a per (token,component) first, including repeated destinations.
        t = len(ids)
        ids = ids.reshape(t,-1)
        dest = self.ids[ids].long().flatten(1)
        values = (self.coef[ids].float()*p.reshape(t,-1,1).float()).flatten(1)
        beta = torch.zeros((t,self.k),device=ids.device,dtype=torch.float32)
        if self.ordered:
            # Each source has a single destination. No colliding floating-point writes.
            centers = torch.arange(self.k,device=ids.device)
            beta = ((dest[...,None]==centers)*values[...,None]).sum(1)
        else:
            beta.scatter_add_(1,dest,values)
        if self.call_log is not None:
            before = beta.count_nonzero()
        if self.cap:
            keep = beta.abs().topk(self.cap,dim=1,sorted=False).indices
            beta = torch.zeros_like(beta).scatter_(1,keep,beta.gather(1,keep))
        if self.call_log is not None:
            self.call_log.append(torch.stack((before, beta.count_nonzero())))
        return beta

    def forward(self,x,ids,p):
        beta = self.aggregate(ids,p)
        active = beta.T.ne(0)
        order = active.to(torch.uint8).argsort(dim=1,descending=True)
        counts = active.sum(1)
        result = torch.zeros_like(x,dtype=torch.float32)
        for bits,lo,hi in self.parts:
            lengths,keys = counts[lo:hi].sort(descending=True)
            sizes = lengths.tolist()
            total = len(sizes)-sizes.count(0)
            for i in range(0,total,self.group):
                n = sizes[i]
                idx = keys[i:min(total,i+self.group)]
                centers = lo+idx
                tok = order[centers,:n]
                a = x[tok]
                h = F.silu(a.bmm(self.weights('gate',bits,idx).transpose(1,2)))
                h *= a.bmm(self.weights('up',bits,idx).transpose(1,2))
                h = (h.float()*self.gain[centers,None,:]).to(a.dtype)
                y = h.bmm(self.weights('down',bits,idx).transpose(1,2))
                # Padding always indexes a token with zero beta for this centre.
                weighted = y.float()*beta[tok,centers[:,None],None]
                if self.ordered:
                    # tok is a partial permutation within each center, including padding.
                    temp = result.new_zeros((len(idx),*result.shape))
                    temp.scatter_(1,tok[...,None].expand_as(weighted),weighted)
                    result += temp.sum(0)
                    del temp
                else:
                    result.index_add_(0,tok.flatten(),weighted.flatten(0,1))
        return result.to(x.dtype)


def coalesce(m,device):
    # One allocation for all bank buffers in a layer. Preserve alignment
    # and count every byte, including any end-of-field alignment padding.
    layout = []
    end = 0
    for key,t in m.named_buffers():
        offset = (end+255)//256*256
        end = offset+t.nbytes
        layout.append((key,t,offset,end))
    storage = torch.empty(end,dtype=torch.uint8,device=device)
    for key,t,start,end in layout:
        view = storage[start:end].view(t.dtype).view(t.shape)
        view.copy_(t)
        setattr(m,key,view)
    return m


def from_file(path,device='cuda',group=4,cap=0):
    state = torch.load(path,map_location='cpu',weights_only=True)
    m = PackedBank(state,group)
    m.cap = cap
    return coalesce(m,device)
