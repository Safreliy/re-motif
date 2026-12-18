"""Binary PLE with 4-bit row magnitudes and two BF16 numbers per 256 rows."""
import torch
from . import PLETable, ROWS, decode, encode


def pack_scale(scale):
    blocks = scale.reshape(-1,256).float()
    lo,hi = torch.aminmax(blocks,dim=1,keepdim=True)
    step = ((hi-lo)/15).bfloat16().float()
    code = ((blocks-lo)/step.clamp_min(1e-30)).round_().clamp_(0,15).byte().flatten()
    return code[::2] | (code[1::2]<<4),torch.cat([lo,step],1).bfloat16()


def unpack_scale(code,meta,ids):
    q = (code[ids>>1] >> ((ids & 1)*4).byte()) & 15
    params = meta[ids>>8].float()
    return (params[...,0]+q.float()*params[...,1]).bfloat16().unsqueeze(-1)


class CompactTable(torch.nn.Module):
    def __init__(self,root="model",device="cuda"):
        super().__init__()
        self.register_buffer("weight",torch.empty(0,device=device,dtype=torch.bfloat16))
        self.register_buffer("sign",torch.empty((ROWS,16),device=device,dtype=torch.uint8))
        self.register_buffer("code",torch.empty(ROWS//2,device=device,dtype=torch.uint8))
        self.register_buffer("meta_scale",torch.empty((ROWS//256,2),device=device,dtype=torch.bfloat16))
        self.storage_bytes = sum(t.nbytes for t in self.buffers())
        source = PLETable(root,device="cpu")
        # Align global blocks across safetensor part boundaries.
        for start in range(0,ROWS,16384):
            end = min(start+16384,ROWS)
            i,j = divmod(start,source.shard_rows)
            raw = source.parts[i][j:j+end-start]
            if len(raw)<end-start:
                raw = torch.cat([raw,source.parts[i+1][:end-start-len(raw)]])
            signs,scale = encode(source.dequant(raw.to(device)),1)
            self.sign[start:end] = signs
            codes,meta = pack_scale(scale)
            self.code[start//2:end//2] = codes
            self.meta_scale[start//256:end//256] = meta

    def forward(self,ids):
        return decode(self.sign[ids],unpack_scale(self.code,self.meta_scale,ids),1)
