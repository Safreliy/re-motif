"""Trade precision for coverage at fixed extra PLE budget on mixed train IDs."""
import torch
from mosaic19.ple import PLETable, decode, encode
from mosaic19.ple.compact import CompactTable


def gather(base,ids,keys,codes,scales):
    i = torch.searchsorted(keys,ids.int().contiguous()).clamp_max(len(keys)-1)
    rows = decode(codes[i],scales[i],3)
    return torch.where((keys[i]==ids)[...,None],rows,base)


class Table3(torch.nn.Module):
    def __init__(self,model,ids):
        super().__init__()
        self.base = CompactTable(model)
        source = PLETable(model,device='cpu')
        ids = torch.tensor(sorted(ids),dtype=torch.long)
        self.register_buffer('keys3',ids.int().cuda())
        codes = []
        scales = []
        for chunk in ids.split(8192):
            packed,scale = encode(source.dequant(source.raw_rows(chunk).cuda()),3)
            codes.append(packed)
            scales.append(scale)
        self.register_buffer('codes',torch.cat(codes))
        self.register_buffer('scales',torch.cat(scales))
        self.storage_bytes = sum(x.nbytes for x in self.buffers())
        assert self.storage_bytes==self.base.storage_bytes+54*len(ids)

    @property
    def weight(self):
        return self.base.weight

    def forward(self,ids):
        return gather(self.base(ids),ids,self.keys3,self.codes,self.scales)
