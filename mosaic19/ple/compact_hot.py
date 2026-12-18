"""Compact PLE and exact training IDs, with no CPU lookup during inference."""
import hashlib
import torch
from . import PLETable
from .compact import CompactTable
from .hybrid import training_ids


class CompactHotTable(torch.nn.Module):
    def __init__(self,root="model",device="cuda"):
        super().__init__()
        self.base = CompactTable(root,device)
        ids = training_ids(root)
        source = PLETable(root,device="cpu")
        raw = source.raw_rows(ids)
        self.ids_sha256 = hashlib.sha256(ids.int().numpy().tobytes()).hexdigest()
        self.rows_sha256 = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
        self.register_buffer("hot_ids",ids.to(device=device,dtype=torch.int32))
        self.register_buffer("hot_bytes",raw.to(device))
        self.register_buffer("hot_scale",torch.tensor([source.multiplier],device=device,dtype=torch.bfloat16))
        self.storage_bytes = sum(x.nbytes for x in self.buffers())

    @property
    def weight(self):
        return self.base.weight

    def forward(self,ids):
        y = self.base(ids)
        i = torch.searchsorted(self.hot_ids,ids.int().contiguous()).clamp_max(len(self.hot_ids)-1)
        exact = self.hot_bytes[i].view(torch.float8_e4m3fn).bfloat16()*self.hot_scale
        return torch.where((self.hot_ids[i]==ids)[...,None],exact,y)
