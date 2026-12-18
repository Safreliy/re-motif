"""Fully packed PLE: one extra bit on one head, or exact rows for train IDs."""
import json
from pathlib import Path
from unittest.mock import patch

import torch
from . import PLETable, encode, decode
from .probe import Record


def layout(root):
    from ..model19 import Store
    with Store(root) as store:
        return {k:store.get(PLETable.prefix.removesuffix("ngram_embedding.")+k).clone()
                for k in ("ngram_heads_offsets","ngram_heads_vocab_sizes","layer_multipliers")}


def training_ids(root):
    from tokenizers import Tokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
    tok = Tokenizer.from_file(str(Path(root)/"tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    cfg = hf.Qwen4MoeTextConfig.from_pretrained(root,local_files_only=True)
    rec = Record()
    with patch.object(torch.nn,"Embedding",return_value=rec):
        module = hf.Qwen4MoeTextNGramEmbedding(cfg,2048,1)
    for key,buffer in layout(root).items():
        setattr(module,key,buffer)
    ids = []
    for line in Path("data/train.jsonl").read_text("utf-8-sig").splitlines()[:82]:
        doc = json.loads(line)
        assert doc["split"]=="train"
        module(torch.tensor([tok.encode(doc["text"],add_special_tokens=False).ids[:256]]),cache=None)
        ids.append(rec.ids.flatten())
    return torch.cat(ids).unique(sorted=True)


class HotTable(PLETable):
    def __init__(self,root="model",device="cuda"):
        super().__init__(root,1,device)
        ids = training_ids(root)
        source = PLETable(root,device="cpu")
        self.register_buffer("hot_ids",ids.to(device=device,dtype=torch.int32))
        self.register_buffer("hot_bytes",source.raw_rows(ids).to(device))
        self.register_buffer("hot_scale",torch.tensor([source.multiplier],device=device,dtype=torch.bfloat16))
        self.storage_bytes = sum(x.nbytes for x in self.buffers())

    def forward(self,ids):
        y = super().forward(ids)
        i = torch.searchsorted(self.hot_ids,ids.int().contiguous()).clamp_max(len(self.hot_ids)-1)
        exact = self.hot_bytes[i].view(torch.float8_e4m3fn).bfloat16()*self.hot_scale
        return torch.where((self.hot_ids[i]==ids)[...,None],exact,y)


class HybridTable(PLETable):
    def __init__(self,root="model",head=2,device="cuda"):
        super().__init__(root,1,device)
        info = layout(root)
        self.head = head
        self.start = int(info["ngram_heads_offsets"][head])
        n = int(info["ngram_heads_vocab_sizes"][head])
        self.register_buffer("head_index",torch.tensor([head],device=device,dtype=torch.int16))
        self.register_buffer("extra",torch.empty((n,16),device=device,dtype=torch.uint8))
        source = PLETable(root,device="cpu")
        for j in range(0,n,16384):
            end = min(j+16384,n)
            sl = slice(self.start+j,self.start+end)
            raw = source.raw_rows(torch.arange(sl.start,sl.stop))
            planes,scale = encode(self.dequant(raw.to(device)),2)
            self.packed[sl] = planes[:,:16]
            self.extra[j:end] = planes[:,16:]
            self.scale[sl] = scale
        self.storage_bytes = sum(x.nbytes for x in self.buffers())

    def forward(self,ids):
        y = super().forward(ids)
        idx = ids[...,self.head]
        planes = torch.cat((self.packed[idx],self.extra[idx-self.start]),dim=-1)
        y[...,self.head,:] = decode(planes,self.scale[idx],2)
        return y
