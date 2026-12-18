"""CPU-only PLE calibration pilot. Does not allocate a full BF16 table."""
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from . import PLETable, encode, decode, payload, ROWS


class Record(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.empty(0)

    def forward(self, ids):
        self.ids = ids
        return ids.unsqueeze(-1)


def documents():
    from tokenizers import Tokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    config = hf.Qwen4MoeTextConfig.from_pretrained("model",local_files_only=True)
    rec = Record()
    with patch.object(nn,"Embedding",return_value=rec):
        module = hf.Qwen4MoeTextNGramEmbedding(config,2048,1)
    docs = []
    for split,n in [("train",8),("calibration",4),("dev",4)]:
        for line in Path(f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()[:n]:
            doc = json.loads(line)
            ids = tok.encode(doc["text"],add_special_tokens=False).ids[:256]
            module(torch.tensor([ids]),cache=None)
            docs.append((split,doc["id"],rec.ids.squeeze(0).clone()))
    return docs


def ratio(a,b):
    return float((a-b).norm()/b.norm().clamp_min(1e-30))


def evaluate(table,docs,proj):
    train = torch.cat([ids.flatten() for split,_,ids in docs if split=="train"]).unique()
    x = table(train).float()
    # Orthogonal projection fitted only on unique training rows, with BF16 basis.
    basis = torch.linalg.eigh(x.T@x).eigenvectors[:,-16:].bfloat16().float()
    result = []
    for split,doc,ids in docs:
        start = time.perf_counter()
        x = table(ids).float()
        elapsed = time.perf_counter()-start
        if not x.isfinite().all() or not x.norm():
            raise ValueError("invalid PLE")
        seen = torch.isin(ids,train)
        entry = dict(split=split,doc=doc,tokens=len(ids),rows=ids.numel(),
                     unique=ids.unique().numel(),train_hits=seen.sum().item(),
                     cpu_ms=elapsed*1000,row_rms=x.square().mean().sqrt().item(),
                     sha256=hashlib.sha256(table.raw_rows(ids).numpy().tobytes()).hexdigest(),
                     metrics={})
        candidates = {"train_only":x*seen.unsqueeze(-1),
                      "rank16_bf16":(x@basis).bfloat16().float()@basis.T}
        for b in range(1,5):
            candidates[f"q{b}"] = decode(*encode(x,b),b).float()
        truth = x.flatten(1)@proj.T
        for k,y in candidates.items():
            err = (y-x).norm(dim=-1)/x.norm(dim=-1).clamp_min(1e-30)
            entry["metrics"][k] = dict(rel=ratio(y,x),p99=float(err.quantile(.99)),
                                       value_rel=ratio(y.flatten(1)@proj.T,truth))
        result.append(entry)
    return dict(docs=result,train_unique=len(train),scale=table.multiplier,
                bytes={**{f"q{b}":payload(b) for b in range(5)},
                       "rank16_bf16":ROWS*32+128*16*2,
                       "train_only":len(train)*(128+4)+2})


@torch.inference_mode()
def main():
    from ..model19 import Store, BASE
    torch.set_num_threads(4)
    with Store("model") as store:
        proj = store.get(BASE+"layers.1.ple.value_proj.weight").float()
    result = evaluate(PLETable(device="cpu"),documents(),proj)
    output = Path("summaries/ple_pilot.json")
    output.with_suffix(".tmp").write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
    output.with_suffix(".tmp").replace(output)


if __name__ == "__main__":
    main()
