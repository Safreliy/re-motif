"""Paired compact vs compact+hot with the exact same L00 output; calibration first."""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import torch
from . import PLETable
from .compact_hot import CompactHotTable
from .local import Intervene,compare


def profile(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    value = fn()
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    return value,dict(before=before,after=after,peak_alloc=peak,
                      peak_reserved=torch.cuda.max_memory_reserved(),temporary=peak-after)


@torch.inference_mode()
def main():
    from ..model19.teacher import Teacher
    from tokenizers import Tokenizer
    t = Teacher(ple_factory=PLETable)
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    hot,build = profile(CompactHotTable)
    assert len(hot.hot_ids)==223170 and hot.storage_bytes==2672017634
    assert all(x.is_cuda for x in hot.buffers())
    report = dict(pid=os.getpid(),train_sha256=hashlib.sha256(Path("data/train.jsonl").read_bytes()).hexdigest(),
                  ids_sha256=hot.ids_sha256,rows_sha256=hot.rows_sha256,build=build,
                  buffers={k:v.nbytes for k,v in hot.named_buffers()},docs=[])
    layer = t.layer(0)
    docs = []
    for split in ("calibration","dev"):
        for group,root in [("technical",Path(".")),("prose",Path("prose"))]:
            n = 17 if split=="dev" and group=="technical" else 4
            lines = (root/f"data/{split}.jsonl").read_text("utf-8-sig").splitlines()
            assert len(lines)>=n
            for line in lines[:n]:
                item = json.loads(line)
                assert item["split"]==split
                ids = torch.tensor([tok.encode(item["text"],add_special_tokens=False).ids[:256]],device=t.device)
                docs.append((split,group,item["id"],ids,t.step(layer,t.embed(ids),ids)))
    del layer
    layer = t.layer(1)
    emb = layer.ple.ple_embedding
    exact = Intervene(emb.ngram_embedding)
    tables = dict(exact=exact,compact=hot.base,hot=hot)
    result = {}

    def ple_hook(m,a,out):
        result["ple"] = out

    def experts_hook(m,a,out):
        result["x"],result["ids"],_ = a

    layer.ple.register_forward_hook(ple_hook)
    layer.mlp.experts.register_forward_hook(experts_hook)
    for split,group,doc,ids,h in docs:
        outputs = {}
        for name,table in tables.items():
            emb.ngram_embedding = table
            result = {}
            result["out"] = t.step(layer,h.clone(),ids)
            outputs[name] = result
        rows = exact.ids
        hits = torch.isin(rows.cpu(),hot.hot_ids.cpu().long()).to(rows.device)
        a,pa = profile(lambda:hot.base(rows))
        b,pb = profile(lambda:hot(rows))
        assert torch.equal(b,torch.where(hits[...,None],exact.source(rows),a))
        report["docs"].append(dict(split=split,group=group,doc=doc,tokens=ids.numel(),
            hits=hits.sum().item(),rows=rows.numel(),unique=rows.unique().numel(),
            compact=compare(outputs["exact"],outputs["compact"]),
            hot=compare(outputs["exact"],outputs["hot"]),temp_compact=pa,temp_hot=pb))
        del a,b,outputs
    cal = [r for r in report["docs"] if r["split"]=="calibration"]
    report["calibration_delta"] = mean(r["hot"]["out"]-r["compact"]["out"] for r in cal)
    path = Path("summaries/ple_compact_hot.json")
    path.with_suffix(".tmp").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
