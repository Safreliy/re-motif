"""Compare fully packed CompactTable against q1 and exact PLE on the same L00 outputs."""
import json
from pathlib import Path
import time
import torch
from . import PLETable
from .compact import CompactTable
from .local import Intervene, compare
from .probe import ratio


@torch.inference_mode()
def main():
    from ..model19.teacher import Teacher
    from tokenizers import Tokenizer
    t = Teacher(ple_factory=PLETable)
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    layer = t.layer(0)
    docs = []
    for line in Path("data/dev.jsonl").read_text("utf-8-sig").splitlines()[:17]:
        item = json.loads(line)
        assert item["split"]=="dev"
        ids = torch.tensor([tok.encode(item["text"],add_special_tokens=False).ids[:256]],device=t.device)
        docs.append((item["id"],ids,t.step(layer,t.embed(ids),ids)))
    del layer
    layer = t.layer(1)
    emb = layer.ple.ple_embedding
    exact = Intervene(emb.ngram_embedding)
    torch.cuda.synchronize()
    start = time.monotonic()
    compact = CompactTable()
    torch.cuda.synchronize()
    assert compact.storage_bytes==2642559192
    report = dict(build_s=time.monotonic()-start,bytes=compact.storage_bytes,docs=[])
    result = {}

    def ple_hook(m,a,out):
        result["ple"] = out

    def experts_hook(m,a,out):
        result["x"],result["ids"],_ = a

    layer.ple.register_forward_hook(ple_hook)
    layer.mlp.experts.register_forward_hook(experts_hook)
    for doc,ids,h in docs:
        outputs = {}
        for mode in ("exact","q1","compact"):
            result = {}
            if mode=="compact":
                emb.ngram_embedding = compact
            else:
                exact.mode = mode
                emb.ngram_embedding = exact
            result["out"] = t.step(layer,h.clone(),ids)
            outputs[mode] = result
        rowids = exact.ids
        before = exact(rowids)
        after = compact(rowids)
        report["docs"].append(dict(doc=doc,tokens=ids.numel(),
            q1=compare(outputs["exact"],outputs["q1"]),
            compact=compare(outputs["exact"],outputs["compact"]),
            delta=compare(outputs["q1"],outputs["compact"]),
            row_rel=ratio(after.float(),before.float())))
    report["peak_alloc"] = torch.cuda.max_memory_allocated()
    report["peak_reserved"] = torch.cuda.max_memory_reserved()
    path = Path("summaries/ple_compact.json")
    path.with_suffix(".tmp").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
