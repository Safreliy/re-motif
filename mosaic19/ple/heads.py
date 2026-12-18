"""Select PLE heads for a second bit on calibration; pair dev with uniform q1."""
import json
from pathlib import Path
from statistics import mean

import torch

from . import PLETable, payload
from .local import qdq, compare, Intervene


class Mixed(Intervene):
    def forward(self,ids):
        if self.mode != "mixed":
            return super().forward(ids)
        x = self.source(ids)
        y = qdq(x,1)
        y[...,self.heads,:] = qdq(x[...,self.heads,:],2)
        return y


@torch.inference_mode()
def main():
    from ..model19.teacher import Teacher
    from tokenizers import Tokenizer
    t = Teacher(ple_factory=PLETable)
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()

    def documents(split,n):
        for line in Path(f"data/{split}.jsonl").read_text("utf-8-sig").splitlines()[:n]:
            item = json.loads(line)
            assert item["split"] == split
            ids = tok.encode(item["text"],add_special_tokens=False).ids[:256]
            yield item["id"],torch.tensor([ids],device=t.device)

    layer0 = t.layer(0)
    docs = {s:[(doc,ids,t.step(layer0,t.embed(ids),ids)) for doc,ids in documents(s,n)]
            for s,n in [("calibration",4),("dev",17)]}
    del layer0
    layer = t.layer(1)
    emb = layer.ple.ple_embedding
    mod = Mixed(emb.ngram_embedding)
    emb.ngram_embedding = mod
    sizes = emb.ngram_heads_vocab_sizes.tolist()
    train = []
    for _,ids in documents("train",82):
        emb(ids,cache=None)
        train.append(mod.ids.flatten())
    budget = mod.fit(torch.cat(train))
    result = {}

    def ple_hook(m,a,out):
        result["ple"] = out

    def experts_hook(m,a,out):
        result["x"],result["ids"],_ = a

    layer.ple.register_forward_hook(ple_hook)
    layer.mlp.experts.register_forward_hook(experts_hook)

    def run(split,variants):
        nonlocal result
        rows = []
        for doc,ids,h in docs[split]:
            metrics = {}
            for name,heads in {"exact":None,**variants}.items():
                mod.mode = name if heads is None else "mixed"
                mod.heads = heads
                result = {}
                result["out"] = t.step(layer,h.clone(),ids)
                if name=="exact":
                    ref = result
                else:
                    metrics[name] = compare(ref,result)
            rows.append(dict(doc=doc,tokens=ids.numel(),metrics=metrics))
        return rows

    cal = run("calibration",{f"h{i}":[i] for i in range(16)})
    order = sorted(range(16),key=lambda i:mean(row["metrics"][f"h{i}"]["out"] for row in cal))
    variants = {"q1":None,"q1_hot":None,"q1_ridge":None,"q2":None}
    variants.update({f"mixed{k}":order[:k] for k in [1,2,4,8,12]})
    for name,heads in variants.items():
        if heads:
            budget[name] = payload(1)+16*sum(sizes[h] for h in heads)+2  # 16-bit head mask
    dev = run("dev",variants)
    path = Path("summaries/ple_heads.json")
    report = dict(calibration=cal,order=order,dev=dev,train_unique=len(mod.hot32),
                  bytes={k:budget[k] for k in variants},peak=torch.cuda.max_memory_allocated())
    path.with_suffix(".tmp").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
