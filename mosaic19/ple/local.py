"""Local PLE interventions. Only requested rows are compressed for this ablation."""
import json
import time
from pathlib import Path
import torch
from . import PLETable, encode, decode, payload
from .probe import ratio


def qdq(x, bits):
    return decode(*encode(x,bits),bits)


class Intervene(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.weight = source.weight
        self.mode = "exact"
        self.ids = None

    def fit(self, ids):
        self.hot = ids.flatten().unique(sorted=True).to(self.weight.device)
        x = self.source(self.hot)
        z = qdq(x,1).float()
        gram = z.T@z
        ridge = .01 * gram.diagonal().mean()
        gram.diagonal().add_(ridge)
        self.correction = torch.linalg.solve(gram,z.T@(x.float()-z)).bfloat16()
        self.corrected = self.correction + torch.eye(128,device=z.device,dtype=torch.bfloat16)
        del self.correction
        # Simulate the exact hot-set payload using the real FP8 bytes.
        self.raw = self.source.raw_rows(self.hot).to(self.weight.device)
        self.hot32 = self.hot.int()
        del self.hot
        return {"exact":payload(0), **{f"q{i}":payload(i) for i in (1,2,3,4)},
                "q1_hot":payload(1)+self.raw.nbytes+self.hot32.nbytes+2,
                "q1_ridge":payload(1)+self.corrected.nbytes}

    def forward(self, ids):
        self.ids = ids
        x = self.source(ids)
        if self.mode == "exact":
            return x
        y = qdq(x,int(self.mode[1]))
        if self.mode == "q1_ridge":
            return y @ self.corrected
        if self.mode == "q1_hot":
            i = torch.searchsorted(self.hot32,ids.int().contiguous()).clamp_max(len(self.hot32)-1)
            return torch.where((self.hot32[i]==ids)[...,None],self.source.dequant(self.raw[i]),y)
        return y


def compare(ref,run):
    overlap = (ref["ids"].unsqueeze(-1)==run["ids"].unsqueeze(-2)).any(-1)
    return {**{key:ratio(run[key].float(),ref[key].float()) for key in ("ple","x","out")},
            "overlap":overlap.float().mean().item(),
            "unchanged":overlap.all(-1).float().mean().item()}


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
    dev = [(doc,ids,t.step(layer0,t.embed(ids),ids)) for doc,ids in documents("dev",4)]
    del layer0
    layer = t.layer(1)
    emb = layer.ple.ple_embedding
    intervention = Intervene(emb.ngram_embedding)
    emb.ngram_embedding = intervention
    training = []
    for _,ids in documents("train",8):
        emb(ids,cache=None)
        training.append(intervention.ids.flatten())
    sizes = intervention.fit(torch.cat(training))
    metrics = []
    result = {}

    def ple_hook(m,a,out):
        result["ple"] = out

    def experts_hook(m,a,out):
        result["x"],result["ids"],_ = a

    layer.ple.register_forward_hook(ple_hook)
    layer.mlp.experts.register_forward_hook(experts_hook)
    torch.cuda.synchronize()
    start = time.monotonic()
    for doc,ids,h in dev:
        row = dict(doc=doc,tokens=ids.numel(),metrics={})
        for mode in ["exact",*sizes]:
            intervention.mode = mode
            result = {}
            result["out"] = t.step(layer,h.clone(),ids)
            if "ref" not in row:
                row["ref"] = result
            else:
                row["metrics"][mode] = compare(row["ref"],result)
        del row["ref"]
        metrics.append(row)
    torch.cuda.synchronize()
    report = dict(docs=metrics,bytes=sizes,train_unique=len(intervention.hot32),
                  eval_seconds=time.monotonic()-start,peak_alloc=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    path = Path("summaries/ple_local.json")
    path.with_suffix(".tmp").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
