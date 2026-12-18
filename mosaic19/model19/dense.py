"""K176 dense4 factorial on exact CPU PLE. Reuse bank40 from two matching runs."""
from pathlib import Path
import hashlib
import json
import math
import torch
from .metrics import score
from .network import digest
from .plans import model_plan


def roundtrip(weight):
    from mosaic19.inference.packed import Packed,pack,unpack
    idx = torch.tensor([0,len(weight)//2,len(weight)-1],device=weight.device)
    sample = Packed(weight.index_select(0,idx),4,device=weight.device).rows(slice(None))
    for block in weight.split(max(1,4194304//weight[0].numel())):
        block.copy_(unpack(*pack(block,4),4))
    assert torch.equal(sample,weight.index_select(0,idx))


def internal(module,prefix,inventory):
    for name,child in module.named_modules():
        if isinstance(child,torch.nn.Linear) and min(child.weight.shape)>=256 and name.split(".")[-1]!="gate":
            assert child.bias is None and ".experts." not in name
            inventory[prefix+name] = list(child.weight.shape)
            roundtrip(child.weight)


def references(root):
    files = [root/f"network_{tag}176.json" for tag in ("full","dp")]
    ref,other = (json.loads(p.read_bytes()) for p in files)
    paths = model_plan(176,"full")["bank40"]
    for run in (ref,other):
        assert run["configs"]["bank40"]=={str(i):p for i,p in paths.items()}
    assert ref["tokenizer"]==other["tokenizer"]
    for path in paths.values():
        assert ref["sha256"][path]==other["sha256"][path]
    rows = []
    for a,b,n in ((ref,other,17),(ref["prose"],other["prose"],4)):
        assert a["data"]==b["data"] and len(a["rows"])==n
        for r,s in zip(a["rows"],b["rows"],strict=True):
            assert all(r[k]==s[k] for k in ("id","domain","token_sha256"))
            assert r["metrics"]["bank40"]==s["metrics"]["bank40"]
            rows.append(dict(id=r["id"],domain=r["domain"],token_sha256=r["token_sha256"],
                             metrics={"bank40":r["metrics"]["bank40"]}))
    return ref,rows,paths,{p.name:digest(p) for p in files}


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from mosaic19.bank import Bank
    from mosaic19.ple import PLETable
    from mosaic19.inference.stream import skeleton
    from tokenizers import Tokenizer
    root = Path("summaries")
    dest = root/"network_dense176.json"
    if dest.exists():
        raise FileExistsError(dest)
    ref,rows,paths,sources = references(root)
    assert digest("model/tokenizer.json")==ref["tokenizer"]
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    docs = []
    for file,group,n in (("data/dev.jsonl",ref,17),("prose/data/dev.jsonl",ref["prose"],4)):
        assert digest(file)==group["data"]
        for line in Path(file).read_text("utf-8-sig").splitlines()[:n]:
            d = json.loads(line)
            r = rows[len(docs)]
            assert d["split"]=="dev" and d["id"]==r["id"] and d["domain"]==r["domain"]
            ids = torch.tensor(tok.encode(d["text"],add_special_tokens=False).ids[:256])[None,:]
            assert ids.numel()==256 and hashlib.sha256(ids.int().numpy().tobytes()).hexdigest()==r["token_sha256"]
            docs.append(ids)
    assert len(docs)==21
    t = Teacher()
    base = [t.embed(ids).cpu() for ids in docs]
    inventory = {"embed_tokens":list(t.embedding.shape)}
    from mosaic19.inference.packed import Packed
    packed = Packed(t.embedding,4,embed=True)
    probe = t.embedding[[0,len(t.embedding)//2,-1]].to(t.device)
    roundtrip(probe)
    assert torch.equal(probe,packed.rows(torch.tensor([0,len(t.embedding)//2,len(t.embedding)-1],device=t.device)))
    quant = []
    for ids in docs:
        quant.append(packed.rows(ids.to(t.device)).repeat(1,1,t.config.hc_count).cpu())
    del packed
    t.embedding = None
    states = dict(io=quant,internal=base,dense4=list(quant))
    del base,quant
    for i,path in paths.items():
        assert digest(path)==ref["sha256"][path]
        layer,_ = skeleton(t,i)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = PLETable(t.root)
        layer.mlp.experts = Bank(path).eval()
        for name,batch in states.items():
            if name=="internal":
                internal(layer,f"layers.{i}.",inventory)
            for j,ids in enumerate(docs):
                batch[j] = t.step(layer,batch[j].to(t.device),ids).cpu()
        del layer
        print("dense layer",i,flush=True)
    mixer = t.mixer()
    for name,batch in states.items():
        if name=="internal":
            internal(mixer,"mixer.",inventory)
        states[name] = [mixer(h.to(t.device)).cpu() for h in batch]
    head = t.head()
    inventory["lm_head"] = list(head.weight.shape)
    assert len(inventory)==426 and sum(math.prod(s) for s in inventory.values())==2796027904
    for name in ("internal","io","dense4"):
        if name=="io":
            roundtrip(head.weight)
        for r,h,ids in zip(rows,states[name],docs,strict=True):
            m = score(head,{"teacher":h.to(t.device)},ids.to(t.device))["teacher"]
            r["metrics"][name] = {k:m[k] for k in ("targets","nll","correct")}
    for r in rows:
        r["metrics"]["bank40"].pop("kl_sum",None)
    result = dict(sources=sources,sha256=ref["sha256"],tokenizer=ref["tokenizer"],inventory=inventory,
                  data=ref["data"],rows=rows[:17],prose=dict(data=ref["prose"]["data"],rows=rows[17:]),
                  peak_allocated=torch.cuda.max_memory_allocated())
    with dest.open("x") as f:
        json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
