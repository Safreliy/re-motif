"""Dev-only counterfactuals on one resident copy of each K176 bank."""
import hashlib
import json
from pathlib import Path
import time
import torch
from .metrics import score, aggregate
from .network import digest
from .plans import model_plan


def coefficients(ids, coef, centers):
    own = centers[ids.long()] == torch.arange(len(ids),device=ids.device)[:,None]
    member = own.any(1)
    assert member.sum()==len(centers) and own.sum()==len(centers)
    return {"bank40":coef, "drop_noncenters":coef*member[:,None], "diagonal":coef*own},member


def exclusions(member, ids, p):
    mask = ~member[ids.long()]
    return [ids.numel(),int(mask.sum()),float(p.float().sum()),float(p.float()[mask].sum())]


def stream(t,documents,paths,manifest,primary):
    embedded = [t.embed(ids).cpu() for ids in documents]
    states = {k:list(embedded) for k in ("teacher","bank40","drop_noncenters","diagonal")}
    stats = []
    from mosaic19.bank import Bank
    from mosaic19.bank.hybrid import diagonal
    for i,path in paths.items():
        info = json.loads(Path(f"summaries/bank_{Path(path).stem}.json").read_bytes())
        assert info["sha256"]==manifest[str(i)]["sha256"]==digest(path)
        layer = t.layer(i)
        source = layer.mlp.experts
        bank = Bank(path).eval()
        centers = torch.tensor(info["centers"],device=t.device)
        assert centers.shape==(176,) and bank.ids.shape==(256,2)
        assert torch.equal(bank.ids.long(),torch.tensor(info["ids"],device=t.device))
        masks,member = coefficients(bank.ids,bank.coef.clone(),centers)
        official = diagonal(dict(bank.named_buffers()),centers,True)
        assert torch.equal(masks["diagonal"],official["coef"])
        assert official["gain"] is bank.gain
        masks["diagonal"] = official["coef"]
        for name,batch in states.items():
            if name!="teacher":
                layer.mlp.experts = bank
                bank.coef.copy_(masks[name])
            entries = []
            def route(m,a,out):
                entries.append(exclusions(member,a[1],a[2]))
            if name in ("teacher","bank40"):
                handle = layer.mlp.experts.register_forward_hook(route)
            for j,ids in enumerate(documents):
                batch[j] = t.step(layer,batch[j].to(t.device),ids).cpu()
            if name in ("teacher","bank40"):
                handle.remove()
                assert len(entries)==len(batch)
                for group,rows in (("tech",entries[:primary]),("prose",entries[primary:])):
                    n,d,p,q = map(sum,zip(*rows))
                    stats.append(dict(layer=i,model=name,group=group,routes=n,excluded=d,mass=p,excluded_mass=q))
        del layer,bank,source,masks,official
        print("ablation layer",i,flush=True)
    return states,stats


def summarize(rows):
    from mosaic19.protocol.bootstrap import paired
    names = rows[0]["metrics"].keys()
    summary = {k:aggregate([r["metrics"][k] for r in rows]) for k in names}
    comparisons = {}
    for base,model in (("teacher","bank40"),("teacher","diagonal"),("teacher","drop_noncenters"),
                       ("bank40","diagonal"),("bank40","drop_noncenters"),("drop_noncenters","diagonal")):
        sample = [dict(id=r["id"],domain=r["domain"],targets=r["metrics"][base]["targets"],
                       nll_t=r["metrics"][base]["nll"],nll_s=r["metrics"][model]["nll"]) for r in rows]
        key = base+"_to_"+model
        comparisons[key] = paired(sample)
        comparisons[key]["kl"] = sum(r["direct_kl_sum"][key] for r in rows)/sum(s["targets"] for s in sample)
    return dict(summary=summary,rows=rows,contrasts=comparisons)


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("model/tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    def load(file):
        return [json.loads(line) for line in Path(file).read_text("utf-8-sig").splitlines()]
    docs = load("data/dev.jsonl")+load("prose/data/dev.jsonl")
    assert len(docs)==21 and all(d["split"]=="dev" for d in docs)
    documents = [torch.tensor(tokenizer.encode(d["text"],add_special_tokens=False).ids[:256])[None,:] for d in docs]
    manifest = json.loads(Path("summaries/banks_all_K176_q4x131_0_40.json").read_bytes())
    paths = model_plan(176,"full")["bank40"]
    start = time.monotonic()
    t = Teacher()
    states,stats = stream(t,documents,paths,manifest,17)
    mixer,head = t.mixer(),t.head()
    rows = []
    for j,ids in enumerate(documents):
        hidden = {k:mixer(batch[j].to(t.device)) for k,batch in states.items()}
        metrics = score(head,hidden,ids.to(t.device))
        kl = {"teacher_to_"+k:v["kl_sum"] for k,v in metrics.items() if k!="teacher"}
        for base,variants in (("bank40",["diagonal","drop_noncenters"]),("drop_noncenters",["diagonal"])):
            alt = score(head,{"teacher":hidden[base],**{k:hidden[k] for k in variants}},ids.to(t.device))
            for k in variants:
                assert metrics[k]["nll"]==alt[k]["nll"]
                kl[base+"_to_"+k] = alt[k]["kl_sum"]
        rows.append(dict(id=docs[j]["id"],domain=docs[j]["domain"],metrics=metrics,direct_kl_sum=kl,
                         token_sha256=hashlib.sha256(ids.int().numpy().tobytes()).hexdigest()))
    result = dict(**summarize(rows[:17]),prose=summarize(rows[17:]),routes=stats,
                  sha256={path:manifest[str(i)]["sha256"] for i,path in paths.items()},
                  seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    Path("summaries/network_ablate.json").write_text(json.dumps(result,allow_nan=False))
    print(result["summary"],result["prose"]["summary"],flush=True)


if __name__=="__main__":
    main()
