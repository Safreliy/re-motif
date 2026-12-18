"""Freeze text evaluation variants using calibration and weight receipts only."""
import argparse
import hashlib
import json
from pathlib import Path
from .plans import model_plan


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def receipt_path(roots,name):
    if name=="prose.json" and roots==[Path("summaries")]:
        return Path("prose/summaries/prose.json")
    return next(p/name for p in roots if (p/name).is_file())


def freeze(roots,names):
    def path(name):
        return receipt_path(roots,name)
    def read(name):
        return json.loads(path(name).read_bytes())
    source = read("ops_source.json")
    assert len(source["shards"])==33 and source["revision"]=="96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert names and len(set(names))==len(names)
    out = dict(revision=source["revision"],teacher=sha(path("ops_source.json")),
               tech=sha(path("pilot.json")),prose=sha(path("prose.json")),
               tokenizer=read("network_full176.json")["tokenizer"],variants={})
    for name in names:
        if name in ("bank40","b7"):
            manifest = read("banks_B7_0_40.json" if name=="b7" else "banks_all_K176_q4x131_0_40.json")
            paths = model_plan(176,"dp")[name]
            assert all(manifest[str(i)]["path"]==p for i,p in paths.items())
            info = dict(banks={p:manifest[str(i)]["sha256"] for i,p in paths.items()})
        elif name=="mixed40":
            info = dict(upgrade=138,energy=sha(path("energy.json")))
        else:
            assert name in ("t4","t8","m8","m8q2","m12")
            suffix = "" if name=="t4" else "_"+name
            plan = f"dp_plan{suffix}.json"
            meta = f"dp_calibration{suffix}.json"
            bits,cal = read(plan),read(meta)
            receipts = read("teacher_all.json" if name=="t4" else "teacher_domain.json")
            hashes = {str(r["layer"]):r["sha256"] for r in receipts if r["split"]=="calibration"}
            docs = list(range(200000,200008 if name in ("t8","m12") else 200004))
            if name.startswith("m"):
                docs.extend(range(250000,250004))
            assert set(bits)==set(cal)==set(hashes)==set(map(str,range(40)))
            for i,row in cal.items():
                assert row["calibration_sha256"]==hashes[i] and row["docs"]==list(map(str,docs))
                assert row["n"]==256*len(docs) and row["bits"]==bits[i] and len(bits[i])==256
                assert set(bits[i])<={0,2,3,4,5,6} and 0<3*row["payload"]<=805502976
                assert name!="m8q2" or min(bits[i])>=2
            info = dict(plan=plan,sha256=sha(path(plan)),metadata=sha(path(meta)))
        out["variants"][name] = info
    return out


def documents(split):
    from tokenizers import Tokenizer
    import struct
    assert split in ("dev","test")
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    seen = set()
    for corpus,root in (("pilot",Path("data")),("prose",Path("prose/data"))):
        path = root/f"{split}.jsonl"
        manifest = json.loads(receipt_path([Path("summaries")],corpus+".json").read_bytes())
        receipt = manifest["files"][split]
        assert sha(path)==receipt["sha256"]
        lines = path.read_text("utf-8-sig").splitlines()
        expected = [r for r in manifest["docs"] if r["split"]==split]
        assert len(lines)==len(expected)==receipt["n"]
        for line,r in zip(lines,expected,strict=True):
            doc = json.loads(line)
            assert all(doc[k]==r[k] for k in ("id","domain","split","sha256"))
            assert hashlib.sha256(doc["text"].encode()).hexdigest()==r["sha256"]
            assert (doc["domain"]=="prose")==(corpus=="prose")
            ids = tok.encode(doc["text"],add_special_tokens=False).ids[:256]
            assert 2<=len(ids)<=256
            token_sha = hashlib.sha256(struct.pack(f"<{len(ids)}i",*ids)).hexdigest()
            assert token_sha not in seen and r["id"] not in seen
            seen.update((token_sha,r["id"]))
            yield corpus,r["id"],ids,token_sha


def sql_tasks(split):
    from mosaic19.protocol.final_sql import prompts
    assert split in ("dev","test")
    record = json.loads(Path(f"summaries/sql_{split}.json").read_bytes())
    tasks = prompts(split)
    assert tasks and all(0<len(d["ids"])<=256 for d in tasks)
    assert record["tokenizer"]==sha(Path("model/tokenizer.json"))
    assert record["source"]==sha(Path(f"data/spider/{split}.jsonl"))
    assert record["tasks"]==[dict(length=len(d["ids"]),**{k:v for k,v in d.items() if k!="ids"}) for d in tasks]
    return tasks


def sql_score(tasks,predict):
    from mosaic19.protocol.final_sql import summarize
    return summarize(tasks,[predict(d["ids"],d["choices"]) for d in tasks])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variants",nargs="+")
    p.add_argument("--roots",type=Path,nargs="+",default=[Path("summaries")])
    p.add_argument("--evaluate",choices=["dev","test"])
    p.add_argument("--expected")
    args = p.parse_args()
    manifest = freeze(args.roots,args.variants)
    key = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    print(json.dumps(manifest,sort_keys=True),key,flush=True)
    if not args.evaluate:
        return
    if args.expected!=key or args.roots!=[Path("summaries")]:
        p.error("Expected frozen digest and local summaries")
    if args.evaluate=="test" and args.variants not in (["bank40","b7","t4","m8"],["bank40","b7","t4","m12"]):
        p.error("Unexpected variant set")
    evaluate(manifest,key,args.evaluate)


def evaluate(manifest,key,split):
    import torch
    from .teacher import Teacher
    from .network import run_layers
    from .metrics import score,aggregate
    dest = Path(f"summaries/network_frozen_{split}.json")
    if dest.exists():
        raise FileExistsError(dest)
    assert sha(Path("model/tokenizer.json"))==manifest["tokenizer"]
    variants = manifest["variants"]
    for info in variants.values():
        for file,h in info.get("banks",{}).items():
            assert sha(Path(file))==h
    rows,inputs = [],[]
    n = 0
    for corpus,doc_id,ids,token_sha in documents(split):
        inputs.append(torch.tensor(ids)[None,:])
        rows.append(dict(id=doc_id,domain="prose" if corpus=="prose" else None,token_sha256=token_sha))
        n += corpus=="pilot"
    # Restore the technical document strata for paired bootstrap.
    meta = json.loads(Path("summaries/pilot.json").read_bytes())
    domains = {d["id"]:d["domain"] for d in meta["docs"] if d["split"]==split}
    for r in rows[:n]:
        r["domain"] = domains[r["id"]]
    hashes = {"tech":sha(Path(f"data/{split}.jsonl")),"prose":sha(Path(f"prose/data/{split}.jsonl"))}
    questions = sql_tasks(split)
    inputs.extend(torch.tensor(task["ids"])[None,:] for task in questions)
    configs = {name:{i:name for i in range(40)} for name in variants}
    energy = json.loads(Path("summaries/energy.json").read_bytes()) if "mixed40" in variants else None
    def make(name,i,source):
        info = variants[name]
        if "plan" in info:
            from mosaic19.controls.packed import load_dp
            return load_dp("model",i,device=t.device,plan="summaries/"+info["plan"]).eval()
        if "banks" in info:
            from mosaic19.bank import Bank
            return Bank(model_plan(176,"dp")[name][i]).eval()
        from mosaic19.inference.packed import Experts
        return Experts(source.gate_up_proj,source.down_proj,2,selected=energy["order"][i][:138]).eval()
    with torch.inference_mode():
        t = Teacher()
        states = run_layers(t,inputs,configs,make)
        mixer,head = t.mixer(),t.head()
        from mosaic19.protocol.final_sql import evaluate as evaluate_sql
        logits = {name:torch.cat([head(mixer(h.to(t.device))[:,-1]).float().cpu()
                                 for h in batch[len(rows):]]) for name,batch in states.items()}
        sql = evaluate_sql(questions,logits)
        for j,ids in enumerate(inputs[:len(rows)]):
            hidden = {name:mixer(batch[j].to(t.device)) for name,batch in states.items()}
            rows[j]["metrics"] = score(head,hidden,ids.to(t.device))
    assert freeze([Path("summaries")],list(variants))==manifest
    def group(part):
        return dict(rows=part,summary={k:aggregate([r["metrics"][k] for r in part]) for k in states})
    result = dict(**group(rows[:n]),prose=dict(data=hashes["prose"],**group(rows[n:])),
                  sql=sql,sql_sha256=sha(Path(f"summaries/sql_{split}.json")),
                  split=split,manifest=manifest,frozen_sha256=key,data=hashes["tech"],tokenizer=manifest["tokenizer"])
    with dest.open("x") as f:
        json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
