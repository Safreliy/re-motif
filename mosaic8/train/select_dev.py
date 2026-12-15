"""Recompute development means and hashes from runner summaries only.

Use one canonical summary per run. Seeds are never picked individually.
No query text, labels, individual ranks, or test outputs are inputs.
"""
import argparse
import json
import hashlib
from pathlib import Path
from statistics import mean, stdev
import tarfile


LEARNED = {"address","both","private","micro","axes","mixed","paired",
           "cross","cross_gain","cross_private"}
LORA = {"lora","lora1"}


def summaries(path):
    if path.is_dir():
        for f in sorted(path.rglob("summary.json")):
            yield from summaries(f)
    elif path.suffix == ".json":
        yield str(path),path.read_bytes()
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as tar:
            for f in tar:
                if f.isfile() and f.name.endswith("summary.json"):
                    yield f"{path}!{f.name}",tar.extractfile(f).read()


def rows(paths, seeds=(81,82,83)):
    seen = set()
    ids = {}
    for path in paths:
        for source, body in summaries(Path(path)):
            report = json.loads(body)
            if not {"runs","n_train","args","revision"}.issubset(report):
                continue
            digest = hashlib.sha256(body).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            a = report["args"]
            domain = a["domain"]
            run = a["out"].replace("\\","/").rstrip("/")
            if run in ids:
                raise ValueError(f"conflicting summaries: {run} in {source} and {ids[run]}")
            ids[run] = source
            base = "D" if a.get("compact") else "B" if a.get("parent") else "BGE"
            hashes = {k.replace("\\","/").rsplit("/",1)[-1]:v
                      for k,v in report["sha256"].items()}
            eval_hash = [hashes[k] for k in ("docs.jsonl","dev.jsonl","docs.npy")]
            variants = {}
            for name,v in report["runs"].items():
                if v["seed"] not in seeds:
                    continue
                stem = name.rsplit(".",1)[0]
                variants.setdefault(stem,{})[v["seed"]] = v
            for stem, vs in variants.items():
                if set(vs) != set(seeds):
                    continue
                first = vs[seeds[0]]
                family = first["method"]
                ndcg = [vs[i]["dev"]["ndcg10"] for i in seeds]
                recall = [vs[i]["dev"]["recall50"] for i in seeds]
                maps = [dict(seed=i, path=f"{run}/{stem}.{i}.pt",
                             sha256=vs[i]["map_sha256"], bytes=vs[i]["map_bytes"],
                             ndcg10=vs[i]["dev"]["ndcg10"],recall50=vs[i]["dev"]["recall50"])
                        for i in seeds]
                kind = ("address" if family in LEARNED else
                        "lora" if family in LORA else "control")
                yield dict(domain=domain,base=base,run=run,stem=stem,method=family,
                           role=kind,group=first.get("grouping","contiguous"),
                           ndcg10=mean(ndcg),recall50=mean(recall),
                           sd_ndcg10=stdev(ndcg) if len(seeds)>1 else None,
                           mean_seconds=mean(v["train_seconds"] for v in vs.values()),
                           bytes=mean(v["map_bytes"] for v in vs.values()),
                           n_dev=report["n_dev"],n_docs=report["n_docs"],
                           n_train=report["n_train"],steps=a["steps"],maps=maps,
                           eval_sha256=eval_hash,summary_sha256=digest)


def ordering(row):
    return (-row["ndcg10"],-row["recall50"],row["bytes"],row["run"],row["stem"])


def choose(candidates):
    result = {}
    for domain in ("pg","fiqa"):
        pool = sorted([r for r in candidates if r["domain"]==domain and r["base"]=="BGE"],
                      key=ordering)
        if len({(r["n_dev"],r["n_docs"],tuple(r["eval_sha256"])) for r in pool}) > 1:
            raise ValueError(f"different corpus, queries or fixed index in {domain}")
        best = {}
        for r in pool:
            best.setdefault(r["role"],r)
        if "lora" in best:
            budget = best["lora"]["bytes"] / 4
            affordable = [r for r in pool if r["role"]=="address" and r["bytes"]<=budget]
            if affordable:
                best["exploratory_quarter"] = affordable[0]
        result[domain] = best
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",nargs="+",type=int,default=[81,82,83])
    args = parser.parse_args()
    candidates = sorted(rows(args.inputs,args.seeds),key=ordering)
    report = dict(seeds=args.seeds,selection=choose(candidates),dev=candidates)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for domain, best in report["selection"].items():
        for role,v in best.items():
            print(domain,role,v["run"],v["stem"],v["ndcg10"],v["recall50"],v["bytes"])
