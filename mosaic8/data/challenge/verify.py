"""Verify a sealed auxiliary EN set. Requires the already released PG labels."""
import argparse
import json
from pathlib import Path

from mosaic8.data.expand import norm
from mosaic8.data.prepare import rows, digest, write

HERE = Path(__file__).parent


def create(pg,labels,out):
    source = HERE/"proposed.jsonl"
    blind = HERE/"blind.jsonl"
    audit = HERE/"review.jsonl"
    proposals = list(rows(source))
    reviewed = {r["id"]:r for r in rows(audit)}
    if len(proposals)!=len(reviewed) or set(x["id"] for x in proposals)!=set(reviewed):
        raise ValueError("expected one review for each proposed item")
    if list(rows(blind))!=[{k:q[k] for k in ("id","en","pair")} for q in proposals]:
        raise ValueError("different blind questions")
    used = set()
    texts = set()
    manifest = json.loads((HERE.parent/"metadata/manifest.json").read_text(encoding="utf8"))["pg"]
    for split in ("train","train2","diag","dev","test"):
        file = pg/(split+".jsonl")
        if digest(file)!=manifest[split]["sha256"]:
            raise ValueError("different corpus split")
        for q in rows(file):
            texts.add(norm(q["text"]))
            used.update(q.get("pos",[])+q.get("neg",[]))
    if digest(labels)!=json.loads((HERE.parent/"pg-audit.json").read_text(encoding="utf8"))["qrels_sha"]:
        raise ValueError("changed test judgments")
    used.update(p for q in rows(labels) for p in q["pos"])
    if digest(pg/"docs.jsonl")!=manifest["docs"]["sha256"]:
        raise ValueError("unexpected source")
    pages = {r["page"] for r in rows(pg/"docs.jsonl")}
    excluded = {}
    keep = []
    for q in proposals:
        key = q["id"]
        pos = sorted(set(reviewed[key]["pos"]))
        candidates = set(pos+q["pair"])
        if q["target"] not in pos:
            excluded[key] = "not independently confirmed"
        elif candidates & used:
            excluded[key] = "page overlap"
        elif candidates-pages:
            excluded[key] = "page missing"
        elif norm(q["en"]) in texts:
            excluded[key] = "duplicate"
        else:
            texts.add(norm(q["en"]))
            keep.append(dict(id=key,text=q["en"],lang="en",family=q["family"],
                             pos=pos,neg=[],source="synthetic-challenge"))
    groups = [{q["family"],*q["pos"]} for q in keep]
    for _ in keep:
        merged = [set.union(*(h for h in groups if g & h)) for g in groups]
        if merged==groups:
            break
        groups = merged
    for q,g in zip(keep,groups):
        q["family"] = "+".join(sorted(k for k in g if not k.endswith(".html")))
    out.mkdir(parents=True,exist_ok=True)
    write(out/"en.jsonl",keep)
    report = dict(source="PostgreSQL 17.12 documentation",synthetic=True,role="exploratory only",
                  docs_sha256=manifest["docs"]["sha256"],proposed=len(proposals),excluded=excluded,
                  kept=len(keep),families=len(set(q["family"] for q in keep)),
                  hashes={p.name:digest(p) for p in (source,blind,audit,out/"en.jsonl")})
    (out/"manifest.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pg",type=Path,default=Path("data/pg"))
    p.add_argument("--labels",type=Path,default=HERE.parent/"pg-qrels.jsonl")
    p.add_argument("--out",type=Path,default=Path("challenge-check"))
    create(**vars(p.parse_args()))
