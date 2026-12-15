"""Join test judgments only after a hashed list of variants and inputs has been frozen."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import zipfile

from mosaic8.data.prepare import digest, rows, write
from mosaic8.data.pgset import HERE
from mosaic8.search.index import sha

PROTOCOL = "6c4af6ef332f2ad3ef6085353e569017de80368faf8358e78052dac10ce342ce"


def validate_lock(path, expected, root):
    if sha(path)!=expected:
        raise ValueError("unexpected lock hash")
    lock = json.loads(path.read_text(encoding="utf-8-sig"))
    if (lock.get("protocol_sha256")!=PROTOCOL or not lock.get("created_utc")
            or not lock.get("variants") or not lock.get("files")):
        raise ValueError("incomplete freeze")
    for key,target in lock["files"].items():
        if isinstance(target,dict):
            target = target["sha256"]
        item = root/Path(key.replace("\\","/"))
        if not item.is_relative_to(root) or ".." in item.parts or sha(item)!=target:
            raise ValueError(f"changed frozen file: {key}")
    return lock


def fiqa_labels(path):
    if digest(path)!="32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02":
        raise ValueError("wrong corpus archive")
    labels = defaultdict(list)
    with zipfile.ZipFile(path) as z:
        for line in z.read("fiqa/qrels/test.tsv").decode().splitlines()[1:]:
            q,d,g = line.split()
            if int(g)!=1:
                raise ValueError("expected binary positive judgments")
            labels[q].append(d)
    return labels


def join(queries,labels,docs,forbidden):
    if set(q["id"] for q in queries)!=set(labels) or len(queries)!=len(labels):
        raise ValueError("test split differs from held-out qrels")
    out = []
    for q in queries:
        pages = labels[q["id"]]
        if not pages or not set(pages)<=docs or forbidden.intersection(pages):
            raise ValueError("missing or invalid judgment")
        if "pos" in q or len(set(pages))!=len(pages):
            raise ValueError("duplicate judgment")
        out.append(dict(q,pos=pages,neg=[]))
    return out


def run(args):
    validate_lock(args.lock,args.lock_sha,args.run)
    summary = json.loads((HERE/"metadata/manifest.json").read_text(encoding="utf8"))
    audit = json.loads((HERE/"pg-audit.json").read_text(encoding="utf8"))
    if digest(args.pg_labels)!=audit["qrels_sha"]:
        raise ValueError("PG judgments differ from recorded digest")
    for domain in ("pg","fiqa"):
        for name,info in summary[domain].items():
            if digest(args.data/domain/(name+".jsonl"))!=info["sha256"]:
                raise ValueError(f"changed {domain}/{name}")
    for domain in ("pg","fiqa"):
        source = args.data/domain
        docs = {d["page"] for d in rows(source/"docs.jsonl")}
        forbidden = set()
        if domain=="pg":
            for split in ("train2","dev","diag"):
                forbidden.update(p for q in rows(source/(split+".jsonl")) for p in q["pos"]+q["neg"])
            labels = {x["id"]:x["pos"] for x in rows(args.pg_labels)}
        else:
            labels = fiqa_labels(args.root/"fiqa.zip")
        merged = join(list(rows(source/"test.jsonl")),labels,docs,forbidden)
        write(source/"test.labeled.jsonl",merged)
    print(json.dumps(dict(lock_sha256=args.lock_sha,pg_qrels_sha256=audit["qrels_sha"])))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--lock-sha",required=True)
    p.add_argument("--root",type=Path,required=True,help="directory containing fiqa.zip")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--run",type=Path,default=Path("."))
    p.add_argument("--pg-labels",type=Path,default=HERE/"pg-qrels.jsonl")
    run(p.parse_args())
