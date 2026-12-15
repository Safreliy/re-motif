"""Public split IDs, hashes and a passage-to-page table without held-out judgments."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from mosaic8.data.expand import norm
from mosaic8.data.pgset import HERE
from mosaic8.data.prepare import digest, rows, write


def blind(folder):
    audit = json.loads((HERE/"pg-audit.json").read_text(encoding="utf8"))
    path = folder/"test.jsonl"
    write(path,(
        dict(id="pg-test-"+d["id"]+"-"+lang,lang=lang,text=d[lang],family=d["family"],
             source="DBA Stack Exchange" if lang=="en" else "DBA Stack Exchange translation",
             question_id=d["qid"])
        for d in rows(HERE/"dba_test.jsonl") for lang in ["en","ru"]))
    if digest(path)!=audit["query_sha"]:
        raise ValueError("changed PG test queries")


def inspect(data, save):
    save.mkdir(exist_ok=True,parents=True)
    summary = {}
    split_ids = {}
    for domain in ["pg","fiqa"]:
        folder = data/domain
        source = folder/"docs.jsonl"
        doc_ids = {}
        h = sha256()
        texts = Counter()
        for d in rows(source):
            if d["id"] in doc_ids:
                raise ValueError("duplicate passage")
            doc_ids[d["id"]] = d["page"]
            h.update(json.dumps([d["id"],d["text"]],ensure_ascii=False).encode())
            texts[sha256(norm(d["text"]).encode()).digest()] += 1
        if domain=="pg":
            table = "id\tpage\n"+"".join(f"{k}\t{v}\n" for k,v in doc_ids.items())
            (save/"pg-passages.tsv").write_bytes(table.encode())
        pages = set(doc_ids.values())
        summary[domain] = dict(docs=dict(sha256=digest(source),sha_text=h.hexdigest(),
             passages=len(doc_ids),pages=len(pages),normalized_repeats=len(doc_ids)-len(texts)))
        split_ids[domain] = {}
        seen = set()
        refs = set()
        for name in (["train","train2","dev","diag","test"] if domain=="pg" else ["train","dev","test"]):
            path = folder/(name+".jsonl")
            qs = list(rows(path))
            ids = [q["id"] for q in qs]
            if len(set(ids))!=len(ids):
                raise ValueError("duplicate query id")
            if name=="test" and any("pos" in q or "neg" in q for q in qs):
                raise ValueError("blind file should have no judgments")
            labeled = {p for q in qs for k in ["pos","neg"] for p in q.get(k,[])}
            if labeled-pages:
                raise ValueError("unknown document")
            if not (name=="train" and domain=="pg"):
                normalized = {norm(q["text"]) for q in qs}
                if seen & normalized or len(normalized)!=len(qs):
                    raise ValueError("overlapping query text")
                seen.update(normalized)
                if domain=="pg" and refs & labeled:
                    raise ValueError("overlapping pages")
                refs.update(labeled)
            split_ids[domain][name] = ids
            summary[domain][name] = dict(sha256=digest(path),queries=len(ids),
                families=len(set(q["family"] for q in qs)),languages=Counter(q["lang"] for q in qs))
    for k,record in [("splits",split_ids),("manifest",summary)]:
        (save/(k+".json")).write_bytes((json.dumps(record,indent=2)+"\n").encode())
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--save",type=Path,default=Path("metadata"))
    args = p.parse_args()
    blind(args.data/"pg")
    print(json.dumps(inspect(args.data,args.save),indent=2))
