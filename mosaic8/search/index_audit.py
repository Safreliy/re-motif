"""Verify full rebuilds and compare them to the same map on the original index."""
import argparse
import json
from pathlib import Path

import numpy as np

from mosaic8.search.compare import compare
from mosaic8.search.index import sha


def audit(data, folder, domain, method, split, out, plan=None):
    root = data/domain
    docs = sha(root/"docs.jsonl")
    queries = root/("test.labeled.jsonl" if split == "test" else "dev.jsonl")
    records, fixed, rebuilt = [], [], []
    config = json.loads(plan.read_text(encoding="utf-8-sig")) if plan else None
    for seed in (81,82,83):
        stem = f"{domain}.{split}.{method}.{seed}"
        meta = json.loads((folder/f"{stem}.indexes.{domain}.json").read_text(encoding="utf8"))
        for key, value in dict(domain=domain, map_domain=domain, seed=seed, split=split,
                               docs_sha256=docs, queries_sha256=sha(queries), batch=64,
                               query_limit=96, dtype="float16", attention="sdpa").items():
            if meta[key]!=value:
                raise ValueError((key,meta[key],value))
        if config:
            name = meta["map_path"].replace(chr(92),"/")
            if config["paths"][name]["sha256"]!=meta["map_sha256"]:
                raise ValueError("unknown map")
            if config["datasets"][domain]["index"]!=meta["baseline"]["sha256"]:
                raise ValueError("unexpected index")
        if meta["baseline"]["config"]!=meta["rebuilt"]["config"]:
            raise ValueError("different document order or truncation")
        for mode, files in (("fixed",fixed),("reindex",rebuilt)):
            path = folder/f"{stem}.{mode}.{domain}.jsonl"
            if sha(path)!=meta[mode+"_sha256"]:
                raise ValueError(path)
            files.append(path)
        records.append(meta)
    if len({r["baseline"]["sha256"] for r in records})!=1:
        raise ValueError("different base matrices")
    if len({r["map_sha256"] for r in records})!=3:
        raise ValueError("duplicate map")
    result = compare(queries, fixed, rebuilt, out)
    for mode, prefix in (("fixed","base"),("reindex","candidate")):
        for k in ("ndcg10","recall50"):
            if not np.allclose(result["all"][k][prefix+"_seeds"],
                               [r[mode+"_metrics"][k] for r in records], atol=1e-10,rtol=0):
                raise ValueError("inconsistent metrics")
    result["runs"] = records
    out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--domain",choices=["pg","fiqa"],required=True)
    p.add_argument("--method",required=True)
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--plan",type=Path)
    p.add_argument("--out",type=Path,required=True)
    audit(**vars(p.parse_args()))
