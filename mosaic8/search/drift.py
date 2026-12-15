"""Dev only. Factor encoder-side effects and probe centroid alignment at fixed queries."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from mosaic8.search.evaluate import read, evaluate
from mosaic8.search.index import sha, load_index


def shift_stats(before,after):
    delta = after-before
    mean = delta.mean(axis=0,dtype=np.float64).astype(np.float32)
    energy = np.square(delta).sum(dtype=np.float64)/len(delta)
    alignment = np.sum(before*after,axis=1)
    return mean, dict(mean_cos=float(alignment.mean()), p05_cos=float(np.quantile(alignment,.05)),
                      rms_move=float(np.sqrt(energy)),mean_move=float(np.linalg.norm(mean)),
                      centroid_share=float((mean@mean)/max(energy,1e-30)))


def run(args):
    start = time.perf_counter()
    info = json.loads(args.info.read_text(encoding="utf8"))
    if info["split"]!="dev" or info["query_limit"]!=96 or info["batch"]!=64:
        raise ValueError("only standard dev allowed")
    source = Path("data")/info["domain"]
    for name,field in [("dev","queries_sha256"),("docs","docs_sha256")]:
        if sha(source/(name+".jsonl"))!=info[field]:
            raise ValueError("changed source")
    docs = read(source/"docs.jsonl")
    qs = read(source/"dev.jsonl")
    d0,m0 = load_index(Path("cache")/info["domain"],docs)
    d1,m1 = load_index(Path(info["index_path"]),docs)
    if m0["sha256"]!=info["baseline"]["sha256"] or m1["sha256"]!=info["rebuilt"]["sha256"]:
        raise ValueError("changed indexes")
    path = Path(info["map_path"])
    if sha(path)!=info["map_sha256"]:
        raise ValueError("changed map")
    qpath = path.with_suffix(".dev.npy")
    q0 = np.load(args.base)
    q1 = np.load(qpath)
    dmean,ds = shift_stats(d0,d1)
    qmean,qs_stats = shift_stats(q0,q1)
    result = dict(input_sha256=sha(args.info),code_sha256=sha(__file__),
                  q0_sha256=sha(args.base),q1_sha256=sha(qpath),map_sha256=sha(path),
                  docs=ds,queries=qs_stats,centroid_cos=float(qmean@dmean/
                  max(np.linalg.norm(qmean)*np.linalg.norm(dmean),1e-30)),runs={})
    args.out.mkdir(exist_ok=True,parents=True)

    def score(name,documents,queries):
        out = args.out/(name+".jsonl")
        result["runs"][name] = dict(**evaluate(docs,qs,documents,queries,out),sha256=sha(out))
        print(name,result["runs"][name],flush=True)

    score("base",d0,q0)
    score("query_only",d0,q1)
    score("both",d1,q1)
    for run,field in [("query_only","fixed"),("both","reindex")]:
        if result["runs"][run]["sha256"]!=info[field+"_sha256"]:
            raise ValueError("query path differs from recorded reindex")
    score("doc_only",d1,q0)
    score("half",d0*.5+d1*.5,q1)
    score("mean_only",d0+dmean,q1)
    score("mean_removed",d1-dmean,q1)
    result["seconds"] = time.perf_counter()-start
    (args.out/"drift.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--info",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path("ce/swappilot/fiqa.dev.00.base.0.fixed.base.npy"))
    run(p.parse_args())
