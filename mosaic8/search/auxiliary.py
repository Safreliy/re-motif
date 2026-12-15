"""Apply preregistered lexical and post-CLS comparisons to a fixed-index C/E swap run."""
import argparse
import json
from pathlib import Path

from mosaic8.search.bm25 import evaluate_bm25
from mosaic8.search.compare import compare
from mosaic8.search.evaluate import read
from mosaic8.search.hybrid import run as hybrid
from mosaic8.search.index import sha

SELECTION = Path(__file__).with_name("search_selection.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_run(swap,domain,split,docs,queries):
    if swap["split"]!=split or swap["index"]!="fixed" or swap["args"]["batch"]!=64 or swap["args"]["compact"]:
        raise ValueError("expected fixed BGE, standard query batcher and same split")
    hashes = swap["data"][domain].values()
    if sha(docs) not in hashes or sha(queries) not in hashes:
        raise ValueError("corpus or judgments mismatch")


def run(args):
    swap = load(args.swap/"swap.json")
    variants = {v["id"]:v for v in load(SELECTION)["variants"]}
    args.out.mkdir(exist_ok=True,parents=True)
    summary = dict(split=args.split,selection_sha256=sha(SELECTION),swap_sha256=sha(args.swap/"swap.json"))
    for domain in ("pg","fiqa"):
        root = args.data/domain
        docs = root/"docs.jsonl"
        queries = root/("dev.jsonl" if args.split=="dev" else "test.labeled.jsonl")
        check_run(swap,domain,args.split,docs,queries)
        qs = read(queries)
        stem = f"{domain}.{args.split}"
        cfg = variants["hybrid_"+domain]
        lexical = args.out/f"{stem}.bm25.jsonl"
        evaluate_bm25(docs,qs,lexical)
        lex = read(lexical)
        dense,combined = {},{}
        for rec in swap["runs"].values():
            if rec["return_step"]:
                continue
            if rec["role"]=="base":
                label = "base"
            elif rec["map_domain"]==domain and "address" in rec["roles"]:
                label = str(rec["seed"])
            else:
                continue
            item = rec["results"][domain]
            ranks = args.swap/item["ranks"]
            if label in dense or sha(ranks)!=item["ranks_sha256"]:
                raise ValueError("duplicate seed or changed ranks")
            dense[label] = ranks
            combined[label] = args.out/f"{stem}.{label}.rrf.jsonl"
            hybrid(read(ranks),lex,qs,cfg["weight"],cfg["k"],combined[label])
        seeds = sorted(k for k in dense if k!="base")
        if not seeds:
            raise ValueError("no trained maps")
        base = [dense["base"]]
        paired = dict(bm25=(base,[lexical]),rrf=(base,[combined["base"]]),
                      rrf_maps=([dense[k] for k in seeds],[combined[k] for k in seeds]),
                      maps_with_rrf=([combined["base"]],[combined[k] for k in seeds]))
        if args.post:
            report = load(args.post/f"{stem}.json")
            if not report["exact_return"] or report["queries"]!=sha(queries):
                raise ValueError("return or judgment mismatch")
            if report["index"] not in swap["data"][domain].values():
                raise ValueError("different index")
            if report["runs"]["base"]["ranks_sha256"]!=sha(dense["base"]):
                raise ValueError("different baseline rankings")
            hashes = variants["ridge_"+domain]["sha256"]
            for tag in (["own","foreign","small"] if domain=="fiqa" else ["own","foreign"]):
                meta = report["runs"][tag]
                path = args.post/f"{stem}.{tag}.jsonl"
                if meta["ranks_sha256"]!=sha(path) or hashes["ridge/"+meta["adapter"]+".npz"]!=meta["adapter_sha256"]:
                    raise ValueError("changed post-CLS control")
                paired["ridge_"+tag] = (base,[path])
            paired["ridge_own_vs_foreign"] = (paired["ridge_foreign"][1],paired["ridge_own"][1])
        summary[domain] = dict(seeds=seeds,comparisons={})
        for label,(before,after) in paired.items():
            out = args.out/f"{stem}.{label}.json"
            result = compare(queries,before,after,out)
            summary[domain]["comparisons"][label] = {k:result[k] for k in ("all","ru","en") if k in result}
    (args.out/"summary.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--swap",type=Path,required=True)
    p.add_argument("--post",type=Path)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
