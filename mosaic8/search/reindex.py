"""Re-encode a whole corpus with a domain map. Compare the very same queries."""
import argparse
import json
from pathlib import Path

from mosaic8.search.evaluate import read, evaluate
from mosaic8.search.index import load_index, mapped_folder, sha


def run(args):
    import torch
    from transformers import AutoTokenizer
    from mosaic8.runtime.encode import encode as encode_docs
    from mosaic8.train import apply_map
    from mosaic8.train.__main__ import load_model, encode, save_json
    from mosaic8.train.maps import REVISION

    spec = torch.load(args.map, weights_only=True, map_location="cpu")
    domain = args.domain or spec["domain"]
    if domain not in ("pg","fiqa"):
        raise ValueError(domain)
    folder = mapped_folder(args.cache, domain, args.map, getattr(args, "rebuilt_root", None))
    source = args.data / domain
    docs = read(source / "docs.jsonl")
    baseline, meta = load_index(args.cache/domain, docs)
    model = apply_map(load_model(args.model,"cuda"),spec)
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    encode_docs(model,tokenizer,domain,"docs",docs,folder)
    rebuilt, info = load_index(folder, docs)
    cfg = dict(revision=REVISION, domain=domain, map_domain=spec["domain"],
               method=spec["method"], seed=spec["seed"], map_path=str(args.map),
               map_sha256=sha(args.map), index_path=str(folder), rebuilt=info, baseline=meta,
               docs_sha256=sha(source/"docs.jsonl"), batch=64, dtype="float16", attention="sdpa")
    save_json(folder/"map.json",cfg)
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        qpath = source/("test.labeled.jsonl" if split == "test" else split+".jsonl")
        queries = read(qpath)
        matrix = encode(model,tokenizer,queries)
        record = dict(cfg, split=split, queries_sha256=sha(qpath), query_limit=96)
        stem = f"{domain}.{split}.{spec['method']}.{spec['seed']}"
        for mode, index in (("fixed", baseline), ("reindex", rebuilt)):
            name = f"{stem}.{mode}.{spec['domain']}"
            ranks = args.out/(name+".jsonl")
            record[mode+"_metrics"] = evaluate(docs, queries, index, matrix, ranks)
            record[mode+"_sha256"] = sha(ranks)
            print(name,record[mode+"_metrics"],flush=True)
        save_json(args.out/(stem+".indexes."+spec["domain"]+".json"),record)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",type=Path,required=True)
    p.add_argument("--domain",choices=["pg","fiqa"])
    p.add_argument("--model",default="../bge-m3")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--rebuilt-root", type=Path, metavar="DIR",
                        help="write or resume mapped indexes under DIR (default: CACHE/reindex)")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--splits",nargs="+",choices=["dev","diag","test"],default=["dev"])
    return p.parse_args()


if __name__ == "__main__":
    run(parse())
