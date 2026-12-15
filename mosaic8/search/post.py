"""Frozen output-vector controls, including cross-domain swap and FFN combinations."""
import argparse
import json
from pathlib import Path

import numpy as np

from mosaic8.search.evaluate import evaluate,read
from mosaic8.search.index import load_index,sha
from mosaic8.search.ridge import apply,fit,pool,inputs


def build_small(args):
    """Specific compact FiQA candidate selected on development data only."""
    import torch
    from torch.nn.functional import normalize

    if args.domain!="fiqa" or args.split!="dev":
        raise ValueError("fit allowed only in the FiQA development run")
    data = args.data/args.domain
    docs = read(data/"docs.jsonl")
    matrix,_ = load_index(args.cache/args.domain,docs)
    pairs = read(args.pairs)
    spec = json.loads((args.ridge/"fiqa.json").read_text())
    if spec["pairs_sha256"]!=sha(args.pairs):
        raise ValueError("use the original train pairs")
    x,pos,neg = inputs(argparse.Namespace(**{**vars(args),"split":"train"}),
                       docs,read(data/"train.jsonl"),pairs)
    index = normalize(torch.tensor(matrix,device="cuda"))
    y = pool(index,pos)-pool(index,neg)
    _,_,left,right,bias = next(fit(x,dict(contrast=y),[8]))
    params = dict(left=left.half().cpu().numpy(),right=right.half().cpu().numpy(),
                  bias=bias.half().cpu().numpy())
    path = args.ridge/"fiqa8.npz"
    np.savez(path,**params)
    print(path,sha(path),path.stat().st_size,flush=True)


def run(args):
    import torch
    from transformers import AutoTokenizer
    from mosaic8.train import apply_map, restore_model
    from mosaic8.train.__main__ import encode, load_model
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.pairs:
        build_small(args)
    domain = args.domain
    foreign = "pg" if domain=="fiqa" else "fiqa"
    source = args.data/domain
    docs = read(source/"docs.jsonl")
    qpath = source/("test.labeled.jsonl" if args.split=="test" else "dev.jsonl")
    queries = read(qpath)
    d,info = load_index(args.cache/domain,docs)
    model = load_model(args.model,"cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    base = encode(model,tokenizer,queries)
    args.out.mkdir(exist_ok=True,parents=True)
    stem = f"{domain}.{args.split}"
    report = dict(domain=domain,split=args.split,code=sha(__file__),index=info["sha256"],
                  queries=sha(qpath),runs={})

    def record(name,q,adapter=None,ffn=None):
        metadata = {}
        if adapter:
            path = args.ridge/(adapter+".npz")
            metadata.update(adapter=adapter,adapter_sha256=sha(path),adapter_bytes=path.stat().st_size)
            with np.load(path,allow_pickle=False) as params:
                q = apply(q,params)
        if ffn:
            metadata.update(map=str(ffn),map_sha256=sha(ffn),map_bytes=ffn.stat().st_size)
        out = args.out/f"{stem}.{name}.jsonl"
        summary = evaluate(docs,queries,d,q,out)
        report["runs"][name] = dict(**metadata,**summary,ranks_sha256=sha(out))
        print(name,summary,flush=True)
        return q

    record("base",base)
    own = record("own",base,domain)
    record("foreign",base,foreign)
    small = domain=="fiqa" and not args.no_small
    if small:
        record("small",base,"fiqa8")
    for path in args.map:
        spec = torch.load(path,weights_only=True,map_location="cpu")
        if spec["domain"]!=domain:
            raise ValueError("incorrect FFN domain")
        apply_map(model,spec)
        mapped = encode(model,tokenizer,queries)
        restore_model(model)
        name = f"{path.parent.name}.{path.stem}"
        record(name,mapped,ffn=path)
        record(name+".own",mapped,domain,path)
        if small:
            record(name+".small",mapped,"fiqa8",path)
    back = encode(model,tokenizer,queries)
    again = record("return",back,domain)
    report["exact_return"] = bool(np.array_equal(own,again))
    (args.out/f"{stem}.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    if not report["exact_return"]:
        raise RuntimeError("return mismatch")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain",choices=["pg","fiqa"],required=True)
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--pairs",type=Path,help="Only to build rank-8 on the first FiQA dev run")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--map",type=Path,nargs="*",default=[])
    p.add_argument("--no-small",action="store_true")
    p.add_argument("--model",default="../bge-m3")
    p.add_argument("--ridge",type=Path,default=Path("ridge"))
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--data",type=Path,default=Path("data"))
    run(p.parse_args())
