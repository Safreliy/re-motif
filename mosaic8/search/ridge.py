"""Dev-only low-rank linear controls after BGE-M3 CLS. No document re-encoding."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from mosaic8.search.evaluate import evaluate, rank, read
from mosaic8.search.index import load_index, sha, text_hash


def apply(query, params):
    """Use a saved adapter directly on float32 query embeddings."""
    left,right,bias = (params[k].astype(np.float32) for k in ("left","right","bias"))
    y = query + (query @ left) @ right + bias
    return y/np.linalg.norm(y,axis=-1,keepdims=True)


def fit(x,targets,ranks,reg=1.):
    """Centered closed-form ridge. Each candidate is materialized in float16."""
    import torch
    x = x.double()
    mean = x.mean(dim=0)
    centered = x-mean
    vals,vec = torch.linalg.eigh(centered.T @ centered)
    vec = vec.flip(1)[:,:max(ranks)]
    values = vals.flip(0)[:max(ranks)]
    z = centered @ vec
    for name,y in targets.items():
        y = y.double()
        beta = (z.T @ (y-y.mean(dim=0)))/(values[:,None]+reg)
        for r in ranks:
            left,right = vec[:,:r],beta[:r]
            bias = y.mean(dim=0)-(mean @ left) @ right
            yield name,r,left,right,bias


def inputs(args,docs,train,pairs):
    import torch
    cache = args.cache/args.domain
    rows = {d["id"]:j for j,d in enumerate(train)}
    ids = {d["id"]:j for j,d in enumerate(docs)}
    pos,neg = [],[]
    for pair in pairs:
        q = train[rows[pair["id"]]]
        n = pair["npos"]
        pages = [docs[ids[key]]["page"] for key in pair["docs"]]
        if set(pages[:n])!=set(q["pos"]) or set(pages[n:]) & set(q["pos"]) or not n<len(pages):
            raise ValueError("invalid pair list")
        pos.append([ids[p] for p in pair["docs"][:n]])
        neg.append([ids[p] for p in pair["docs"][n:]])
    idx = [rows[p["id"]] for p in pairs]
    if len(set(idx))!=len(idx):
        raise ValueError("repeated training query")
    path = cache/(args.split+".npy")
    if path.is_file():
        x = cached(cache,args.split,train)[idx]
    else:
        from mosaic8.train.__main__ import load_model,encode
        from transformers import AutoTokenizer
        model = load_model(args.model,"cuda")
        tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        x = encode(model,tokenizer,[train[i] for i in idx])
    return torch.as_tensor(x,device="cuda"),pos,neg


def cached(folder,split,qs):
    file = folder/(split+".npy")
    metadata = json.loads(file.with_suffix(".json").read_text())
    if metadata["config"]!=dict(count=len(qs),limit=96,sha_text=text_hash(qs)) or sha(file)!=metadata["sha256"]:
        raise ValueError("stale embeddings")
    return np.load(file)


def pool(index,rows):
    import torch
    lengths = torch.tensor(list(map(len,rows)),device=index.device)
    flat = torch.tensor([item for row in rows for item in row],device=index.device)
    return torch.segment_reduce(index[flat],"mean",lengths=lengths)


def run(args):
    import torch
    from torch.nn.functional import normalize
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    data = args.data/args.domain
    cache = args.cache/args.domain
    train_file = data/(args.split+".jsonl")
    dev = read(data/"dev.jsonl")
    docs = read(data/"docs.jsonl")
    d,info = load_index(cache,docs)
    q = cached(cache,"dev",dev)
    pairs = read(args.pairs)
    start = time.perf_counter()
    x,pos,neg = inputs(args,docs,read(train_file),pairs)
    index = normalize(torch.tensor(d,device="cuda"))
    positives = pool(index,pos)
    targets = dict(contrast=positives-pool(index,neg),residual=positives-x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    trials = list(fit(x,targets,[0,1,4,8,32,128]))
    torch.cuda.synchronize()
    fit_time = time.perf_counter()-t
    result = dict(domain=args.domain,train_split=args.split,n=len(pairs),index_sha256=info["sha256"],
                  train_sha256=sha(train_file),pairs_sha256=sha(args.pairs),code_sha256=sha(__file__),
                  gpu=torch.cuda.get_device_name(),fit_seconds=fit_time,prep_seconds=t-start,
                  reg=1.,candidates=[])
    top = None
    for name,r,left,right,bias in trials:
        for scale in (.125,.5,1.):
            params = dict(left=left.half().cpu().numpy(),right=(right*scale).half().cpu().numpy(),
                          bias=(bias*scale).half().cpu().numpy())
            new = torch.tensor(apply(q,params),device="cuda")
            scores = (new @ index.T).cpu().numpy()
            metrics = rank(docs,dev,scores)
            candidate = dict(target=name,rank=r,scale=scale,**metrics,
                             payload=sum(x.nbytes for x in params.values()))
            result["candidates"].append(candidate)
            key = (metrics["ndcg10"],metrics["recall50"],-candidate["payload"])
            if top is None or key > top:
                top = key
                result["selected"] = candidate
                best = params
    path = out/(args.domain+".npz")
    np.savez(path,**best)
    with np.load(path,allow_pickle=False) as saved:
        full = evaluate(docs,dev,d,apply(q,saved),out/(args.domain+".dev.jsonl"))
    result.update(export_bytes=path.stat().st_size,sha256=sha(path),reload=full,
                  elapsed=time.perf_counter()-start,base=evaluate(docs,dev,d,q))
    (out/(args.domain+".json")).write_text(json.dumps(result,indent=2),encoding="utf8")
    print({k:v for k,v in result.items() if k!="candidates"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain",required=True,choices=["pg","fiqa"])
    p.add_argument("--split",default="train",choices=["train","train2"])
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default="../bge-m3")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--cache",type=Path,default=Path("cache"))
    run(p.parse_args())
