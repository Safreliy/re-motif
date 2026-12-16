"""Independent contrastive document retrieval from scratch on unused train articles."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import articles, sha
from model import Model, Config


def unique_tail(docs, meta, excluded, audit):
    # LM preparation accepts the first N unique articles, even if duplicates
    # straddle a 64-row batch. Its tokenizer consumes raw rows [0,2048).
    random.Random(meta["seed"]).shuffle(docs)
    n = meta["splits"]["train"]["docs"]
    seen = set()
    excluded.update(hashlib.sha256(d.encode()).digest() for d in docs[:2048])
    skipped = 0
    selected = set()
    for i, doc in enumerate(docs):
        h = hashlib.sha256(doc.encode()).digest()
        if h in seen:
            continue
        seen.add(h)
        if len(seen) <= n:
            excluded.add(h)
        elif h in excluded:
            skipped += 1
        else:
            selected.add(h)
            yield doc.partition("\n")[2]
    audit.update(excluded=len(excluded), candidates=len(selected), skipped=skipped,
                 overlap=len(excluded & selected),
                 excluded_sha256=hashlib.sha256(b"".join(sorted(excluded))).hexdigest(),
                 candidates_sha256=hashlib.sha256(b"".join(sorted(selected))).hexdigest())
    if audit["overlap"] or len(seen) < n:
        raise ValueError("invalid source split")


def pairs(texts, encode):
    # Suppress exact repeated query/passage spans within or across splits.
    seen = set()
    for start in range(0, len(texts), 128):
        batch = [s[:4096] for s in texts[start:start+128]]
        for ids in encode(batch):
            if len(ids) < 320:
                continue
            a, b = tuple(ids[:64]), tuple(ids[256:320])
            if a == b or a in seen or b in seen:
                continue
            seen.update((a,b))
            yield a,b


def prepare(root):
    from tokenizers import Tokenizer
    meta = json.loads((root/"data.json").read_text())
    source = next(root/name for name in ("train.parquet","wiki.train.raw") if name in meta["files"])
    for path in (source,root/"tokenizer.json"):
        if sha(path) != meta["files"][path.name]:
            raise ValueError(f"source hash mismatch {path}")
    tokenizer = Tokenizer.from_file(str(root/"tokenizer.json"))
    excluded, audit = set(), {}
    for split, raw in [("dev","valid"),("test","test")]:
        path = next(root/name for name in (split+".parquet","wiki."+raw+".raw") if name in meta["files"])
        if sha(path) != meta["files"][path.name]:
            raise ValueError(f"source hash mismatch {path}")
        excluded.update(hashlib.sha256(doc.encode()).digest() for doc in articles(path))
    texts = list(unique_tail(list(articles(source)), meta, excluded, audit))

    def encode(batch):
        return (e.ids for e in tokenizer.encode_batch(batch))

    arr = np.array(list(pairs(texts,encode)),dtype="<u2")
    if len(arr) < 1152:
        raise ValueError(f"Only {len(arr)} pairs. Need unused articles for separate splits.")
    path = root/"retrieval.bin"
    arr.tofile(path)
    summary = dict(audit=audit,train=len(arr)-1024,dev=512,test=512,sha256=sha(path),
                   source=sha(root/"data.json"),vocab=meta["vocab"])
    (root/"retrieval.json").write_text(json.dumps(summary,indent=2))
    print(summary)


def embed(model, ids):
    x = model.embed(ids)
    t = ids.shape[1]
    for i, layer in enumerate(model.layers):
        x = layer(x,model.cos[:t],model.sin[:t])
        x = x + model.ffn(layer.norm2(x),i)
    return F.normalize(model.norm(x).float().mean(1),dim=1)


def similarity(model, batch):
    with torch.autocast(batch.device.type, dtype=torch.bfloat16, enabled=batch.is_cuda):
        out = embed(model,batch.flatten(0,1)).view(len(batch),2,-1)
    return out[:,0] @ out[:,1].T


def metrics(scores):
    # Conservative tie policy: rank at the end of every tie.
    ranks = (scores >= scores.diagonal()[:,None]).sum(1)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    return dict(r1=(ranks==1).float().mean().item(),r10=(ranks<=10).float().mean().item(),
                mrr=ranks.double().reciprocal().mean().item(),ranks=ranks.tolist())


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    with torch.autocast(data.device.type,dtype=torch.bfloat16,enabled=data.is_cuda):
        out = torch.cat([embed(model,x) for x in data.flatten(0,1).split(128)]).view(len(data),2,-1)
    model.train()
    return metrics(out[:,0] @ out[:,1].T)


def run(args):
    root = args.data
    manifest = json.loads((root/"retrieval.json").read_text())
    path = root/"retrieval.bin"
    if sha(path) != manifest["sha256"]:
        raise ValueError("retrieval corpus changed")
    array = np.fromfile(path,dtype="<u2").reshape(-1,2,64)
    dev, test, train = np.split(array,[512,1024])
    device = args.device
    cuda = device=="cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    shared = dict(vocab=manifest["vocab"],seq=64,seed=args.seed,d=256,layers=6,
                  heads=4,hidden=256 if args.kind=="narrow" else 768,ports=4,blocks=8)
    c = Config(kind="dense" if args.kind=="narrow" else args.kind,**shared)
    torch.manual_seed(args.seed)
    model = Model(c).to(device)
    batch = 128
    steps = (len(train)//batch)*args.epochs
    warm = max(1,steps//20)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.1,fused=cuda)
    def tensor(x):
        return torch.as_tensor(x.astype(np.int64),device=device)
    train, dev = tensor(train),tensor(dev)
    rng = torch.Generator().manual_seed(args.seed)
    target = torch.arange(batch,device=device)
    step = 0
    elapsed = 0.
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8") as f:
        def emit(event, **fields):
            row = dict(event=event,kind=args.kind,seed=args.seed,step=step,train_s=elapsed,**fields)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print({k:v for k,v in row.items() if k!="ranks"},flush=True)
        emit("start",model=asdict(c),params=sum(p.numel() for p in model.parameters()),
             graph=model.graph(),manifest=manifest,batch=batch,epochs=args.epochs,device=device)
        emit("init_dev",**evaluate(model,dev))
        for epoch in range(1,args.epochs+1):
            sync()
            start = time.perf_counter()
            order = torch.randperm(len(train),generator=rng).to(device)
            losses = torch.zeros((),device=device)
            for ids in order[:len(train)//batch*batch].view(-1,batch):
                step += 1
                frac = (step-warm)/max(1,steps-warm)
                opt.param_groups[0]["lr"] = .0005*(step/warm if step<=warm else .55+.45*math.cos(math.pi*frac))
                opt.zero_grad(set_to_none=True)
                z = similarity(model,train[ids])/.07
                loss = .5*(F.cross_entropy(z,target)+F.cross_entropy(z.T,target))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                losses.add_(loss.detach())
            sync()
            elapsed += time.perf_counter()-start
            emit("dev",epoch=epoch,loss=losses.item()/(len(train)//batch),tokens=step*batch*128,
                 tokens_s=step*batch*128/elapsed,peak_alloc=torch.cuda.max_memory_allocated() if cuda else 0,
                 **evaluate(model,dev))
        if args.test:
            emit("test",**evaluate(model,tensor(test)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--kind",choices=["dense","narrow","tied","shared","hier","flat"],default="shared")
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--test",action="store_true")
    a = p.parse_args()
    if a.prepare:
        prepare(a.data)
    elif a.out is None:
        p.error("--out is required for training")
    else:
        run(a)
