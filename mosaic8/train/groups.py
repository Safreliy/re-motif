"""Group FFN units by agreement of PG and FiQA *training* gradients.

The two maps subsequently train separately against the same groups. Membership
cost is included even in every stand-alone map for conservative accounting.
"""
import argparse
from pathlib import Path
import torch

from .adapter import Suffix
from .__main__ import (load_model, mask4d, prefix, prepare_extra, sha, save_json,
                       select_train, sync, REVISION)
from .pairs import read, objective, mine, schedule
from transformers import AutoTokenizer
import numpy as np


def estimate(model, tokenizer, args, domain, out):
    args.domain = domain
    extra = domain == "pg" and args.manual
    args.train_split = "train2" if extra else "train"
    args.sources = "manual,dba" if extra else None
    cache = Path(args.cache) / domain
    source = Path(args.data) / domain
    docs = read(source/"docs.jsonl")
    train, files = select_train(source, args)
    files += [source/"docs.jsonl", cache/"docs.npy"]
    index = torch.from_numpy(np.load(cache/"docs.npy")).to(args.device)
    if extra:
        teacher, x, m = prepare_extra(model, tokenizer, train, args)
    else:
        teacher = torch.from_numpy(np.load(cache/"train.npy")).to(args.device)
        take = list(range(len(train)))
        x, m, _ = prefix(model, cache/"train.pt", take, args, teacher)
        files += [cache/"train.npy", cache/"train.pt"]
    pairs = out / (domain+".pairs.jsonl")
    c, p = mine(train, docs, teacher, index, args.negatives, pairs)
    files.append(pairs)
    batches = schedule(m.sum(1).tolist(),args.batch,args.steps,args.seed)
    mod = Suffix(model,args.depth,"scale",args.width,1)
    result = []
    for rows, length in batches:
        ids = torch.as_tensor(rows, device=args.device)
        mod.zero_grad(set_to_none=True)
        q = mod(x[ids, :length],mask4d(m[ids, :length],x.dtype))
        rank, _ = objective(q,teacher[ids],index,c[ids],p[ids],kd=0.,anchor=0.)
        (rank*32.).backward()
        result.append(torch.stack([-layer.scale.grad for layer in mod.mods]))
    grad = torch.stack(result).cpu().double() / 32.
    if not torch.isfinite(grad).all():
        raise ValueError("non-finite training gradient")
    # Normalize to avoid letting a single very active unit dictate a group.
    signed = grad.mean(0)/grad.square().mean(0).sqrt().clamp_min(1.e-10)
    return signed, dict(n_train=len(train), n_seen=sum(len(r) for r,_ in batches),
                        sha256={str(f):sha(f) for f in files})


def label_units(pg, fiqa, width, seed, method):
    if pg.shape != fiqa.shape or pg.shape[-1] % width or pg.shape[-1] // width > 256:
        raise ValueError("need equal, divisible FFNs and <=256 groups")
    x, y = [g / g.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-10)
            for g in (pg,fiqa)]
    if method == "angle":
        order = torch.atan2(y,x)
    elif method == "random":
        order = torch.rand(pg.shape, generator=torch.Generator().manual_seed(seed))
    elif method == "contrast":
        order = x-y
    else:
        raise ValueError(method)
    # Inverse permutation gives group id at each physical index.
    return (order.argsort(stable=True).argsort() // width).byte()


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    model = load_model(args.model,args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    info = dict(args=vars(args).copy(),revision=REVISION,
                code={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")})
    signed = {}
    for domain in ("pg","fiqa"):
        start = sync()
        signed[domain], info[domain] = estimate(model,tokenizer,args,domain,out)
        info[domain]["seconds"] = sync()-start
        print(domain,info[domain],flush=True)
    first = len(model.encoder.layer)-args.depth
    pg, fiqa = signed["pg"], signed["fiqa"]
    info["cos_per_layer"] = torch.nn.functional.cosine_similarity(pg,fiqa,dim=1).tolist()
    torch.save(signed, out/"gradients.pt")
    for method in ("angle","contrast","random"):
        labels = label_units(pg,fiqa,args.width,args.seed,method)
        path = out/(method+".pt")
        torch.save({first+j:g for j,g in enumerate(labels)},path)
        info[method] = dict(sha256=sha(path), bytes=path.stat().st_size)
    save_json(out/"groups.json",info)
    print("Cosines",info["cos_per_layer"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--cache", default="cache")
    p.add_argument("--model", default="../bge-m3")
    p.add_argument("--device", default="cuda")
    p.add_argument("--manual", action="store_true",help="use only PG train2 manual,dba")
    for k,v in dict(depth=4,width=32,prefix=20,batch=32,negatives=24,steps=160,seed=808).items():
        p.add_argument("--"+k, type=int, default=v)
    p.set_defaults(parent=None)
    main(p.parse_args())
