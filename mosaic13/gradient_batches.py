"""Matched FP32 dev gradients at fixed shared_17 and nearby_17 checkpoints."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import median, stdev

import torch
from torch.nn import functional as F

if __package__:
    from .model import Config, Model
    from .diagnose import dev_batch
else:
    from model import Config, Model
    from diagnose import dev_batch


def require(ok, why):
    if not ok:
        raise ValueError(why)


def gradient_probe(model, x, y):
    """Capture each row's down gradient before index_select backward adds it."""
    model.eval()
    model.zero_grad(set_to_none=True)
    saved = []
    def probe(layer, down):
        require(layer == len(saved), "FFN order")
        saved.append(down)
        down.retain_grad()
    old = model.ffn.probe
    model.ffn.probe = probe
    try:
        nll = F.cross_entropy(model(x).transpose(1,2), y, reduction="sum")
        (nll/y.ne(-100).sum()).backward()
    finally:
        model.ffn.probe = old
    ids = model.ffn.routes
    grads = torch.stack([w.grad for w in saved])
    expected = model.ffn.bank.down.grad
    actual = torch.zeros_like(expected).index_add_(0,ids.flatten(),grads.flatten(0,1))
    error = (actual-expected).norm()/expected.norm().clamp_min(1e-20)
    require(float(error)<1e-5, "inconsistent gradient sum")
    # Each of the 8 addresses occurs at three distinct layer indices.
    where = torch.argsort(ids.flatten(),stable=True).view(8,3)
    require(torch.equal(ids.flatten()[where],torch.arange(8,device=ids.device)[:,None].expand(8,3)),
            "expected three calls per address")
    rows = grads.flatten(0,1)[where].flatten(2)
    require(bool((rows.norm(dim=-1)>0).all()), "zero gradient")
    unit = F.normalize(rows,dim=-1)
    cos = unit @ unit.transpose(1,2)
    return dict(cos=cos[:,[0,0,1],[1,2,2]].tolist(), error=float(error), nll_sum=float(nll.detach()))


def keyed(rows, order, values):
    result = {}
    for address,vals in enumerate(values):
        layers = [i for i,row in enumerate(rows) if address in row]
        require(len(layers)==3,"expected distinct layers")
        for (i,j),v in zip(combinations(layers,2),vals,strict=True):
            result[address,*sorted((order[i],order[j]))] = (j-i,v)
    require(len(result)==24, "expected 24 matched pairs")
    return result


def sign(v):
    return (v>0)-(v<0)


def summarize(raw):
    a,b = raw["routes"]
    perm = [0,2,4,1,3,5]
    require([a[i] for i in perm]==b, "different FFN sets")
    require(len(raw["batches"])==7, "expected seven batches")
    reference = {}
    output = []
    for t,row in enumerate(raw["batches"]):
        require(row["docs"]==list(range(8*t,8*t+8)), "unexpected dev IDs")
        old = keyed(a,range(6),row["shared"]["cos"])
        new = keyed(b,perm,row["nearby"]["cos"])
        require(old.keys()==new.keys(), "different pairs")
        changes = {"closer":[],"farther":[],"unchanged":[]}
        for key,(d,u) in old.items():
            e,v = new[key]
            group = "closer" if e<d else "farther" if e>d else "unchanged"
            if not t:
                reference[key] = sign(v-u)
            changes[group].append((v-u,sign(v-u)==reference[key]))
        ma = median(v for d,v in old.values())
        mb = median(v for d,v in new.values())
        item = dict(docs=row["docs"],tokens=row["tokens"],shared=ma,nearby=mb,
                    median_difference=mb-ma,negative_shared=sum(v<0 for d,v in old.values()),
                    negative_nearby=sum(v<0 for d,v in new.values()))
        for name,vals in changes.items():
            item[name] = dict(n=len(vals),higher=sum(v>0 for v,_ in vals),
                              median_change=median(v for v,_ in vals),
                              same_sign=sum(match for _,match in vals))
        output.append(item)
    # The original batch is a reference only. Never use 24 pairs as iid replicates.
    held = output[1:]
    def spread(vals):
        return dict(min=min(vals),median=median(vals),max=max(vals),sd=stdev(vals))
    delta = [r["median_difference"] for r in held]
    summary = dict(delta=spread(delta),positive_batches=sum(v>0 for v in delta))
    for group in changes:
        summary[group]=dict(median_change=spread([r[group]["median_change"] for r in held]),
                            same_sign_fraction=spread([r[group]["same_sign"]/r[group]["n"]
                                                      for r in held]))
    return dict(batches=output,additional_six=summary)


def run(runs, data, device):
    sha = hashlib.sha256((data/"data.json").read_bytes()).hexdigest()
    models = {}
    hashes = {}
    for kind in ("shared","nearby"):
        ckpt = runs/(kind+"_17")/"last.pt"
        state = torch.load(ckpt,map_location="cpu",weights_only=True)
        cfg = state["config"]
        require(cfg["seed"]==17 and cfg["model"]["kind"]==kind, "wrong checkpoint")
        require(state["step"]==4096 and state["data_sha256"]==sha,"step or corpus")
        model = Model(Config(**dict(cfg["model"],seed=17)))
        model.load_state_dict(state["model"],strict=True)
        models[kind] = model.to(device)
        hashes[kind] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        del state
    x,y,docs = dev_batch(data,56,256,device)
    require(docs==list(range(56)), "unexpected docs")
    torch.backends.cuda.matmul.allow_tf32 = False
    raw = dict(data_sha256=sha,checkpoints=hashes,seed=17,step=4096,
               routes=[m.ffn.routes.tolist() for m in models.values()],batches=[])
    for i in range(0,56,8):
        labels = y[i:i+8]
        item = dict(docs=docs[i:i+8],tokens=int(labels.ne(-100).sum()))
        for name,m in models.items():
            item[name] = gradient_probe(m,x[i:i+8],labels)
        raw["batches"].append(item)
    return dict(raw=raw,summary=summarize(raw))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.runs,args.data,args.device)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf8")
