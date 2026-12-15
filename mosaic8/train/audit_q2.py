"""Audit CE6r Q2 bytes and independently rescore a clean-process swap.

python -m mosaic8.train.audit_q2 . --out inventory.json
python -m mosaic8.train.audit_q2 . --swap ce/preview --labels data/fiqa/dev.jsonl --out dev_q2.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit_cycle import SEEDS, METRICS, sha, require, load, bootstrap, interval
from .codec import decode_map, encode_map
from .maps import REVISION


def tensors(x):
    if isinstance(x,torch.Tensor):
        yield x
    elif isinstance(x,dict):
        for value in x.values():
            yield from tensors(value)
    elif isinstance(x,(list,tuple)):
        for value in x:
            yield from tensors(value)


def inventory(root):
    file = root/"ce/qpack/pack.json"
    runs = json.loads(file.read_text("utf-8"))["runs"]
    out = dict(pack_sha256=sha(file),requires=dict(base="BAAI/bge-m3",revision=REVISION,
               shared_index="cache/fiqa/docs.npy",floating_execution="FP16",
               q2="Signed ternary deltas, 2-bit codes and FP16 absmax per 64; CPU decode"),
               files={})
    for stem in ("axes_only","lora"):
        for seed in SEEDS:
            p = f"ce/fiqa6r/{stem}.{seed}.pt"
            items = {r["bits"]:r for r in runs[p]}
            for bits in (16,2):
                ref = items[bits]
                name = ref["path"].replace("\\","/")
                path = root/name
                require(sha(path)==ref["sha256"] and path.stat().st_size==ref["bytes"],name)
                spec = torch.load(path,map_location="cpu",weights_only=True)
                require((spec["domain"],spec["seed"],spec["method"])==("fiqa",seed,stem),name)
                require("parent" not in spec and not spec.get("trained_compact_sha256"),name)
                if bits==16:
                    encoded = encode_map(spec,2,64)
                else:
                    require(spec["codec"]["bits"]==2 and spec["codec"]["block"]==64,name)
                    require(encoded["codec"]["fields"]==spec["codec"]["fields"],name)
                    for a,b in zip(tensors(encoded),tensors(spec),strict=True):
                        require(torch.equal(a,b) and a.dtype==b.dtype,"not packed from "+p)
                nbytes = lambda x:sum(t.numel()*t.element_size() for t in tensors(x))
                payload = nbytes(spec)
                entry = dict(method=stem,bits=bits,seed=seed,sha256=ref["sha256"],
                    file_bytes=ref["bytes"],payload_bytes=payload,
                    file_overhead_bytes=ref["bytes"]-payload,decoded_bytes=nbytes(decode_map(spec)),
                    original_ranks_sha256=ref["ranks_sha256"])
                if bits==2:
                    entry.update(code_bytes=nbytes(spec["codec"]["data"]),
                                 scale_bytes=nbytes(spec["codec"]["amax"]))
                out["files"][name] = entry
    return out


def audit(out,folder,labels):
    file = folder/"swap.json"
    meta = json.loads(file.read_text("utf-8"))
    require(meta["split"] in ("dev","test") and meta["index"]=="fixed" and
            meta["args"]["batch"]==64 and not meta["args"].get("compact"),"wrong setting")
    require(meta["revision"]==REVISION,"changed base")
    files = out["files"]
    ids,groups,scores = load(folder,labels,"fiqa",meta,{p:e["sha256"] for p,e in files.items()})
    require(len(ids)==len(scores["base"])==len(labels.read_text("utf-8").splitlines()),"wrong slice")
    records = {r.get("path","base").replace("\\","/"):r for r in meta["runs"].values()}
    by_method = {}
    for name,e in files.items():
        result = records[name]["results"]["fiqa"]
        e["retained_bytes"] = records[name]["retained_bytes"]
        require(records[name]["bytes"]==e["file_bytes"] and
                records[name]["bits"]==e["bits"],"wrong file metadata")
        e["ranks_sha256"] = result["ranks_sha256"]
        if meta["split"]=="dev":
            require(e["ranks_sha256"]==e["original_ranks_sha256"],"clean replay changed "+name)
        for key in ("warm_switch_ms","cpu_decode_ms"):
            if key=="cpu_decode_ms" and e["bits"]==16:
                continue
            t = meta[key][records[name]["path"]]["samples"]
            require(len(t)>=20,"timing repeats")
            e[key] = dict(n=len(t),p50=float(np.median(t)),p95=float(np.percentile(t,95)))
        tag = e["method"]+str(e["bits"])
        by_method.setdefault(tag,{})[e["seed"]] = scores[name]
    samples = {"base":np.broadcast_to(scores["base"],(3,len(ids),2))}
    samples.update({k:np.stack([d[i] for i in SEEDS]) for k,d in by_method.items()})
    pairs = [(k,"base") for k in by_method]+[("axes_only2","lora2"),("axes_only2","axes_only16"),
                                             ("lora2","lora16"),("axes_only16","lora16")]
    diffs = np.stack([samples[a]-samples[b] for a,b in pairs],axis=2)
    boot = bootstrap(diffs.mean(0),groups,np.random.default_rng(808),10000)
    contrasts = {}
    for i,(a,b) in enumerate(pairs):
        r = interval(diffs[:,:,i].mean((0,1)),boot[:,i])
        r["per_seed"] = diffs[:,:,i].mean(1).tolist()
        contrasts[a+" - "+b] = r
    out.update(n=len(ids),split=meta["split"],data=meta["data"]["fiqa"],swap_sha256=sha(file),
               threads=meta["cpu_torch_threads"],bootstrap=dict(seed=808,reps=10000,unit="query"),
               metrics=METRICS,seeds=SEEDS,means={k:v.mean((0,1)).tolist() for k,v in samples.items()},
               contrasts=contrasts)
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--swap",type=Path)
    p.add_argument("--labels",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a = p.parse_args()
    if bool(a.swap)!=bool(a.labels):
        p.error("--swap and --labels must be supplied together")
    result = inventory(a.root)
    if a.swap:
        audit(result,a.swap,a.labels)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
