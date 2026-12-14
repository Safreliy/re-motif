"""Recompute exact NM3E streams and paired validation rate contrasts."""
import argparse
from base64 import b64decode
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import data
from entropy_codec import transcode
from episode_val import eval_batch,VALID
from episodes import load
from export import pack,unpack
from rate_val import METHODS,SEEDS,REPS,WEIGHTS,table
import reference
from stats import interval


def stream(value,prefix):
    _,counts = np.unique(value,return_counts=True)
    p = counts/counts.sum()
    return {prefix+"_live":len(p),prefix+"_max":float(p.max()*100),
            prefix+"_entropy":float(-(p*np.log2(p)).sum())}


def check(r,lib,root,starts):
    method,rep = r["method"],r["rep"]
    x,y,ids_hash,ids = eval_batch(root,rep)
    q,yq,query_hash,query = eval_batch(root,None)
    assert r["ids"]==ids and r["query"]==query and not ids_hash&query_hash
    assert r["steps"]==200 and len(r["packets"])==4
    starts.add(r["start"])
    rows = []
    for j,pkt in enumerate(r["packets"]):
        assert pkt["task"] == VALID[j]
        coded = b64decode(pkt["data"],validate=True)
        raw,_ = transcode(coded,True)
        assert len(raw)==pkt["nm3"] and len(coded)==pkt["nm3e"]
        assert hashlib.sha256(raw).hexdigest()==pkt["sha"]
        row, = unpack(raw)
        np.testing.assert_array_equal(row["class_ids"],data.classes(root,"cifar",VALID[j]))
        assert pack([row])==raw
        repacked,details = transcode(raw)
        assert details==[pkt["details"]] and repacked==coded
        spec = details[0]
        assert spec["method"]==method
        for key,weights in lib.items():
            np.testing.assert_array_equal(weights.numpy(),row[key])
        info = dict(nm3=len(raw),nm3e=len(coded),saving=100*(1-len(coded)/len(raw)),
                    shared=spec["shared"],query=r["correct"][j]/5,support=r["support"][j])
        for stream_name in ("indices","routes"):
            if stream_name not in spec:
                continue
            info.update(stream(row[stream_name],stream_name))
            info[stream_name+"_raw"] = spec[stream_name]["raw"]
            info[stream_name+"_bytes"] = spec[stream_name]["stored"]
            info[stream_name+"_fallback"] = 100*int(spec[stream_name]["mode"]==0)
        z = reference.infer(row,np.concatenate([q[j].numpy(),x[j].numpy()])).argmax(-1)
        for key,correct,pred,label in (("pred","correct",z[:500],yq[j]),
                                        ("support_pred","support",z[500:],y[j])):
            fp32 = np.array(r[key][j])
            assert int((fp32==label.numpy()).sum())==r[correct][j]
            info[key+"_differences"] = int((fp32!=pred).sum())
        rows.append(info)
    return rows


def run(root,folder,out):
    elapsed = 0
    steps = cards = 0
    diffs = []
    counts = Counter()
    detail = {}
    delta = {}
    for method in METHODS:
        cubes = {w:{} for w in WEIGHTS}
        for s,seed in enumerate(SEEDS):
            lib,sha = table(folder,method,seed)
            for rep in REPS:
                starts = set()
                for i,weight in enumerate(WEIGHTS):
                    item = load(out/f"rate-{method}-{seed}-{rep}-{i}.json.gz")
                    assert (item["method"],item["seed"],item["rep"],item["weight"],
                            item["library"])==(method,seed,rep,weight,sha)
                    rows = check(item,lib,root,starts)
                    steps += item["steps"]
                    elapsed += item["elapsed"]
                    for j,info in enumerate(rows):
                        cards += 1
                        for k in ("pred_differences","support_pred_differences"):
                            if info[k]:
                                diffs.append(dict(method=method,seed=seed,rep=rep,weight=weight,
                                                  task=VALID[j],kind=k,n=info[k]))
                            counts[k] += info.pop(k)
                        for k,v in info.items():
                            cubes[weight].setdefault(k,np.full((4,5,3),np.nan))[j,s,rep] = v
                assert len(starts)==1
        result = {}
        for weight,columns in cubes.items():
            assert all(np.isfinite(cube).all() for cube in columns.values())
            row = {k:float(v.mean()) for k,v in columns.items()}
            row["by_task"] = interval(columns["query"])["margins"]["task"]
            row["projection"] = {n:row["shared"]+n*(row["nm3e"]-row["shared"])
                                 for n in (1,16,100)}
            if weight:
                delta[f"{method}_{weight}"] = {key:interval(columns[key]-cubes[0.][key],
                    family=12) for key in ("query","nm3e")}
            result[str(weight)] = row
        detail[method] = result
    assert steps==48000 and cards==960
    return dict(methods=detail,contrasts=delta,steps=steps,elapsed=elapsed,
                exact_packets=cards,differences=diffs,counts=counts)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/rate-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    report = run(args.root,args.libraries,args.out)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
