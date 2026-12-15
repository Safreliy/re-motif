"""Verify the full C/E sequence and score the frozen decisions with NumPy.

Supply the swap output directory and labeled queries for that split.
No training, model, retrieval library or test-time choice is involved.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

if __package__:
    from .audit_cycle import SEEDS,METRICS,sha,bootstrap,interval,load,require
else:
    from audit_cycle import SEEDS,METRICS,sha,bootstrap,interval,load,require


def verify(meta,plan):
    variants = defaultdict(dict)
    deployment = {}
    expected = ["base"] + plan["sequence"] + ["base"]
    require(len(meta["runs"])==len(expected),"step count")
    seen = set()
    for p,step in zip(expected,meta["runs"].values()):
        require(step.get("path","base").replace("\\","/")==p,"sequence changed")
        require(step["return_step"]==(p in seen),"wrong return marker")
        if p!="base":
            item = plan["paths"][p]
            for k in ("seed","variant","method","bytes","sha256","selection_role","roles"):
                require(item[k]==step[k],"unexpected "+k+" in "+p)
            require(item["domain"]==step["map_domain"],"domain mismatch")
            variants[item["variant"]][step["seed"]] = p
            if p not in seen:
                t = meta["warm_switch_ms"][step["path"]]["samples"]
                require(len(t)>=20,"insufficient switch samples")
                deployment[p] = dict(retained_bytes=step["retained_bytes"],
                    file_bytes=step["bytes"],warm_ms_p50=float(np.median(t)),
                    warm_ms_p95=float(np.percentile(t,95)))
        else:
            require(step["retained_bytes"]==0,"base retains tensors")
        seen.add(p)
    require(all(set(v)==set(SEEDS) for v in variants.values()),"seed mismatch")
    return variants,deployment


def compare(scores,groups,indices,pairs):
    idx = np.array(indices)
    samples = {k:v[:,idx] for k,v in scores.items()}
    # Resample once for all pairs so identical controls share the same draws.
    diff = np.stack([samples[a]-samples[b] for a,b in pairs],axis=2)
    draws = bootstrap(diff.mean(0),np.asarray(groups)[idx],np.random.default_rng(808),10000)
    intervals = {}
    for i,(a,b) in enumerate(pairs):
        v = diff[:,:,i]
        d = interval(v.mean((0,1)),draws[:,i])
        d["per_seed"] = v.mean(1).tolist()
        d["seed_sd"] = v.mean(1).std(0,ddof=1).tolist()
        intervals[a+" - "+b] = d
    return dict(n=len(idx),groups=len(set(np.asarray(groups)[idx])),
                means={k:v.mean((0,1)).tolist() for k,v in samples.items()},contrasts=intervals)


def decision(data,own,other,lora,ratio):
    # Input contrasts are paired candidate-minus-control estimates.
    ndcg = lambda row: row["ndcg10"]
    own_base = ndcg(own["contrasts"][data+" - base"])
    own_lora = ndcg(own["contrasts"][data+" - "+lora])
    other_base = ndcg(other["contrasts"][data+" - base"])
    tests = dict(own_lower_positive=own_base["ci95"][0]>0,
                 lora_mean_within_01=own_lora["mean"]>=-.01,
                 quarter_size=ratio<=.25,other_mean_within_01=other_base["mean"]>=-.01)
    return dict(candidate=data,lora=lora,bytes_ratio=ratio,vs_base=own_base,
                vs_lora=own_lora,vs_base_other=other_base,checks=tests,
                all_pass=all(tests.values()))


def audit(folder,labels):
    root = Path(__file__).parent/"plans"
    plan_file = root/"ce_sequence.json"
    plan = json.loads(plan_file.read_text("utf-8"))
    manifest = json.loads((root/"ce_selection.json").read_text("utf-8"))
    file = folder/"swap.json"
    meta = json.loads(file.read_text("utf-8"))
    require(meta["plan_sha256"]==sha(plan_file)==manifest["sequence_sha256"],"wrong plan")
    require(meta["split"] in ("dev","test") and meta["index"]=="fixed"
            and meta["args"]["batch"]==64 and not meta["args"].get("compact"),"bad run")
    variants,deployment = verify(meta,plan)
    expected = {k:v["sha256"] for k,v in plan["paths"].items()}
    returns = {k for k,n in Counter(plan["sequence"]).items() if n>1}
    domains = ("pg","fiqa")
    roles = {(v["map_domain"],v["role"]):v["id"] for v in manifest["variants"]
             if v["role"] in ("primary","lora_control","matched_control")}
    size = {k:float(np.mean([deployment[p]["file_bytes"] for p in paths.values()]))
            for k,paths in variants.items()}
    result = dict(swap_sha256=sha(file),plan_sha256=sha(plan_file),split=meta["split"],
                  metadata=meta["data"],steps=len(meta["runs"]),seeds=SEEDS,metrics=METRICS,
                  bootstrap=dict(seed=808,n=10000),deployment=deployment,slices={},decisions={})
    for d,other in (domains,domains[::-1]):
        for k in ("docs","index"):
            require(plan["datasets"][d][k] in meta["data"][d].values(),"changed fixed index")
        ids,groups,table = load(folder,labels[d],d,meta,expected,language=None,must_return=returns)
        lang = {q["id"]:q["lang"] for q in map(json.loads,labels[d].read_text("utf8").splitlines())}
        scores = {k:np.stack([table[paths[s]] for s in SEEDS]) for k,paths in variants.items()}
        scores["base"] = np.broadcast_to(table["base"],(3,len(ids),len(METRICS)))
        own = roles[d,"primary"]
        control = roles[d,"matched_control"]
        lora = roles[d,"lora_control"]
        pairs = [(name,"base") for name in variants]
        pairs += [(own,lora),(own,control),(own,roles[other,"primary"]),
                  (control,lora),(control,roles[other,"matched_control"])]
        # Matched address ablations and equal-budget independent control.
        same = ["ce_pg5r_gain_contrast","ce_pg5r_address_contrast","ce_pg5r_random_contrast"] if d=="pg" else [
            "ce_fiqa12_axes_only","ce_fiqa12_axes_random","ce_fiqa12_scale","ce_fiqa12_lora"]
        pairs += [(own,k) for k in same]
        pairs += [(f"ce_{d}9_paired",f"ce_{d}9_{k}") for k in ("independent","lora")]
        for suffix in ([None,"en","ru"] if d=="pg" else [None]):
            idx = [i for i,q in enumerate(ids) if not suffix or lang[q]==suffix]
            result["slices"][d+("_"+suffix if suffix else "")] = compare(scores,groups,idx,pairs)
    for d,other in (domains,domains[::-1]):
        own,lora = roles[d,"primary"],roles[d,"lora_control"]
        result["decisions"][d] = decision(own,result["slices"][d],result["slices"][other],
                                          lora,size[own]/size[lora])
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    for key in ("pg","fiqa","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    report = audit(a.folder,dict(pg=a.pg,fiqa=a.fiqa))
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report["decisions"],indent=2))
