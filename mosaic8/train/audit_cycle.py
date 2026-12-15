"""Independent paired audit of CE5r cycles, including the auxiliary EN challenge.

Reads one directory exported by swap.py. No torch, network, or model needed.
The secondary contrast is (PG map − FiQA map on PG EN) minus the same
difference on FiQA EN. Both controls use identical bootstrap replicates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


METHODS = ("both", "random_gain")
SEEDS = (81,82,83)
METRICS = ("ndcg10","recall50")
DOMAINS = ("pg","fiqa")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def check_label(row, q):
    relevant = set(q["pos"])
    require(len(relevant)>0,"empty relevant set")
    require(q["id"]==row["id"] and q.get("lang")==row.get("lang") and
            q.get("family",q["id"])==row["family"],"query metadata mismatch")
    discount = lambda rank: 1./math.log2(rank+2)
    ndcg = sum(discount(i) for i,r in enumerate(row["ranked"][:10]) if r in relevant)
    ndcg /= sum(discount(i) for i in range(min(10,len(relevant))))
    recall = len(relevant.intersection(row["ranked"][:50]))/len(relevant)
    require(abs(ndcg-row["ndcg10"])<1e-12 and abs(recall-row["recall50"])<1e-12,
            "recomputed metrics disagree")


def load(root,labels,domain,meta,expected,language="en",must_return=None):
    dictionary = None
    if labels:
        require(sha(labels) in meta["data"][domain].values(),"qrels hash mismatch")
        dictionary = {r["id"]:r for r in map(json.loads,labels.read_text("utf-8").splitlines())}
    refs, scores, returned = {},{},set()
    canonical = None
    for step in meta["runs"].values():
        path = step.get("path","base").replace("\\","/")
        if path!="base" and path not in expected:
            continue
        info = step["results"][domain]
        ranks = root/info["ranks"]
        require(sha(ranks)==info["ranks_sha256"],"rank bytes differ")
        if path!="base":
            require(step["map_sha256"]==expected[path],"changed map: "+path)
        if path in refs:
            require(info["return_equal"] and info["return_ranks_equal"] and
                    refs[path]==(info["ranks_sha256"],info["embeddings_sha256"]),
                    "return changed ranks or embeddings")
            returned.add(path)
            continue
        refs[path] = (info["ranks_sha256"],info["embeddings_sha256"])
        rows = list(map(json.loads,ranks.read_text("utf-8").splitlines()))
        keys = [(r["id"],r["family"],r.get("lang")) for r in rows]
        if canonical is None:
            canonical = keys
            require(len(set(i for i,_,_ in keys))==len(rows),"duplicate query")
            if dictionary is not None:
                require(set(dictionary)=={i for i,_,_ in keys},"changed split")
        require(canonical==keys,"query order or group changed")
        for r in rows:
            require(len(set(r["ranked"][:50]))==50,"missing top-50")
            if dictionary is not None:
                check_label(r,dictionary[r["id"]])
        a = np.array([[r[m] for m in METRICS] for r in rows],dtype=np.float64)
        require(np.allclose(a.mean(0),[info[m] for m in METRICS],atol=1e-12,rtol=0),
                "summary mismatch")
        scores[path] = a
    require(set(refs)==set(expected)|{"base"},"incomplete paired maps")
    if must_return is None:
        must_return = {p for p in expected if p.startswith("ce/pg5r/")}
    require({"base"}|must_return <= returned,
            "missing PG or base return")
    mask = np.array([language is None or lang==language for _,_,lang in canonical])
    require(mask.any(),"missing language slice: "+str(language))
    ids = [i for flag,(i,_,_) in zip(mask,canonical) if flag]
    groups = [g if domain=="pg" else i for flag,(i,g,_) in zip(mask,canonical) if flag]
    return ids,groups,{k:v[mask] for k,v in scores.items()}


def bootstrap(x,groups,rng,n):
    """x: [query, ...]. Resample whole groups, retaining query-weighted means."""
    unique,index = np.unique(groups,return_inverse=True)
    count = np.bincount(index)
    sums = np.zeros((len(unique),)+x.shape[1:])
    np.add.at(sums,index,x)
    results = []
    for start in range(0,n,256):
        idx = rng.integers(len(unique),size=(min(256,n-start),len(unique)))
        den = count[idx].sum(1).reshape((-1,)+(1,)*(x.ndim-1))
        results.append(sums[idx].sum(1)/den)
    return np.concatenate(results)


def interval(avg,boots):
    return {m:dict(mean=float(avg[j]),ci95=np.quantile(boots[:,j],[.025,.975]).tolist())
            for j,m in enumerate(METRICS)}

def audit(root,labels):
    meta = json.loads((root/"swap.json").read_text("utf-8"))
    bundle = Path(__file__).parent/"results/ce5r_bundle/bundle.json"
    expected = {r["source"]:r["original_sha256"] for r in
                json.loads(bundle.read_text("utf-8"))["files"].values()}
    require(meta["index"]=="fixed" and meta["args"]["batch"]==64,"wrong retrieval setting")
    require(not meta["args"].get("compact"),"adapted prefix")
    rng = np.random.default_rng(808)
    totals, samples = [],[]
    report = dict(split=meta["split"],swap_sha256=sha(root/"swap.json"),
                  qrels_recomputed=[d for d,v in labels.items() if v],
                  bootstrap=dict(seed=808,n=10000),matched_group_sha256=sha(bundle),scores={})
    for d in DOMAINS:
        ids,groups,results = load(root,labels.get(d),d,meta,expected)
        unique = sorted(set(groups))
        base = results["base"]
        summary = dict(n=len(ids),clusters=len(unique),base=dict(zip(METRICS,base.mean(0))))
        deltas = []
        for method in METHODS:
            pg,fiqa = [np.stack([results[f"ce/{map_domain}5r/{method}_contrast.{s}.pt"]
                                 for s in SEEDS]) for map_domain in DOMAINS]
            diff = (pg-fiqa).mean(0)
            deltas.append(diff)
            summary[method] = dict(pg_map=dict(zip(METRICS,pg.mean((0,1)))),
                                   fiqa_map=dict(zip(METRICS,fiqa.mean((0,1)))),
                                   per_seed_pg_minus_fiqa=(pg-fiqa).mean(1).tolist(),
                                   affected_ndcg=[ids[i] for i in np.flatnonzero(abs(diff[:,0])>1e-12)])
            if len(unique)>1:
                leave_out = np.array([diff[np.array(groups)!=g].mean(0) for g in unique])
                summary[method]["leave_cluster_out_ndcg"] = {
                    "min":float(leave_out[:,0].min()),"max":float(leave_out[:,0].max())}
        diff = np.stack([*deltas,deltas[0]-deltas[1]],axis=1)
        avg = diff.mean(0)
        reps = bootstrap(diff,groups,rng,10000)
        summary["pg_minus_fiqa"] = {
            key:interval(avg[j],reps[:,j]) for j,key in enumerate((*METHODS,"both_minus_random_gain"))}
        totals.append(avg)
        samples.append(reps)
        report["scores"][d] = summary
    report["interaction"] = {
        key:interval((totals[0]-totals[1])[j],(samples[0]-samples[1])[:,j])
        for j,key in enumerate((*METHODS,"both_minus_random_gain"))}
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pg",type=Path)
    parser.add_argument("--fiqa",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = audit(args.root,dict(pg=args.pg,fiqa=args.fiqa))
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result["interaction"],indent=2))
