"""Check FiQA training trajectories, endpoint replays and paired dev metrics."""
import argparse
import json
from pathlib import Path
import numpy as np

if __package__:
    from .audit_cycle import sha, require, check_label, interval, bootstrap, SEEDS, METRICS
else:
    from audit_cycle import sha, require, check_label, interval, bootstrap, SEEDS, METRICS


CUTS = (0,1,84,168,336)


def audit(folder,labels):
    meta = json.loads((folder/"summary.json").read_text("utf8"))
    endpoints = json.loads((folder/"endpoints.json").read_text("utf8"))
    require(len(endpoints)==6,"missing endpoints")
    for name,v in endpoints.items():
        require(v["tensors_equal"] and v["ranks_equal"],"endpoint drift "+name)
    require(sha(labels) in meta["sha256"].values(),"wrong FiQA dev")
    queries = list(map(json.loads,labels.read_text("utf8").splitlines()))
    ids = [q["id"] for q in queries]
    require(len(set(ids))==len(queries)==500,"wrong qids")
    result = dict(summary_sha256=sha(folder/"summary.json"),endpoints=endpoints,
                  split="dev",exploratory=True,seeds=SEEDS,metrics=METRICS,
                  bootstrap=dict(n=10000,seed=808,unit="qid"),cuts={},comparisons={})
    histories,scores = {},{}
    for k in CUTS:
        rows,stats = [],[]
        for seed in SEEDS:
            tag = f"lock{k}.{seed}"
            info = meta["runs"][tag]
            require(sha(folder/(tag+".pt"))==info["map_sha256"],"map changed")
            path = folder/(tag+".dev.jsonl")
            rank = list(map(json.loads,path.read_text("utf8").splitlines()))
            require(len(rank)==len(queries),"query count")
            for r,q in zip(rank,queries):
                check_label(r,q)
            a = np.array([[x[m] for m in METRICS] for x in rank])
            require(np.allclose(a.mean(0),[info["dev"][m] for m in METRICS],rtol=0,atol=1e-12),
                    "summary mismatch")
            rows.append(a)
            h = np.array(info["local_routes"])
            require(h.shape==(337,12,2) and np.all(h[k:]==h[k]),"not frozen")
            require(h.min()>=0 and h.max()<128 and np.all(h[:,:,0]!=h[:,:,1]),"bad route")
            changes = (h[1:]!=h[:-1]).any(-1)
            require(changes.sum(1).tolist()==info["changed_per_step"],"bad telemetry")
            histories[seed,k] = h
            stats.append(dict(seed=seed,rank_sha256=sha(path),means=a.mean(0).tolist(),
                              changes_per_quarter=changes.reshape(4,84,12).sum((1,2)).tolist(),
                              changes=int(changes.sum()),last_change_per_layer=[
                                  int(np.flatnonzero(v)[-1]+1) if v.any() else 0 for v in changes.T]))
        scores[k] = np.stack(rows)
        result["cuts"][k] = dict(per_seed=stats,mean=scores[k].mean((0,1)).tolist())
    for seed in SEEDS:
        for k in CUTS:
            require(np.array_equal(histories[seed,k][:k+1],histories[seed,336][:k+1]),
                    "training prefixes disagree")
    for k in (0,1,84,168):
        for ref in ((336,) if k==0 else (336,0)):
            diff = scores[k]-scores[ref]
            stats = interval(diff.mean((0,1)),bootstrap(diff.mean(0),ids,np.random.default_rng(808),10000))
            stats["per_seed"] = diff.mean(1).tolist()
            result["comparisons"][f"{k} - {ref}"] = stats
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    stats = audit(a.folder,a.labels)
    a.out.write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for k,row in stats["cuts"].items():
        print(k,row["mean"],[v["changes_per_quarter"] for v in row["per_seed"]])
