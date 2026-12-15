"""Post-hoc paired contrasts for train.factorial, dev only. NumPy and stdlib."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .audit_cycle import SEEDS,METRICS,sha,check_label,bootstrap,interval,require
else:
    from audit_cycle import SEEDS,METRICS,sha,check_label,bootstrap,interval,require


def matrix(root,section,labels,case):
    domain = section["domain"]
    require(sha(labels) in section["inputs"].values(),"qrels hash")
    queries = list(map(json.loads,labels.read_text("utf8").splitlines()))
    query = {q["id"]:q for q in queries}
    require(len(query)==len(queries),"duplicate qid")
    values = {}
    for key,run in section["runs"].items():
        require(key==".".join((case,str(run["seed"]),run["coeff"],run["route"])),"wrong tag")
        path = root/run["ranks"]
        require(sha(path)==run["sha256"],"changed ranks")
        ranks = list(map(json.loads,path.read_text("utf8").splitlines()))
        by_id = {x["id"]:x for x in ranks}
        require(set(query)==set(by_id) and len(query)==len(ranks),"changed query set")
        for id_,q in query.items():
            row = by_id[id_]
            require(len(set(row["ranked"][:50]))==50,"bad top 50")
            check_label(row,q)
        a = np.array([[by_id[i][m] for m in METRICS] for i in query])
        require(np.allclose(a.mean(0),[run["metrics"][m] for m in METRICS],atol=1e-12,rtol=0),
                "summary mismatch")
        values.setdefault((run["coeff"],run["route"]),{})[run["seed"]] = a
    tables = {}
    for (c,r),v in values.items():
        if (c,r)==("none","none"):
            v = {seed:v[SEEDS[0]] for seed in SEEDS}
        require(set(v)==set(SEEDS),"missing seed")
        tables[c+"."+r] = np.stack([v[i] for i in SEEDS])
    require(len(tables)==(20 if case.endswith("5r") else 12),"incomplete grid")
    return queries,tables


def contrasts(q,tables,domain,lang=None):
    idx = [i for i,x in enumerate(q) if not lang or x["lang"]==lang]
    group = [q[i]["family"] if domain=="pg" else q[i]["id"] for i in idx]
    matrices = {k:a[:,idx] for k,a in tables.items()}
    pairs = [
        ("learned.learned","learned.none"),     # remove routes without retraining
        ("learned.learned","learned.random"),   # random routes with own coefficients
        ("learned.learned","identity.none"),    # independently trained control
        ("learned.learned","random.random"),
        ("learned.none","identity.none"),       # training path effect
        ("none.learned","none.none"),           # learned routes alone
        ("none.random","none.none"),
        ("random.random","random.none"),
        ("random.learned","random.random"),
        ("identity.learned","identity.none")]
    if "learned.foreign" in matrices:
        pairs.extend([("learned.learned","learned.foreign"),("foreign.learned","foreign.foreign"),
                      ("learned.learned","foreign.learned"),("learned.foreign","foreign.foreign"),
                      ("learned.learned","foreign.foreign")])
    deltas = np.stack([matrices[a]-matrices[b] for a,b in pairs],axis=2)
    # Estimate within each query across seeds before cluster resampling.
    draws = bootstrap(deltas.mean(0),group,np.random.default_rng(808),10000)
    effects = {}
    for i,(a,b) in enumerate(pairs):
        diff = deltas[:,:,i]
        row = interval(diff.mean((0,1)),draws[:,i])
        row["seeds"] = diff.mean(1).tolist()
        row["affected_nDCG"] = int((np.abs(diff.mean(0)[:,0])>1e-12).sum())
        effects[a+" - "+b] = row
    return dict(n=len(idx),groups=len(set(group)),means={k:v.mean((0,1)).tolist()
                for k,v in matrices.items()},contrasts=effects)


def audit(root,labels):
    file = root/"factorial.json"
    meta = json.loads(file.read_text("utf8"))
    require(meta["split"]=="dev" and meta["index"]=="fixed","only dev")
    require(set(meta["domains"])=={"fiqa11r","pg5r","fiqa5r"},"missing experiment")
    result = dict(split="dev",exploratory=True,manifest_sha256=sha(file),seeds=SEEDS,
                  metrics=METRICS,order="coefficients.routes",bootstrap=dict(n=10000,seed=808),
                  cases={})
    for case,section in meta["domains"].items():
        d = section["domain"]
        q,tables = matrix(root,section,labels[d],case)
        for lang in ([None,"en","ru"] if d=="pg" else [None]):
            summary = contrasts(q,tables,d,lang)
            result["cases"][case+"."+(lang or "all")] = summary
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    for key in ("pg","fiqa","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    result = audit(args.root,dict(pg=args.pg,fiqa=args.fiqa))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for case,data in result["cases"].items():
        print(case)
        for key,row in data["contrasts"].items():
            if key.startswith("learned.learned - "):
                print(key,row["ndcg10"])
