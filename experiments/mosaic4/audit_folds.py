"""Post-confirmation validation-only comparison of stratified 5-fold vs 80/20."""
from collections import defaultdict
from itertools import product
import argparse
import json
from pathlib import Path
import numpy as np
from audit import require
from audit_prefix import spearman
from stats import key, records, describe, PRIMARY


def audit(baseline,folds):
    ref = {key(row):row for row in baseline}
    expected = set(product(PRIMARY,("c10","c11"),(20,100),range(5),range(3)))
    require(ref.keys()==expected, "Reference grid")
    groups = defaultdict(lambda:defaultdict(dict))
    seen = set()
    for row in folds:
        uid = key(row)
        m,t,k,s,r = uid
        require(uid in expected and uid not in seen, "Duplicate or unknown fold run")
        seen.add(uid)
        require(all(row[name]==v for name,v in ref[uid].items()), f"Changed outer/inner predictions {uid}")
        counts = np.array(row["inner_folds"])
        require(counts.shape==(5,32) and np.issubdtype(counts.dtype,np.integer) and
                counts.min()>=0 and counts.max()<=k, "Fold score range")
        require(counts[-1].tolist()==row["inner"],"Original fifth fold changed")
        single,all_folds = counts[-1],counts.sum(axis=0)
        y = row["outer"]
        i,j = int(single.argmax()),int(all_folds.argmax())
        require(i==row["winner"] and row["correct"]==y[i],"Original winner mismatch")
        g = groups[m,k]
        x = t,s,r
        g["changed"][x] = int(i!=j)
        g["single_pct"][x],g["five_pct"][x] = y[i]/12.5,y[j]/12.5
        g["delta_pp"][x] = (y[j]-y[i])/12.5
        old,new = spearman(single,y),spearman(all_folds,y)
        if old is not None and new is not None:
            g["rho_single"][x],g["rho_five"][x],g["rho_delta"][x] = old,new,new-old
        for method in ["single","five"]:
            seconds = row[method+"_s"]
            require(0<seconds<3600,"Timing")
            g[method+"_ms"][x] = 1000*seconds
    require(seen==expected,"Fold run incomplete")
    output = []
    for (m,k),g in sorted(groups.items()):
        timing = {}
        for name in ["single_ms","five_ms"]:
            timing[name] = float(np.median(list(g[name].values())))
        output.append(dict(method=m,k=k,median=timing,
            time_ratio=sum(g["five_ms"].values())/sum(g["single_ms"].values()),
            metrics={name:describe(d) for name,d in g.items()}))
    return output


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix",type=Path)
    p.add_argument("folds",type=Path)
    args = p.parse_args()
    print(json.dumps(audit(records([args.prefix]),records([args.folds])),indent=2))
