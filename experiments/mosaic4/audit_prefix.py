"""Exploratory selection diagnostic. Outer scores never select a model."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit import require
from stats import key, records, describe, PRIMARY


def midranks(x):
    x = np.asarray(x)
    return (x[:,None]>x).sum(1) + .5*(x[:,None]==x).sum(1)


def spearman(x,y):
    a,b = midranks(x),midranks(y)
    a -= a.mean()
    b -= b.mean()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm>0 else None


def evaluate(baseline,diagnostic,paired=False):
    reference = {key(d):d for d in baseline if d["method"] in PRIMARY}
    expected = set(product(PRIMARY,("c10","c11"),(20,100),range(5),range(3)))
    require(reference.keys()==expected, "Baseline grid")
    changes = defaultdict(lambda:defaultdict(dict))
    seen = set()
    for row in diagnostic:
        ident = key(row)
        require(ident in expected and ident not in seen, "Repeated case")
        seen.add(ident)
        orig = reference[ident]
        m,t,k,s,r = ident
        x,y = row["inner"],row["outer"]
        require(len(x)==len(y)==32 and x==orig["log"]["correct"], f"Inner drift {ident}")
        require(row["n_inner"]==k and row["n_outer"]==1250, "Denominators")
        require(all(0<=n<=1250 for n in y), "Score range")
        w = x.index(max(x))
        require(w==orig["log"]["winner"] and y[w]==orig["correct"], f"Outer drift {ident}")
        def store(name,value):
            if value is not None:
                changes[m,k][name][t,s,r] = value
        store("spearman",spearman(x,y))
        store("inner_winner_pct",100*x[w]/k)
        store("mean_outer_pct",float(np.mean(y)/12.5))
        store("winner_minus_mean_pp",float((y[w]-np.mean(y))/12.5))
        store("best_outer_minus_winner_pp",(max(y)-y[w])/12.5)
        for budget in [1,2,4,8,16,32]:
            pick = x.index(max(x[:budget]))
            store(f"outer_{budget}",y[pick]/12.5)
            store(f"gain_{budget}",(y[pick]-y[0])/12.5)
    require(seen==expected,"Missing diagnostic")
    if paired:
        result = []
        for k in [20,100]:
            a,b = [changes[m,k] for m in PRIMARY]
            metrics = {}
            for name in ("mean_outer_pct","winner_minus_mean_pp","outer_32"):
                metrics[name] = {c:a[name][c]-b[name][c] for c in a[name]}
            for c,total in metrics["outer_32"].items():
                require(abs(total-metrics["mean_outer_pct"][c]-metrics["winner_minus_mean_pp"][c])<1e-9,
                        "Decomposition")
            result.append(dict(k=k,delta_uniform=describe(metrics["mean_outer_pct"]),
                               delta_selection=describe(metrics["winner_minus_mean_pp"]),
                               delta_total=describe(metrics["outer_32"])))
        return result
    return [dict(method=m,k=k,metrics={name:describe(d) for name,d in metrics.items()})
            for (m,k),metrics in sorted(changes.items())]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("diagnostic",type=Path)
    parser.add_argument("--paired",action="store_true",help="Decompose growth into uniform map and search terms")
    args = parser.parse_args()
    print(json.dumps(evaluate(records([args.baseline]),records([args.diagnostic]),args.paired),indent=2))
