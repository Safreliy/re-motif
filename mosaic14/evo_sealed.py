"""Read-only D contrasts from the single XIV sealed evaluation."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from evo_pairs import SEEDS, RULES, paired
from evo_summary import check


def compare(root):
    frozen = (root/"freeze.json").read_bytes()
    digest = hashlib.sha256(frozen).hexdigest()
    check(digest=="3e0db09d983a22a418e04ad771773edbbc843b05e3501fd942f3f9ed2e39f164", "freeze")
    freeze = json.loads(frozen)
    index = {x["name"]:x for x in freeze["runs"]}
    data = {}
    lengths = None
    for name in (*RULES, "hier_both", "flat_both", "tied", "two_stage", "wide", "narrow"):
        values = []
        for seed in SEEDS:
            tag = ("evo_" if name in RULES else "")+name+"_"+str(seed)
            r = json.loads((root/tag/"sealed.jsonl").read_text())
            check(all(r[k]==v for k,v in index[tag].items()), tag)
            check(r["freeze_sha256"]==digest and r["manifest_sha256"]==freeze["manifest_sha256"], tag)
            docs = r["docs"]
            check([d["id"] for d in docs]==list(range(128)), "docs")
            n = [d["n_tokens"] for d in docs]
            if lengths is None:
                lengths = n
            check(n==lengths and sum(n)==r["n_tokens"], "length")
            v = [d["nll_sum"] for d in docs]
            check(math.isclose(math.fsum(v), r["nll_sum"]) and
                  math.isclose(math.exp(math.fsum(v)/sum(n)), r["ppl"]), "ppl")
            values.append(v)
        data[name] = np.array(values)
    # Same document draw for every seed and every model.
    weights = np.random.default_rng(14).multinomial(128,[1/128]*128,size=20000)
    tokens = weights @ lengths
    results = {}
    for x in RULES:
        for y in data:
            if x==y:
                continue
            diff = data[x]-data[y]
            seed = paired((diff.sum(axis=1)/sum(lengths)).tolist())
            docs = diff.mean(axis=0)
            bootstrap = (weights @ docs)/tokens
            results[x+"/"+y] = dict(**seed, docs_lower=int((docs<0).sum()),
                                      doc_ci=(100*np.expm1(np.quantile(bootstrap,[.025,.975]))).tolist())
    return dict(seeds=SEEDS, n_tokens=sum(lengths), contrasts=results,
                ppl={x:np.exp(v.sum(axis=1)/sum(lengths)).tolist() for x,v in data.items()},
                geo={x:math.exp(v.sum()/len(SEEDS)/sum(lengths)) for x,v in data.items()})


if __name__ == "__main__":
    import sys
    print(json.dumps(compare(Path(sys.argv[1])), allow_nan=False, indent=2))
