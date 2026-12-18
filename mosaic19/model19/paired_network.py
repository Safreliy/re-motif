"""Direct comparisons from document totals; deltas always compare B with A."""
import csv
import itertools
import json
import math
import random
import sys
from pathlib import Path


def paired(group):
    rows = group["rows"]
    strata = [[i for i,r in enumerate(rows) if r["domain"]==key]
              for key in sorted({r["domain"] for r in rows})]
    rng = random.Random(1919)
    samples = (list(itertools.product(range(4),repeat=4)) if len(rows)==4 and len(strata)==1 else
               [[rng.choice(g) for g in strata for _ in g] for _ in range(5000)])
    n = [r["metrics"]["teacher"]["targets"] for r in rows]
    for k,summary in group["summary"].items():
        m = [r["metrics"][k] for r in rows]
        assert n==[row["targets"] for row in m]
        assert math.isclose(summary["ppl"],math.exp(math.fsum(x["nll"] for x in m)/sum(n)))
        assert math.isclose(summary["kl"],math.fsum(x["kl_sum"] for x in m)/sum(n),abs_tol=1e-10)
    for a,b in itertools.combinations(group["summary"],2):
        if (a,b)==("bank40","mixed40"):
            a,b = b,a
        result = dict(A=a,B=b,docs=len(rows),targets=sum(n),resamples=len(samples))
        for metric,key in (("growth_pct","nll"),("delta_kl","kl_sum")):
            delta = [r["metrics"][b][key]-r["metrics"][a][key] for r in rows]
            def stat(ids):
                x = math.fsum(delta[i] for i in ids)/sum(n[i] for i in ids)
                return math.expm1(x)*100 if key=="nll" else x
            result[metric] = stat(range(len(rows)))
            result[metric+"_wins_B"] = sum(x<0 for x in delta)
            ordered = sorted(stat(ids) for ids in samples)
            for p,label in ((.025,"lo"),(.975,"hi")):
                result[metric+"_"+label] = ordered[math.ceil(p*len(samples))-1]
        if "direct_kl_sum" in rows[0]:
            if a=="teacher":
                values = [r["metrics"][b]["kl_sum"] for r in rows]
            else:
                values = [r["direct_kl_sum"][a+"_to_"+b] for r in rows]
            def direct(ids):
                return math.fsum(values[i] for i in ids)/sum(n[i] for i in ids)
            ordered = sorted(direct(ids) for ids in samples)
            result.update(kl_A_to_B=direct(range(len(rows))),
                          kl_A_to_B_lo=ordered[math.ceil(.025*len(samples))-1],
                          kl_A_to_B_hi=ordered[math.ceil(.975*len(samples))-1])
        yield result


if __name__=="__main__":
    data = json.loads(Path(sys.argv[1]).read_bytes())
    rows = [dict(group=key,**r) for key,g in (("tech",data),("prose",data["prose"])) for r in paired(g)]
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
