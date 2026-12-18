"""Report PPL changes and KL contrasts on paired documents; exact enumeration for prose."""
import csv
import itertools
import json
import math
from pathlib import Path
import random
import sys


def contrasts(rows):
    strata = {}
    for j,r in enumerate(rows):
        strata.setdefault(r["domain"],[]).append(j)
    rng = random.Random(1919)
    if len(rows)==4 and len(strata)==1:
        samples = list(itertools.product(range(4),repeat=4))
    else:
        samples = [[rng.choice(g) for g in strata.values() for _ in g] for _ in range(5000)]
    counts = [r["metrics"]["teacher"]["targets"] for r in rows]
    def average(values,ids):
        return math.fsum(values[j] for j in ids)/sum(counts[j] for j in ids)
    for key in rows[0]["direct_kl_sum"]:
        a,b = key.split("_to_")
        def diff(k):
            return [r["metrics"][b][k]-r["metrics"][a][k] for r in rows]
        result = dict(pair=key,n=len(rows),targets=sum(counts))
        for metric,vals in (("ppl_pct",diff("nll")),("delta_teacher_kl",diff("kl_sum")),
                            ("direct_kl",[r["direct_kl_sum"][key] for r in rows])):
            def value(ids):
                x = average(vals,ids)
                return 100*math.expm1(x) if metric=="ppl_pct" else x
            ordered = sorted(value(ids) for ids in samples)
            result[metric]=value(range(len(rows)))
            for q,label in ((.025,"lo"),(.975,"hi")):
                result[metric+"_"+label] = ordered[math.ceil(q*len(ordered))-1]
        yield result


def report(path):
    data = json.loads(path.read_bytes())
    for name,group in (("tech",data),("prose",data["prose"])):
        for row in contrasts(group["rows"]):
            expected = group["contrasts"][row["pair"]]
            assert math.isclose(row["direct_kl"],expected["kl"],abs_tol=1e-10)
            assert math.isclose(row["ppl_pct"],expected["point"]["growth_pct"],abs_tol=1e-10)
            yield dict(group=name,**row)


if __name__=="__main__":
    rows = list(report(Path(sys.argv[1])))
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
