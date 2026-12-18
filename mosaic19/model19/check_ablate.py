"""Check K176 provenance, reproduce both references, attach pooled routing shares."""
import csv
import json
import math
from pathlib import Path
import sys
from .ablation_table import contrasts


def report(roots):
    def read(name):
        return json.loads(next(p/name for p in roots if (p/name).exists()).read_bytes())
    d = read("network_ablate.json")
    ref = read("network_full176.json")
    manifest = read("banks_all_K176_q4x131_0_40.json")
    assert len(d["sha256"])==40 and d["sha256"]==ref["sha256"]=={
        manifest[str(i)]["path"]:manifest[str(i)]["sha256"] for i in range(40)}
    assert len(d["routes"])==160
    for name,n,g,h in (("tech",17,d,ref),("prose",4,d["prose"],ref["prose"])):
        assert len(g["rows"])==n
        for row,prior in zip(g["rows"],h["rows"],strict=True):
            assert all(row[k]==prior[k] for k in ("id","domain","token_sha256"))
            assert all(row["metrics"][k]==prior["metrics"][k] for k in ("teacher","bank40"))
            assert all(v["targets"]==255 for v in row["metrics"].values())
        pooled = {}
        for model in ("teacher","bank40"):
            layers = [r for r in d["routes"] if r["group"]==name and r["model"]==model]
            assert sorted(r["layer"] for r in layers)==list(range(40))
            assert all(r["routes"]==n*256*8 and 0<=r["excluded"]<=r["routes"]
                       and 0<=r["excluded_mass"]<=r["mass"] for r in layers)
            counts = {k:sum(r[k] for r in layers) for k in ("routes","excluded","mass","excluded_mass")}
            counts["excluded_pct"] = 100*counts["excluded"]/counts["routes"]
            counts["mass_pct"] = 100*counts["excluded_mass"]/counts["mass"]
            pooled.update({model+"_"+k:v for k,v in counts.items()})
        for pair in contrasts(g["rows"]):
            a,b = pair["pair"].split("_to_")
            pa,pb = [math.exp(math.fsum(r["metrics"][k]["nll"] for r in g["rows"])/(255*n)) for k in (a,b)]
            assert math.isclose(100*(pb/pa-1),pair["ppl_pct"],abs_tol=1e-10)
            assert math.isclose(pair["direct_kl"],g["contrasts"][pair["pair"]]["kl"])
            yield dict(group=name,ppl_a=pa,ppl_b=pb,**pair,**pooled)


if __name__=="__main__":
    out = list(report(list(map(Path,sys.argv[1:]))))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(out[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
