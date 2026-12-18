"""Audit the calibration-only q3 allocation. Fractions refer to calibration, not quality."""
import csv
import json
import math
from pathlib import Path
import sys


def summarize(root):
    data = json.loads((root/"energy.json").read_bytes())
    early = json.loads((root/"energy_early.json").read_bytes())
    assert data["split"]=="calibration" and data["depth"]==40
    assert early["docs"]==data["docs"]
    assert [r["id"] for r in data["docs"]]==list(range(200000,200017))+list(range(250000,250004))
    assert len({r["token_sha256"] for r in data["docs"]})==21
    routes = sum(r["tokens"] for r in data["docs"])*8
    for k in ("counts","order","energy"):
        assert len(data[k])==40 and data[k][0]==early[k][0]
    for i,(counts,order,e) in enumerate(zip(data["counts"],data["order"],data["energy"],strict=True)):
        assert len(counts)==len(e)==256 and sum(counts)==routes
        assert all(math.isfinite(x) and x>=0 for x in e)
        assert all(n>0 or x==0 for n,x in zip(counts,e))
        assert sorted(range(256),key=lambda j:-e[j])==order
        by_count = sorted(range(256),key=lambda j:-counts[j])[:138]
        by_energy = order[:138]
        yield dict(layer=i,routes=routes,active=sum(n>0 for n in counts),
                   coverage_energy=sum(e[j] for j in by_energy)/sum(e),
                   coverage_frequency=sum(e[j] for j in by_count)/sum(e),
                   selected_routes=sum(counts[j] for j in by_energy),
                   common=len(set(by_count)&set(by_energy)))


if __name__=="__main__":
    rows = list(summarize(Path(sys.argv[1])))
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
