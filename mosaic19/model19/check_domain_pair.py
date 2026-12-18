"""Verify a follow-up against job 308 and use protocol.bootstrap on both endpoints."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from .paired_network import paired as exact


def check(root,tag):
    from mosaic19.protocol.bootstrap import paired
    def read(name):
        return json.loads((root/name).read_bytes())
    def sha(name):
        return hashlib.sha256((root/name).read_bytes()).hexdigest()
    ref = read("network_domain.json")
    d = read(f"network_{tag}.json")
    assert sha("network_domain.json")==d["source_sha256"]
    assert ref["tokenizer"]==d["tokenizer"]
    layers = set(map(str,range(40)))
    base = ["m8"] if tag=="m8q2" else ["t8","m8"]
    captures = {str(x["layer"]):x["sha256"] for x in read("teacher_domain.json")}
    for name in base+[tag]:
        info = d["domain_plans"][name]
        if name in base:
            assert info==ref["domain_plans"][name] and d["configs"][name]==ref["configs"][name]
        assert d["configs"][name]=={k:dict(dp=6,subset=name) for k in layers}
        assert info["plan_sha256"]==sha(f"dp_plan_{name}.json")
        assert info["metadata_sha256"]==sha(f"dp_calibration_{name}.json")
        plan = read(f"dp_plan_{name}.json")
        meta = read(f"dp_calibration_{name}.json")
        assert set(plan)==set(meta)==layers
        for k,v in meta.items():
            assert v["calibration_sha256"]==captures[k] and v["bits"]==plan[k]
            assert v["docs"]==info["docs"] and len(plan[k])==256
            if name=="m8q2":
                assert min(plan[k])>=2 and v["subset_sha256"]==m8[k]["subset_sha256"]
        if name=="m8":
            m8 = meta
    for label,g,h,n in (("tech",d,ref,17),("prose",d["prose"],ref["prose"],4)):
        assert g["data"]==h["data"] and len(g["rows"])==n
        for a,b in zip(g["rows"],h["rows"],strict=True):
            assert all(a[k]==b[k] for k in ("id","domain","token_sha256"))
            assert all(a["metrics"][k]==b["metrics"][k] for k in ["teacher"]+base)
            assert all(x["targets"]==255 for x in a["metrics"].values())
        for pair in exact(g):
            a,b = pair["A"],pair["B"]
            out = dict(group=label,A=a,B=b,n=n,targets=n*255)
            for side,name in zip(("A","B"),(a,b)):
                for metric in ("ppl","kl"):
                    out[metric+"_"+side]=g["summary"][name][metric]
            for key,stat in (("nll","growth_pct"),("kl_sum","delta_kl")):
                rows = [dict(id=r["id"],domain=r["domain"],targets=255,
                             nll_t=r["metrics"][a][key],nll_s=r["metrics"][b][key]) for r in g["rows"]]
                # Run the identical stratified sampler on KL totals, then invert expm1.
                score = paired(rows)
                from math import log1p
                bounds = score["ci95"]["growth_pct"]
                if key=="kl_sum":
                    bounds = [log1p(x/100) for x in bounds]
                out[stat] = pair[stat]
                out[stat+"_wins_B"] = pair[stat+"_wins_B"]
                out[stat+"_protocol_lo"],out[stat+"_protocol_hi"] = bounds
                for end in ("lo","hi"):
                    out[stat+"_exact4_"+end] = pair[stat+"_"+end] if n==4 else ""
            yield out


if __name__=="__main__":
    results = list(check(Path(sys.argv[1]),sys.argv[2]))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(results[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
