"""Verify selected replacements and aggregate next-token loss by document group."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from .plans import model_plan


def summarize(tag,group,rows,plans,summary=None):
    n = len(rows)*255
    teacher = math.fsum(r["metrics"]["teacher"]["nll"] for r in rows)
    for name,plan in plans.items():
        metrics = [r["metrics"][name] for r in rows]
        assert all(m["targets"]==255 for m in metrics)
        diffs = [m["nll"]-r["metrics"]["teacher"]["nll"] for m,r in zip(metrics,rows)]
        loss = math.fsum(m["nll"] for m in metrics)
        delta = math.fsum(diffs)/n
        ppl = math.exp(loss/n)
        kl = math.fsum(m["kl_sum"] for m in metrics)/n
        if summary:
            s = summary[name]
            assert s["targets"]==n and math.isclose(s["ppl"],ppl) and math.isclose(s["kl"],kl)
        layers = sorted(map(int,plan))
        result = dict(run=tag,group=group,variant=name,count=len(layers),
                      layers=" ".join(f"L{i:02}" for i in layers),
                      docs=" ".join(str(r["id"]) for r in rows),targets=n,
                      teacher_nll=teacher,nll=loss,delta_nll=loss-teacher,delta_per_token=delta,
                      teacher_ppl=math.exp(teacher/n),ppl=ppl,growth_pct=100*math.expm1(delta),
                      kl=kl,wins=sum(x<0 for x in diffs),lo="",hi="")
        if len(rows)==4:
            ordered = sorted(100*math.expm1(math.fsum(sample)/n)
                             for sample in itertools.product(diffs,repeat=4))
            result.update(lo=ordered[6],hi=ordered[249])
        yield result


def audit(roots):
    def raw(name):
        return next(root/name for root in roots if (root/name).is_file()).read_bytes()
    def read(name):
        return json.loads(raw(name))
    ref = read("network_full176.json")
    assert len(ref["rows"])==17 and len(ref["prose"]["rows"])==4
    for tag in ("compare","depth176"):
        d = read(f"network_{tag}.json")
        if tag=="compare":
            assert d["configs"]==json.loads(Path(__file__).with_name("devplan.json").read_bytes())
            assert d["energy_sha256"]==ref["energy_sha256"]==hashlib.sha256(raw("energy.json")).hexdigest()
        else:
            assert d["configs"]==json.loads(json.dumps(model_plan(176,"depth")))
            assert d["sha256"]==ref["sha256"]
        paths = {p for plan in d["configs"].values() for p in plan.values() if isinstance(p,str)}
        assert paths==set(d["sha256"])
        for p in paths:
            bank = read("bank_"+Path(p).stem+".json")
            assert bank["path"].replace(chr(92),"/")==p and bank["sha256"]==d["sha256"][p]
        assert d["tokenizer"]==ref["tokenizer"]
        for group,g,full in (("tech4",d,ref),("books4",d["prose"],ref["prose"])):
            assert g["data"]==full["data"] and len(g["rows"])==4
            for x,y in zip(g["rows"],full["rows"][:4],strict=True):
                assert all(x[k]==y[k] for k in ("id","domain","token_sha256"))
                assert x["metrics"]["teacher"]==y["metrics"]["teacher"]
                if tag=="depth176":
                    assert x["metrics"]["bank40"]==y["metrics"]["bank40"]
            yield from summarize(tag,group,g["rows"],d["configs"],g["summary"])
            if group=="tech4":
                for domain in ("docs","python"):
                    subset = [r for r in g["rows"] if r["domain"]==domain]
                    assert len(subset)==2
                    yield from summarize(tag,domain,subset,d["configs"])
    for group,rows in (("tech17",ref["rows"]),("other13",ref["rows"][4:])):
        yield from summarize("full176",group,rows,{"bank40":ref["configs"]["bank40"]})


if __name__=="__main__":
    rows = list(audit(list(map(Path,sys.argv[1:]))))
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
