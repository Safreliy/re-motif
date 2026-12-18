"""Audit network PLE-only variants against the common streaming teacher."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys


def audit(path,anchor,modes):
    data = json.loads(path.read_bytes())
    assert data["tokenizer"]==anchor["tokenizer"]
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())
    out = []
    domains = sorted({r["domain"] for r in data["rows"]})
    groups_to_check = [("technical",data,anchor),("prose",data["prose"],anchor["prose"])]
    for domain in domains:
        def subset(d):
            return dict(rows=[r for r in d["rows"] if r["domain"]==domain],data=d["data"])
        groups_to_check.append((domain,subset(data),subset(anchor)))
    for corpus,group,ref in groups_to_check:
        assert group["data"]==ref["data"]
        by_id = {row["id"]:row["metrics"] for row in group["rows"]}
        assert len(by_id)==len(group["rows"])==len(ref["rows"])
        rows = [by_id[row["id"]] for row in ref["rows"]]
        for row,base in zip(rows,ref["rows"]):
            assert row["teacher"]==base["metrics"]["teacher"]
            assert all(row[m]["targets"]==row["teacher"]["targets"] for m in modes)
        n = len(rows)
        rng = random.Random(1919)
        groups = {}
        for i,doc in enumerate(ref["rows"]):
            groups.setdefault(doc["domain"], []).append(i)
        strata = [sorted(groups[k], key=lambda i:ref["rows"][i]["id"]) for k in sorted(groups)]
        indices = [[rng.choice(g) for g in strata for _ in g] for _ in range(5000)]
        count = sum(row["teacher"]["targets"] for row in rows)
        for mode in ["teacher",*modes]:
            def total(k):
                return math.fsum(row[mode][k] for row in rows)
            ppl = math.exp(total("nll")/count)
            kl = total("kl_sum")/count
            acc = total("correct")/count
            for k,v in [("ppl",ppl),("kl",kl),("accuracy",acc)]:
                if "summary" in group:
                    assert math.isclose(group["summary"][mode][k],v,abs_tol=1e-7)
            delta = [r[mode]["nll"]-r["teacher"]["nll"] for r in rows]

            def growth(ids):
                return 100*math.expm1(sum(delta[i] for i in ids)/sum(rows[i]["teacher"]["targets"] for i in ids))

            boot = sorted(growth(ids) for ids in indices)
            cut = round(.025*(len(boot)-1))
            if "paired" in group and mode!="teacher":
                reported = group["paired"][mode]["ci95"]["growth_pct"]
                assert max(abs(i-j) for i,j in zip(reported,[boot[cut],boot[-1-cut]]))<1e-7
            out.append([corpus,mode,n,count,ppl,kl,acc,growth(range(n)),boot[cut],boot[-1-cut]])
    if data.get("sql"):
        for mode in ["teacher",*modes]:
            sql = data["sql"][mode]
            truth = {r["id"]:r for r in anchor["sql"]["teacher"]["rows"]}
            assert set(r["id"] for r in sql["rows"])==set(truth)
            for r in sql["rows"]:
                assert all(r[k]==truth[r["id"]][k] for k in ("gold","token_sha256","db_sha256"))
            hits = sum(r["pred"]==r["gold"] for r in sql["rows"])
            assert hits==sql["correct"]
            print("SQL",mode,hits,len(truth))
    return out


if __name__=="__main__":
    src = Path(sys.argv[1])
    base = json.loads((src.parent/"network_full176.json").read_bytes())
    modes = sys.argv[2:] or ["ple_q1","ple_q2"]
    results = audit(src,base,modes)
    with Path("ple_network.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["corpus","variant","documents","targets","ppl","kl","accuracy","growth_pct","lo95","hi95"])
        w.writerows(results)
