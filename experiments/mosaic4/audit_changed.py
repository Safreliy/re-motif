"""Reconcile all five CPU-discrepant models with full RTX replay hashes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit import require
from stats import cost_table, records, key


def verify(raw, price, report):
    cost = cost_table(price)
    changed = {k:v for k,v in cost.items() if v["disagree"]}
    require(len(changed)==5 and all(v["disagree"]==1 for v in changed.values()),"CPU differences")
    originals = {cost[key(r)]["task_sha"]:r for r in records(raw) if key(r) in changed}
    require(len(originals)==5,"Missing original")
    replay = json.loads((report/"extra.json").read_text())
    archive = report/"changed.zip"
    require(sha256(archive.read_bytes()).hexdigest()==replay["archive_sha256"], "Replay bundle")
    results = []
    with ZipFile(archive) as z:
        cases = json.loads(z.read("cases.json"))
        for case,run in zip(cases,replay["records"],strict=True):
            r = originals.pop(run["task_sha"])
            row = changed[key(r)]
            require(r["method"]==case["method"] and r["task"]==case["task"], "Case identity")
            for kind in ("shared","task"):
                name=case["paths"][kind]
                buf=z.read(name)
                h=sha256(buf).hexdigest()
                require(name==h+".nm4" and row[kind+"_sha"]==h and len(buf)==row[kind+"_bytes"], "Model hash")
            digest=sha256(bytes(r["pred"])).hexdigest()
            require(digest==case["pred_sha"]==run["sha256"] and run["same"] and run["n"]==r["n"], "Digest")
            require([r["pred"][i] for i in case["idx"]]==run["predictions"], "RTX decisions")
            results.append(dict(key=key(r), n=r["n"], sha256=digest, checked_positions=case["idx"]))
    require(len(results)==4 and len(originals)==1,"Unexpected replay size")
    r=next(iter(originals.values()))
    require(r["method"]=="free_grow" and r["k"]==100 and r["task"]=="c10all","Missing t100")
    results.append(dict(key=key(r), n=r["n"], covered_by="audit_rtx.py"))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",nargs="+",type=Path,required=True)
    p.add_argument("--costs",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(verify(args.raw,args.costs,args.report),indent=2))
