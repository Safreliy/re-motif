"""Join the independent RTX replay ledger to original hard GPU predictions and prices."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import json
from audit import ROOT,require
from stats import cost_table,records,key


def verify(raw,report,price):
    result=json.loads((report/"result.json").read_text())
    plan=report/"t100-check.csv"
    bundle=report/"t100-models.zip"
    for name,path in [("plans",plan),("archive",bundle)]:
        require(sha256(path.read_bytes()).hexdigest()==result[name],name)
    costs=cost_table(price)
    digest=sha256()
    size=0
    seen=set()
    with ZipFile(bundle) as archive,plan.open(newline="") as f:
        for original,task in zip(records([raw]),csv.DictReader(f),strict=True):
            require(original["task"]==task["task"],"Task order")
            prices=costs[key(original)]
            for kind in ("shared","task"):
                h=task[kind+"_sha"]
                require(prices[kind+"_sha"]==h,"Deployment identifier")
                payload=archive.read(f"models/{h}.nm4")
                require(sha256(payload).hexdigest()==h and len(payload)==prices[kind+"_bytes"],"Bytes")
            require(key(original) not in seen,"Repeated row")
            seen.add(key(original))
            pred=bytes(original["pred"])
            require(sha256(pred).hexdigest()==task["pred_sha"],"Original predictions")
            digest.update(pred)
            size+=len(pred)
    require(size==result["n"]==840000 and len(seen)==result["count"]==540,"Replay coverage")
    require(result["different"]==[] and digest.hexdigest()==result["digest"],"GPU replay changed")
    return dict(records=len(seen),predictions=size,digest=digest.hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=ROOT/"raw/t100")
    p.add_argument("--report",type=Path,default=ROOT/"report-rtx")
    p.add_argument("--costs",type=Path,default=ROOT/"report-test/cost.csv")
    args=p.parse_args()
    print(json.dumps(verify(args.raw,args.report,args.costs),indent=2))
