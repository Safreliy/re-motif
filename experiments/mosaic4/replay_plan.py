"""Make a label-free RTX replay plan from t100 and compressed models."""
import csv
import json
from pathlib import Path
from hashlib import sha256
import argparse


def plan(src,ledger,dest):
    raw={r["sha256"]:bytes(r["pred"]) for r in map(json.loads,ledger.open())}
    digest=sha256()
    with dest.open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["task","shared_sha","task_sha","pred_sha"])
        for row in map(json.loads,src.open()):
            if row["method"] not in ("free_grow","free_static","dag_grow","dag_static") or row["k"]!=100:
                continue
            pred=raw[row["checkpoint_sha256"]]
            digest.update(pred)
            writer.writerow([row["task"],row["shared_sha"],row["task_sha"],sha256(pred).hexdigest()])
    print(digest.hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path)
    p.add_argument("ledger",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    plan(args.replay,args.ledger,args.out)
