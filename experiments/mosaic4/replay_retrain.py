"""Rebuild one omitted CNN from a verified raw record in the original environment.

Example: python experiments/mosaic4/replay_retrain.py cnn c12 100 1 0 --plan new.plan
The generated plan is submitted to trainer.py in the CUDA working directory.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def make_plan(args):
    keys=("method","task","k","seed","support")
    values=(args.method,args.task,args.k,args.seed,args.support)
    with (args.docs/"report-test/manifest.csv").open() as handle:
        found=[row for row in csv.DictReader(handle) if tuple(row[k] for k in keys)==tuple(map(str,values))]
    if len(found)!=1:
        raise ValueError("Choose an existing confirmed CNN episode")
    row=found[0]
    raw=(args.docs/"raw"/row["raw_file"]).read_text(encoding="utf-8").splitlines()
    record=json.loads(raw[int(row["raw_line"])-1])
    if tuple(record[k] for k in keys)!=values or sha256(bytes(record["pred"])).hexdigest()!=row["official_pred_sha256"]:
        raise ValueError("Manifest and reference disagree")
    job={k:record[k] for k in keys}
    plan=dict(manifest=sha256((args.docs/"manifest.json").read_bytes()).hexdigest(),
              test_sha256=sha256((args.docs/"test.json").read_bytes()).hexdigest(),
              freeze_commit="805de88",jobs=[job])
    with args.plan.open("x",encoding="utf-8") as target:
        json.dump(plan,target,sort_keys=True)
    return row["official_pred_sha256"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=["cnn","cnn_aug"])
    p.add_argument("task")
    p.add_argument("k",type=int)
    p.add_argument("seed",type=int)
    p.add_argument("support",type=int)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic4"))
    p.add_argument("--plan",type=Path,required=True)
    args=p.parse_args()
    print("Reference prediction SHA-256",make_plan(args))
