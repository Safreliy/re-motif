"""Assemble only changed model streams, without training or prediction labels."""
from pathlib import Path
import argparse
import json
from zipfile import ZipFile, ZipInfo
from hashlib import sha256
from export_merge import line_key


def run(args):
    rows={}
    for file in args.ledger:
        if file.name=="t100.jsonl":
            continue
        for meta in map(json.loads,file.open()):
            rows[line_key(meta)]=meta
    tasks=[]
    seen=set()
    args.out.mkdir(exist_ok=True,parents=True)
    with ZipFile(args.out/"changed.zip","w") as z:
        for folder in args.jobs:
            if folder.name=="t100":
                continue
            for r in map(json.loads,(folder/"replay.jsonl").open()):
                if not r["disagree"]:
                    continue
                meta=rows[line_key(r)]
                for name in r["paths"].values():
                    if name in seen:
                        continue
                    buf=(folder/"models"/name).read_bytes()
                    if sha256(buf).hexdigest()+".nm4"!=name:
                        raise ValueError(name)
                    seen.add(name)
                    z.writestr(ZipInfo(name),buf)
                tasks.append(dict(method=r["method"],task=r["task"],paths=r["paths"],
                                  idx=r["different"],pred_sha=sha256(bytes(meta["pred"])).hexdigest()))
        z.writestr(ZipInfo("cases.json"),json.dumps(tasks,separators=(",",":")))
    print(len(tasks),sha256((args.out/"changed.zip").read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs",type=Path,nargs="+")
    p.add_argument("--ledger",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
