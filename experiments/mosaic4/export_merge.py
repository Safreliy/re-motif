"""Join independent replay jobs, enforce cross-queue sharing and archive NM4 models."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def line_key(row):
    return (row["method"],row["task"],int(row["k"]),int(row["seed"]),int(row["support"]))


def join(folders, output, *, models="standard"):
    rows, files, shared = {}, {}, {}
    output.mkdir(parents=True, exist_ok=True)
    audit=Counter()
    by_method=defaultdict(Counter)
    for folder in sorted(folders):
        with (folder/"cost.csv").open(newline="") as f:
            costs = list(csv.DictReader(f))
        with (folder/"replay.jsonl").open() as f:
            for cost,line in zip(costs,f,strict=True):
                r=json.loads(line)
                key=line_key(r)
                if key in rows or any(str(r[k])!=v for k,v in cost.items()):
                    raise ValueError(f"Duplicate or inconsistent cost {key}")
                if r["disagree"]!=len(r["different"]):
                    raise ValueError(f"Mismatch log {key}")
                library=(r["method"],r["seed"])
                if shared.setdefault(library,r["shared_sha"])!=r["shared_sha"]:
                    raise ValueError(f"Shared state drift {key}")
                keep = models=="all" or (models=="standard" and
                       (r["method"] not in {"cnn","cnn_aug"} or r["seed"]==r["support"]==0))
                if keep:
                    for name,path in r["paths"].items():
                        if path!=r[name+"_sha"]+".nm4":
                            raise ValueError(f"File ID mismatch {key}")
                        if path not in files:
                            data=(folder/"models"/path).read_bytes()
                            if sha256(data).hexdigest()!=r[name+"_sha"] or len(data)!=r[name+"_bytes"]:
                                raise ValueError(f"File length or hash mismatch {key}")
                            files[path]=folder/"models"/path
                else:
                    r.pop("paths",None)
                cost["reference_correct"] = r["reference_correct"]
                rows[key]=(cost,r)
                for acc in (audit,by_method[r["method"]]):
                    acc.update(records=1,archived=int(keep),n=r["n"],disagree=r["disagree"],
                               cells_different=int(r["disagree"]>0))
    if not rows:
        raise ValueError("Nothing to merge")
    with (output/"cost.csv").open("w",newline="") as f, (output/"replay.jsonl").open("w") as log:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))[0]))
        writer.writeheader()
        for k in sorted(rows):
            cost,r=rows[k]
            writer.writerow(cost)
            log.write(json.dumps(r,separators=(",",":"))+"\n")
    if files:
        with ZipFile(output/"models.zip","w") as z:
            for name,path in sorted(files.items()):
                z.writestr(ZipInfo("models/"+name),path.read_bytes())
    result=dict(total=dict(audit),methods=dict(by_method),files=len(files),
                bytes=sum(p.stat().st_size for p in files.values()))
    (output/"summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("inputs",type=Path,nargs="+")
    p.add_argument("--models",choices=("standard","none","all"),default="standard")
    args=p.parse_args()
    print(join(args.inputs,args.output,models=args.models)["total"])
