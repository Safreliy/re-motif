"""Re-run real models from a fresh temporary extraction. Requires the CIFAR archives."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import data
import export
import replay


def run(args):
    tasks=json.loads((args.docs/"manifest.json").read_text())["tasks"]
    test=json.loads((args.docs/"test.json").read_text())
    with (args.archive/"manifest.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if args.shard:
        i,n=args.shard
        assert args.all and 0<=i<n
        rows=rows[i::n]
    if args.method:
        rows=[r for r in rows if r["method"] in args.method]
    chosen=[r for r in rows if r["status"]=="archived" and
            (args.all or (r["seed"]==r["support"]=="0" and r["k"]=="100" and r["task"] in ("c12","c10all")))]
    if not chosen:
        raise ValueError("No models selected")
    if not args.all and {r["method"] for r in rows}!={r["method"] for r in chosen}:
        raise ValueError("Family coverage incomplete")
    if any(r["method"].startswith("cnn") for r in chosen):
        import torch
        torch.set_num_threads(2)
    raw={}
    for name in {r["raw_file"] for r in chosen}:
        raw[name]=[json.loads(line) for line in (args.raw/name).open()]
    arrays={}
    verified=[]
    with TemporaryDirectory(prefix="mosaic4-") as directory:
        folder=Path(directory)/"models"
        folder.mkdir()
        with ZipFile(args.archive/"models.zip") as z:
            for r in chosen:
                for kind in ("shared","task"):
                    key=r[kind+"_path"]
                    if not key:
                        continue
                    name=Path(key).name
                    path=folder/name
                    if not path.exists():
                        content=z.read(key)
                        if name!=export.sha(content)+".nm4" or len(content)!=int(r[kind+"_bytes"]):
                            raise ValueError(f"Bad archived entry {key}")
                        path.write_bytes(content)
        for r in chosen:
            model=export.load(folder/Path(r["task_path"]).name)
            spec=tasks[r["task"]]
            ds=spec["dataset"]
            if model["classes"]!=spec["classes"]:
                raise ValueError("Class mismatch")
            if ds not in arrays:
                arrays[ds]=data.read(getattr(args,ds),ds)[0]["test"]
            indices=np.concatenate(test[r["task"]])
            pred=replay.infer(model,arrays[ds][indices])[1].argmax(1).astype("u1")
            digest=export.sha(pred.tobytes())
            record=raw[r["raw_file"]][int(r["raw_line"])-1]
            ref=bytes(record["pred"])
            if export.sha(ref)!=r["official_pred_sha256"] or record["sha256"]!=r["checkpoint_sha256"]:
                raise ValueError("Reference changed")
            count=int((pred!=np.frombuffer(ref,dtype="u1")).sum())
            if digest!=r["predictions_sha256"] or count!=int(r["disagree"]):
                raise ValueError(f"CPU replay changed {r['task_sha']} ({count} differences)")
            verified.append(dict(method=r["method"],task=r["task"],k=int(r["k"]),
                  seed=int(r["seed"]),support=int(r["support"]),n=len(pred),disagree=count,sha256=digest))
    return dict(n=sum(r["n"] for r in verified),runs=len(verified),
                families=len({r["method"] for r in verified}),verified=verified)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic4"))
    p.add_argument("--archive",type=Path,default=Path("docs/mosaic4/report-test"))
    p.add_argument("--raw",type=Path,default=Path("docs/mosaic4/raw"))
    p.add_argument("--method",nargs="+")
    p.add_argument("--shard",nargs=2,type=int,help="Select rows I::N of the manifest with --all")
    p.add_argument("--all",action="store_true",help="Every archived combination")
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    p.add_argument("--c10",type=Path,default=Path("/tmp/mosaic4_rgb/cifar-10-binary.tar.gz"))
    print(json.dumps(run(p.parse_args()),indent=2))
