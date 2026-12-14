"""Frozen primary series, NM4 replay with the same CUDA batch layout. No fitting."""
from pathlib import Path
from hashlib import sha256
import csv
import time
from zipfile import ZipFile

import torch
import codec
import graph


@torch.no_grad()
def replay(bank,manifest,take):
    root=Path(__file__).resolve().parent
    plans=root/"t100-check.csv"
    bundle=root/"t100-models.zip"
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Requires FP32 without TF32")
    start=time.perf_counter()
    count=0
    total=0
    mismatched=[]
    digest=sha256()
    with plans.open(newline="") as src, ZipFile(bundle) as archive:
        def load(key):
            raw=archive.read("models/"+key+".nm4")
            if sha256(raw).hexdigest()!=key:
                raise ValueError("Bad file hash")
            return codec.unpack(raw)
        for row in csv.DictReader(src):
            spec=manifest[row["task"]]
            x,_=take(bank,spec,spec["test"],"test")
            shared=load(row["shared_sha"])
            task=load(row["task_sha"])
            if task["library"].hex()!=row["shared_sha"] or task["classes"]!=spec["classes"]:
                raise ValueError("Mismatched task metadata")
            program=graph.Program(shared["lib"],[task["map"]]).to(x.device)
            w,h=shared["w"].to(x.device),task["head"].to(x.device)
            pred=torch.cat([graph.predict(program(b,w)[0],h).argmax(1) for b in x.split(512)])
            raw=bytes(pred.cpu().tolist())
            found=sha256(raw).hexdigest()
            digest.update(raw)
            if found!=row["pred_sha"]:
                mismatched.append(dict(task_sha=row["task_sha"],pred_sha=found))
            count+=1
            total+=len(raw)
    if (count,total)!=(540,840000):
        raise ValueError((count,total))
    return dict(seconds=time.perf_counter()-start,count=count,n=total,
                digest=digest.hexdigest(),different=mismatched,torch=str(torch.__version__),
                plans=sha256(plans.read_bytes()).hexdigest(),archive=sha256(bundle.read_bytes()).hexdigest())
