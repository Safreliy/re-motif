"""A single frozen evaluation campaign. Restart skips all committed results."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from data import sha
from freeze import fingerprint, path_for
from train import Config, Model, evaluate, read


def verify_split(sealed,plan):
    path=sealed/"manifest.json"
    if sha(path)!=plan["manifest_sha256"]:
        raise ValueError("manifest changed")
    manifest=read(path)
    if manifest["data_sha256"]!=plan["data_sha256"]:
        raise ValueError("wrong training corpus")
    for name in ("sealed.bin","sealed.idx"):
        if sha(sealed/name)!=manifest["files"][name]:
            raise ValueError(name)
    offsets=np.fromfile(sealed/"sealed.idx","<i8")
    lengths=[r["n_tokens"] for r in manifest["docs"]]
    if (offsets[0]!=0 or offsets[-1]*2!=(sealed/"sealed.bin").stat().st_size or
            (np.diff(offsets)-1).tolist()!=lengths or sum(lengths)!=manifest["n_tokens"]):
        raise ValueError("sealed split lengths mismatch")
    return lengths


def evaluate_run(path,entry,plan,sealed):
    state=torch.load(path,map_location="cpu",weights_only=True)
    cfg=state["config"]
    if (fingerprint(cfg)!=entry["config_sha256"] or cfg!=entry["config"] or
            state["data_sha256"]!=plan["data_sha256"] or state["step"]!=entry["step"]):
        raise ValueError(entry["name"])
    device=cfg.get("device","cuda")
    amp=cfg.get("bf16",device.startswith("cuda"))
    mc=Config(**dict(cfg["model"],seed=cfg["seed"]))
    model=Model(mc)
    model.load_state_dict(state["model"],strict=True)
    model.to(device)
    return evaluate(model,sealed,"sealed",cfg["batch"],cfg.get("seq",mc.seq),device,amp)


def reveal(root,sealed,freeze,digest):
    if sha(freeze)!=digest:
        raise ValueError("freeze hash mismatch")
    plan=read(freeze)
    lengths=verify_split(sealed,plan)
    for entry in plan["runs"]:
        if sha(path_for(root,entry["name"])/"last.pt")!=entry["checkpoint_sha256"]:
            raise ValueError(entry["name"]+" checkpoint changed")
    lock=sealed/"campaign.sha256"
    if not lock.exists():
        with lock.open("x",encoding="ascii") as f:
            f.write(digest)
    if lock.read_text(encoding="ascii")!=digest:
        raise ValueError("different campaign already started")
    for entry in plan["runs"]:
        run=path_for(root,entry["name"])
        result=run/"sealed.jsonl"
        if result.exists():
            prior=read(result)
            if prior["freeze_sha256"]!=digest or prior["name"]!=entry["name"]:
                raise ValueError("conflicting result")
            continue
        start=time.perf_counter()
        scores=evaluate_run(run/"last.pt",entry,plan,sealed)
        if [r["n_tokens"] for r in scores["docs"]]!=lengths:
            raise ValueError("wrong target counts")
        row=dict(event="sealed",freeze_sha256=digest,manifest_sha256=plan["manifest_sha256"],
                 utc_epoch=time.time(),eval_s=time.perf_counter()-start,**entry,**scores)
        tmp=result.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write((json.dumps(row,allow_nan=False)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(result)
        print(entry["name"],sha(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("root","sealed","freeze"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--sha",required=True)
    a=p.parse_args()
    reveal(a.root,a.sealed,a.freeze,a.sha)
