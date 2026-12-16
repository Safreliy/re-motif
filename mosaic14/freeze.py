"""Record the final checkpoint set without reading any held-out scores."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from data import sha
from train import read


def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def path_for(root, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", name) or name.endswith("."):
        raise ValueError(name)
    return root/name


def record(root, name, digest):
    run = path_for(root,name)
    checkpoint = run/"last.pt"
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    cfg = state["config"]
    if state["data_sha256"] != digest:
        raise ValueError(f"{name} data mismatch")
    step = state["step"]
    if cfg.get("wall_s"):
        if state["train_s"] < cfg["wall_s"]:
            raise ValueError(f"{name} incomplete wall budget")
    elif step != cfg["steps"]:
        raise ValueError(f"{name} incomplete step budget")
    rows = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    if (rows[-1]["event"] != "end" or rows[-1]["step"] != step or
            rows[0]["config"] != cfg or rows[0]["data_sha256"] != digest or
            rows[-1]["train_s"] != state["train_s"]):
        raise ValueError(f"{name} inconsistent journal")
    return dict(name=name,seed=cfg["seed"],config=cfg,config_sha256=fingerprint(cfg),
                checkpoint_sha256=sha(checkpoint),step=step,tokens=rows[-1]["tokens"],
                train_s=state["train_s"])


def freeze(root, names, sealed, out):
    if not isinstance(names,list) or not names or len(set(x.casefold() for x in names)) != len(names):
        raise ValueError("expected a nonempty list of distinct run ids")
    path = sealed/"manifest.json"
    manifest = read(path)
    if manifest.get("version") != 2:
        raise ValueError("require title-filtered manifest v2")
    entries = [record(root,name,manifest["data_sha256"]) for name in names]
    plan = dict(manifest_sha256=sha(path),data_sha256=manifest["data_sha256"],runs=entries)
    with out.open("xb") as f:
        f.write(json.dumps(plan,indent=2,allow_nan=False).encode())
    return sha(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for field in ("root","list","sealed","out"):
        p.add_argument("--"+field,type=Path,required=True)
    a=p.parse_args()
    print(freeze(a.root,read(a.list),a.sealed,a.out))
