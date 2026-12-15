"""Replay a saved training configuration and compare development results.

All stored paths are relative to the original run root. Overrides are useful
for a fresh local installation. No model download, test reads, or test tuning.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from .__main__ import main, parse, save_json, sha


def digest(spec):
    """Compare tensor values, independently of torch.save storage identifiers."""
    h = hashlib.sha256()

    def put(value):
        if isinstance(value,dict):
            for k in sorted(value,key=str):
                h.update(json.dumps(k).encode()+b"=")
                put(value[k])
            h.update(b";")
        elif torch.is_tensor(value):
            x = value.detach().cpu().contiguous()
            h.update(str((x.dtype,tuple(x.shape))).encode())
            h.update(x.numpy().tobytes())
        else:
            h.update(json.dumps(value,sort_keys=True).encode())
    put(spec)
    return h.hexdigest()


def replay(args):
    ref = json.loads(args.summary.read_text(encoding="utf-8"))
    cfg = ref["args"].copy()
    cfg["out"] = str(args.out)
    if args.out.resolve() in {args.summary.parent.resolve(),Path(ref["args"]["out"]).resolve()}:
        raise ValueError("replay needs a different output directory")
    for name in ("model","cache","data","methods","seeds"):
        if getattr(args,name):
            cfg[name] = getattr(args,name)
    if set(cfg["methods"].split(",")) - set(ref["args"]["methods"].split(",")):
        raise ValueError("method missing in reference")
    if set(cfg["seeds"].split(",")) - set(ref["args"]["seeds"].split(",")):
        raise ValueError("seed missing in reference")
    cmd = []
    for k,v in cfg.items():
        if v is not None and v is not False:
            cmd.append("--"+k)
            if v is not True:
                cmd.append(str(v))
    main(parse(cmd))
    run = json.loads((args.out/"summary.json").read_text(encoding="utf-8"))
    checks = {}
    for key,new in run["runs"].items():
        old = ref["runs"][key]
        rec = dict(dev_identical=old["dev"]==new["dev"],
                   delta={k:new["dev"][k]-old["dev"][k] for k in ("ndcg10","recall50")})
        ref_path = args.summary.parent/(key+".pt")
        new_path = args.out/(key+".pt")
        rec["value_sha256"] = digest(torch.load(new_path,weights_only=True,map_location="cpu"))
        if ref_path.exists():
            if sha(ref_path) != old["map_sha256"]:
                raise ValueError("reference map changed: "+key)
            original = torch.load(ref_path,weights_only=True,map_location="cpu")
            rec["map_identical"] = rec["value_sha256"] == digest(original)
        ref_rank = args.summary.parent/(key+".dev.jsonl")
        if ref_rank.exists():
            # Normalize Windows line endings without weakening score equality.
            new_rank = args.out/(key+".dev.jsonl")
            rec["ranks_identical"] = (ref_rank.read_text(encoding="utf-8") ==
                                      new_rank.read_text(encoding="utf-8"))
        checks[key] = rec
    before = {Path(k.replace("\\","/")).name:v for k,v in ref["sha256"].items()}
    after = {Path(k.replace("\\","/")).name:v for k,v in run["sha256"].items()}
    info = dict(reference_sha256=sha(args.summary), inputs_identical=before==after,
                same_revision=ref["revision"]==run["revision"], checks=checks)
    save_json(args.out/"replay.json",info)
    print(json.dumps(info,indent=2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    p.add_argument("--out",type=Path,required=True)
    for fld in ("model","cache","data","methods","seeds"):
        p.add_argument("--"+fld)
    replay(p.parse_args())
