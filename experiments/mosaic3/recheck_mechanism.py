"""Recompute Mosaic III mechanism summaries from archived data, without retraining or overwriting them."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

import cpu_consistency
import cpu_extra_ledger
import damage
import depth_confirm
import route_order


HERE = Path(__file__).resolve().parent
FREEZE = "ec5a3f02d6bbf3097eaef9bbaa8c024947e6660e"


def same(path,obj):
    saved = json.loads(path.read_text(encoding="utf8"))
    if saved!=json.loads(json.dumps(obj,allow_nan=False)):
        raise ValueError(f"summary changed: {path}")
    print("matched",path,flush=True)


def call(script,*args):
    return subprocess.check_output([sys.executable,HERE/script,*args],text=True)


def small(docs):
    same(docs/"cpu-extra-ledger.json",cpu_extra_ledger.extra(docs))
    same(docs/"cpu-consistency.json",dict(source=cpu_consistency.compare_source(docs),
        validation=cpu_consistency.compare_validation(docs)))
    rows = list(damage.records(docs/"damage/raw.jsonl.gz"))
    assert len(rows)==1600
    same(docs/"damage/summary.json",damage.summarize(rows))
    folder = docs/"depth-confirm"
    r = depth_confirm.summarize(folder)
    assert r["freeze"]==FREEZE
    same(folder/"summary.json",r)
    same(folder/"types.json",json.loads(call("depth_types.py",folder)))
    ordered, = damage.records(docs/"route-order/scores.json.gz")
    same(docs/"route-order/summary.json",route_order.summarize(ordered))


def official(root,docs):
    folder = docs/"depth-confirm"
    for script,file in (("depth_replay.py","replay.json"),("depth_sensitivity.py","sensitivity.json")):
        same(folder/file,json.loads(call(script,root,folder,"--freeze",FREEZE)))
    with tempfile.TemporaryDirectory() as temp:
        note = call("depth_codec.py",root,folder,temp)
        assert "verified 90 four-task bundles" in note
        files = lambda p:{f.name:f.read_bytes() for f in p.glob("*.m3dp")}
        expected = files(folder/"packed")
        assert len(expected)==6 and files(Path(temp))==expected
        print("matched all six retained L3-series packets",flush=True)


def validation(root,lib,docs):
    import address_val_summary
    import polish_summary
    import residual_summary
    import signal_recovery
    import signal_summary
    import ternary_exact

    a = docs/"address-val"
    same(docs/"cpu-recovery/signal.json",signal_recovery.audit(root,lib,docs))
    same(a/"summary.json",address_val_summary.check(root,lib,a))
    ternary = ternary_exact.run(root,a)
    ternary["support"] = ternary_exact.run(root,a,True)
    same(a/"precision.json",ternary)
    same(docs/"signal-val/summary.json",signal_summary.run(root,lib,a,docs/"signal-val"))
    same(docs/"residual-val/summary.json",residual_summary.run(root,lib,docs,docs/"residual-val"))
    result = polish_summary.run(root,docs/"rate-val",docs/"polish")
    reference = json.loads((docs/"polish/summary.json").read_text())
    # Re-executing the audit changes only this duration.
    result.pop("evaluation_seconds")
    reference.pop("evaluation_seconds")
    assert result==reference
    print("matched route search decisions and scores",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic3"))
    p.add_argument("--root",help="external dataset cache")
    p.add_argument("--libraries",type=Path,help="extracted main/libraries")
    p.add_argument("--official",action="store_true",help="also replay frozen L3 from official test pixels")
    p.add_argument("--validation",action="store_true",help="also audit validation heads and route updates")
    args = p.parse_args()
    if not __debug__:
        p.error("assertions must be enabled")
    if (args.official or args.validation) and not args.root:
        p.error("--root required for image checks")
    if args.validation and not args.libraries:
        p.error("--libraries required for validation checks")
    torch.set_num_threads(1)
    small(args.docs)
    if args.official:
        official(args.root,args.docs)
    if args.validation:
        validation(args.root,args.libraries,args.docs)
