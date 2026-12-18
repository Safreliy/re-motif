"""Verify teacher count totals and trace training inputs through summary hashes."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys


def summarize(path, banks):
    by_layer = {}
    for row in json.loads(path.read_bytes()):
        counts = row["counts"]
        if len(counts)!=256 or min(counts)<0 or sum(counts)!=8*row["tokens"] or row["identity_max_abs"]!=0:
            raise ValueError((row["layer"], row["split"]))
        splits = by_layer.setdefault(row["layer"],{})
        if row["split"] in splits:
            raise ValueError("Repeated split")
        splits[row["split"]] = row
    for bank in banks:
        info = json.loads(bank.read_bytes())
        layer = info["args"]["layer"]
        if layer not in by_layer:
            raise ValueError("Bank layer mismatch")
        for split,row in by_layer[layer].items():
            if info["inputs"][split]["sha256"]!=row["sha256"]:
                raise ValueError(f"SHA mismatch {bank} {split}")
    for layer,splits in by_layer.items():
        dev = splits["dev"]["counts"]
        for split,row in splits.items():
            counts = row["counts"]
            yield dict(source=path.name,layer=layer,split=split,docs=row["docs"],tokens=row["tokens"],
                       routes=sum(counts),active=sum(x>0 for x in counts),median=statistics.median(counts),
                       maximum=max(counts),lt8=sum(x<8 for x in counts),
                       dev_unseen=sum(y for x,y in zip(counts,dev) if x==0),
                       dev_lt8=sum(y for x,y in zip(counts,dev) if x<8),
                       dev_total=sum(dev),rms=row["rms"],identity_max_abs=row["identity_max_abs"],
                       sha256=row["sha256"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher",type=Path)
    parser.add_argument("banks",type=Path,nargs="*")
    args = parser.parse_args()
    rows = list(summarize(args.teacher,args.banks))
    out = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
