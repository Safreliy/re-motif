"""Paired bootstrap for q1 alternatives at L01."""
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import sys


def main(path):
    data = json.loads(path.read_bytes())
    print(hashlib.sha256(path.read_bytes()).hexdigest(),data["train_unique"])
    rows = data["dev"]
    assert len(rows)==len(set(row["doc"] for row in rows))==17
    assert not set(r["doc"] for r in rows).intersection(r["doc"] for r in data["calibration"])
    order = sorted(range(16),key=lambda h:mean(
        r["metrics"][f"h{h}"]["out"] for r in data["calibration"]))
    assert order == data["order"]
    print(order)
    rng = random.Random(1919)
    boot = [rng.choices(range(len(rows)),k=len(rows)) for _ in range(5000)]
    with Path("heads.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["mode","table_bytes","ple_rel","out_rel","overlap","unchanged",
                    "out_delta_q1","lo95","hi95","out_delta_mixed1","lo95_m1","hi95_m1"])
        for mode,n in data["bytes"].items():
            metrics = [mean(r["metrics"][mode][k] for r in rows)
                       for k in ("ple","out","overlap","unchanged")]
            for ref in ("q1","mixed1"):
                d = [r["metrics"][mode]["out"]-r["metrics"][ref]["out"] for r in rows]
                samples = sorted(sum(d[i] for i in sample)/len(rows) for sample in boot)
                metrics.extend([mean(d),samples[124],samples[4874]])
            w.writerow([mode,n,*metrics])


if __name__=="__main__":
    main(Path(sys.argv[1]))
