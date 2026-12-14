"""Independent stdlib check for staged za1/za2 before queueing (plan 5c124cc)."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def verify(rows, plans):
    modes = ("dag", "spatial")
    arms = ("fold_static", "fold_grow")
    grid = set(product(modes,(20,100),arms,range(5),range(3),[f"c{i:02d}" for i in range(10)]))
    times = defaultdict(list)
    for row in rows:
        key = tuple(row[x] for x in ("mode","k","method","seed","support","task"))
        require(key in grid, f"Unexpected or duplicate row {key}")
        grid.remove(key)
        mode,k,arm,s,r,t = key
        require(row["split"]=="source_fold" and row["block"]==int(t[1:])//2, "Fold")
        require(row["plan_sha"]=="10a8b0a4b9b903611171f795f8f57410747a434e5735b7f7c3e0118a6790398c", "Plan")
        run, = row["repeats"]
        first = (int(t[1:])+s+r)%2 == 0
        require(run["repeat"]==0 and run["first"] == (first == (arm=="fold_grow")), "Order")
        require(run["limit_s"] is None and run["accepted"]==32 and run["overrun_s"]==0, "Calibration")
        require("hits" not in run and "pred" not in run and "refit_s" not in run, "Query data")
        scores = run["correct"]
        require(len(scores)==32 and 0<=min(scores)<=max(scores)<=k
                and run["winner"]==scores.index(max(scores)), "Winner")
        packets = run["pack_s"]
        require(len(packets)==4 and 0 < packets[0] < packets[1] < packets[2] < packets[3] == run["fit_s"]
                and math.isfinite(packets[3]), "Packet times")
        times[mode,k,arm].append(packets[3])
    require(not grid, f"Missing {len(grid)} rows")
    limits = {mode:{} for mode in modes}
    for mode,k in product(modes,(20,100)):
        medians = []
        for arm in arms:
            values = sorted(times[mode,k,arm])
            require(len(values)==150,"Branch count")
            medians.append((values[74]+values[75])/2)
        limits[mode][str(k)] = min(medians)
    for root in ("za1","za2"):
        require(plans[root]["prefix"]==dict(root=root,limits=limits), f"Invalid limits {root}")
    return limits


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    plans = {n:read(args.dest/(n+".ready")) for n in ("za1","za2")}
    rows = (read(f) for f in sorted((args.raw/"za0").glob("[0-9]*.json")))
    print(json.dumps(verify(rows,plans),sort_keys=True))
