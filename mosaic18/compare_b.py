"""Compare paired 2048-step dev pilots. First run is the reference."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np


def load(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))
    args = read("args.json")
    end = read("result.json")
    mid = read("dev_1024.json")
    t1 = next(v["seconds"] for v in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines())
              if v["step"] == 1024)
    if end["step"] != 2048 or args["steps"] != 2048 or args["seconds"]:
        raise ValueError(f"{folder}: expected a 2048-step pilot")
    pair = {k: end[k] for k in ("files", "tokens", "seed", "init_rest_sha256", "stream_sha256")}
    pair.update({k: args[k] for k in ("lr", "ffn_lr", "batch", "context", "graph", "eval_every")})
    pair["docs"] = [(d["doc_id"], d["tokens"]) for d in mid["docs"]]
    if pair["docs"] != [(d["doc_id"], d["tokens"]) for d in end["dev"]["docs"]]:
        raise ValueError(f"{folder}: dev documents changed")
    nll = np.array([[d["nll_sum"] for d in point["docs"]] for point in (mid, end["dev"])])
    return pair, nll, t1, end


def compare(folders):
    runs = list(map(load, folders))
    pair = runs[0][0]
    n = np.array([size for _, size in pair["docs"]])
    t = min(r["seconds"] for _, _, _, r in runs)
    idx = np.random.default_rng(180704).integers(len(n), size=(10000, len(n)))
    for folder, (spec, y, start, r) in zip(folders, runs):
        if pair != spec or not start <= t <= r["seconds"]:
            raise ValueError(f"{folder}: mismatched pilot or no time overlap")
        alpha = (t-start)/(r["seconds"]-start)
        at_t = (1-alpha)*y[0] + alpha*y[1]
        if folder == folders[0]:
            base = at_t
        draws = (at_t-base)[idx].sum(axis=1)/n[idx].sum(axis=1)
        lo, hi = np.percentile(100*np.expm1(draws), [2.5, 97.5])
        yield dict(run=folder.name, variant=r["variant"], params=r["params"],
                   ppl1024=math.exp(y[0].sum()/n.sum()), ppl2048=math.exp(y[1].sum()/n.sum()),
                   train_s=r["seconds"], common_s=t, interpolated=alpha < 1,
                   ppl_common=math.exp(at_t.sum()/n.sum()),
                   common_pct=100*math.expm1((at_t-base).sum()/n.sum()),
                   dev_low_pct=lo, dev_high_pct=hi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    rows = list(compare(parser.parse_args().folders))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
