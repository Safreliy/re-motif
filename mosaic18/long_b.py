"""Dev trajectory for a paired 8192-step gate ablation."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np


def trajectory(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf8"))
    args = read("args.json")
    r = read("result.json")
    if args["steps"] != 8192 or args["seconds"] or r["step"] != 8192:
        raise ValueError("Expected complete 8192-step run")
    pair = {k: args.get(k) for k in ("steps", "seed", "batch", "context", "lr", "ffn_lr",
                                      "eval_every", "graph", "deterministic")}
    pair.update({k: r.get(k) for k in ("files", "tokens", "stream_sha256", "init_rest_sha256")})
    times = {v["step"]: v["seconds"] for v in map(json.loads, (folder/"metrics.jsonl").read_text().splitlines())}
    times[8192] = r["seconds"]
    points = {}
    for step in range(args["eval_every"], 8193, args["eval_every"]):
        docs = (r["dev"] if step == 8192 else read(f"dev_{step}.json"))["docs"]
        ids = [(d["doc_id"], d["tokens"]) for d in docs]
        if pair.setdefault("docs", ids) != ids:
            raise ValueError("Document mismatch")
        points[step] = times[step], np.array([d["nll_sum"] for d in docs])
    return r["variant"], pair, points


def at420(points):
    lo = max(i for i, (t, _) in points.items() if t <= 420)
    hi = min(i for i, (t, _) in points.items() if t >= 420)
    a, x = points[lo]
    b, y = points[hi]
    return f"{lo}-{hi}", x if lo == hi else x+(y-x)*((420-a)/(b-a))


def ablate(base, gate):
    name, pair, left = trajectory(base)
    other, check, right = trajectory(gate)
    if other != name+"_gate" or pair != check:
        raise ValueError(f"Unpaired runs {base} {gate}")
    sizes = np.array([n for _, n in pair["docs"]])
    idx = np.random.default_rng(180704).integers(len(sizes), size=(10000, len(sizes)))

    def row(budget, a, b, x, y):
        d = y-x
        draws = d[idx].sum(axis=1)/sizes[idx].sum(axis=1)
        low, high = np.percentile(100*np.expm1(draws), [2.5, 97.5])
        return dict(base=base.name, gate=gate.name, budget=budget, base_steps=a, gate_steps=b,
                    base_ppl=np.exp(x.sum()/sizes.sum()), gate_ppl=np.exp(y.sum()/sizes.sum()),
                    pct=100*np.expm1(d.sum()/sizes.sum()), low=low, high=high)

    for i in left:
        yield row("steps", i, i, left[i][1], right[i][1])
    a, x = at420(left)
    b, y = at420(right)
    yield row("420s_interpolated", a, b, x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("gate", type=Path)
    rows = list(ablate(**vars(parser.parse_args())))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
