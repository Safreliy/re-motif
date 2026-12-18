"""Matched long-run dev contrasts for the LR ablations, including 420 s interpolation."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
if __package__:
    from .check_lr_a import inspect
else:
    from check_lr_a import inspect


def samples(path):
    (args, files, docs), means = inspect(path)
    assert not args.pop("probe", False)
    assert not args.pop("probe_a", False)
    assert not args.pop("graph", False)
    assert args["steps"] == 8192
    cfg = json.loads((path/"args.json").read_text(encoding="utf8"))
    lr = cfg["lr"]
    peak = cfg.get("ffn_lr") or lr
    times = [json.loads(l) for l in (path/"metrics.jsonl").read_text().splitlines()]
    elapsed = {r["step"]:r["seconds"] for r in times if r["step"] in means}
    i = max(s for s,t in elapsed.items() if t <= 420)
    j = min(s for s,t in elapsed.items() if t > 420)
    alpha = (420-elapsed[i])/(elapsed[j]-elapsed[i])

    def totals(step):
        if step == 8192:
            dev = json.loads((path/"result.json").read_text(encoding="utf8"))["dev"]
        else:
            dev = json.loads((path/f"dev_{step}.json").read_text(encoding="utf8"))
        return np.array([row["nll_sum"] for row in dev["docs"]])

    vectors = {8192:totals(8192), "420s":(1-alpha)*totals(i)+alpha*totals(j)}
    counts = np.array([v for _,v in docs])
    for k,x in vectors.items():
        assert abs(x.sum()/counts.sum()-means[k]) < 1e-10
    return (args,files,docs), (lr,peak), vectors


def contrasts(root, arch):
    high = arch+"05"
    low = "long"+arch+"p025"
    group = "long"+arch+"r05f025"
    runs = {}
    common = []
    for name, rates in [(high,(.0005,.0005)), (low,(.00025,.00025)), (group,(.0005,.00025))]:
        sig, observed, runs[name] = samples(root/name)
        common.append(sig)
        assert common[-1] == common[0] and rates == observed
    counts = np.array([n for _,n in sig[2]])
    ids = np.random.default_rng(180701).integers(len(counts),size=(10000,len(counts)))
    for a,b in [(low,high), (group,high), (group,low)]:
        for k in (8192,"420s"):
            delta = runs[a][k]-runs[b][k]
            means = delta[ids].sum(1)/counts[ids].sum(1)
            left,right = 100*np.expm1(np.quantile(means,[.025,.975]))
            yield dict(candidate=a,reference=b,at=k,ppl_change_pct=100*np.expm1(delta.sum()/counts.sum()),
                       dev_ci_low_pct=left,dev_ci_high_pct=right)


if __name__ == "__main__":
    data = [r for arch in "mn" for r in contrasts(Path(sys.argv[1]),arch)]
    with Path(sys.argv[2]).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)
