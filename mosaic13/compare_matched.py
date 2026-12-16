"""Compare B to the conditional random control on dev, separately from ordinary random.

Usage: python compare_matched.py raw/runs
"""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .lineage import check
    from .match_b import canonical, targets, SEEDS
    from .pair_evolution import aggregate, compare, load, pair
else:
    from lineage import check
    from match_b import canonical, targets, SEEDS
    from pair_evolution import aggregate, compare, load, pair


def interpolate(rows, seconds):
    """Linear interpolation of per-document NLL sums at fixed token counts."""
    dev = [r for r in rows if r["event"] == "dev"]
    check(all(a["train_s"] < b["train_s"] for a,b in zip(dev,dev[1:])), "non-monotone times")
    check(dev[0]["train_s"] <= seconds <= dev[-1]["train_s"], "extrapolation")
    hi = next(i for i,r in enumerate(dev) if r["train_s"] >= seconds)
    if dev[hi]["train_s"] == seconds:
        return dev[hi]["docs"]
    a,b = dev[hi-1],dev[hi]
    w = (seconds-a["train_s"])/(b["train_s"]-a["train_s"])
    return [dict(x,nll_sum=(1-w)*x["nll_sum"]+w*y["nll_sum"]) for x,y in zip(a["docs"],b["docs"])]


def structure(rows, plan):
    """Check the precommitted trace and describe remaining differences."""
    s = plan["seed"]
    traces = [[r["events"][0] for r in run if r["event"] == "evolution"] for run in rows]
    check(len(traces[0]) == len(traces[1]) == len(plan["history"]) == 6, "incomplete trace")
    states = []
    for i,(a,b,expected) in enumerate(zip(*traces,plan["history"])):
        check([b[k] for k in ("src","dst","moved","after")] == expected, "incorrect random trace")
        check((a["step"],a["op"],a["active"]) == (b["step"],b["op"],b["active"]), "schedule")
        x,y = a["after"],b["after"]
        for ids in (x,y):
            check(tuple(4-len(set(ids[j:j+4])) for j in range(0,24,4)) == targets(s,i),
                  "mismatched duplicate calls")
        states.append(dict(step=a["step"], canonical_diff=canonical(x)!=canonical(y),
                           frequency_diff=sorted(Counter(x).values())!=sorted(Counter(y).values()),
                           moved_b=len(a["moved"]), moved_matched=len(b["moved"])))
    return dict(seed=s,states=states)


def audit(root):
    plan = json.loads(Path(__file__).with_name("matched_b.json").read_text())
    check([p["seed"] for p in plan] == SEEDS, "expected six ordered seeds")
    token_pairs, time_pairs, details = [], [], []
    for p in plan:
        s = p["seed"]
        b,m,a = [root/f"{name}_{s}" for name in ("evo","evo_matched","shared")]
        token_pairs.append(pair(b,m,a))
        heads,devs,rows = zip(*(load(path) for path in (b,m)))
        check(heads[0]["config"]["seed"] == s, "wrong seed")
        check(heads[1]["config"] == dict(heads[0]["config"], save=False, evolution=dict(
            random=True, operation_seed=p["operation_seed"])), "unregistered config")
        cutoff = min(d["train_s"] for d in devs)
        details.append(dict(**structure(rows,p), seconds=cutoff))
        time_pairs.append(dict(_docs=[interpolate(r,cutoff) for r in rows]))
    result = aggregate(token_pairs)
    fields = ("canonical_diff","frequency_diff","moved_b","moved_matched")
    totals = {k:sum(row[k] for item in details for row in item["states"]) for k in fields}
    return dict(seeds=SEEDS, b_over_matched_tokens=result["vs_random"],
                b_over_matched_time=compare(time_pairs,1), totals=totals, details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2, allow_nan=False))
