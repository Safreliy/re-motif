"""D main runs, paired t intervals in NLL space. No test inputs."""
import json
import math
from pathlib import Path
from statistics import mean, stdev
from evo_summary import summarize, check

SEEDS = (101, 113, 127, 139, 151, 163)
RULES = ("loss", "gradient", "random", "unchanged")


def paired(deltas):
    check(len(deltas) == len(SEEDS), "pairs")
    m = mean(deltas)
    r = 2.5705818356*stdev(deltas)/math.sqrt(len(deltas))
    return dict(pct=[100*math.expm1(x) for x in (m, m-r, m+r)],
                wins=sum(x < 0 for x in deltas))


def main(root):
    nll = {}
    info = {}
    for name in (*RULES, "hier_both", "b_mixed"):
        nll[name] = []
        details = []
        for seed in SEEDS:
            tag = "evo_"+name if name in RULES else name
            file = root / f"{tag}_{seed}" / "metrics.jsonl"
            rows = list(map(json.loads, file.read_text(encoding="utf8").splitlines()))
            cfg = rows[0]["config"]
            check(cfg["seed"]==seed and cfg["lr"]==.0015 and rows[-1]["tokens"]==4096*8192,
                  str(file))
            dev = [r for r in rows if r["event"]=="dev" and r["step"]==4096]
            last, = dev
            docs = last["docs"]
            check(len(docs)==60 and sum(x["n_tokens"] for x in docs)==321863, "dev targets")
            val = math.fsum(x["nll_sum"] for x in docs)/321863
            check(math.isclose(math.exp(val),last["ppl"]), "dev NLL")
            nll[name].append(val)
            if name in RULES:
                s = summarize(file)
                check(s["rule"]==name and s["adapt_tokens"]==144384, "rule or budget")
                details.append(s)
        info[name] = dict(ppl=[math.exp(x) for x in nll[name]], geo_ppl=math.exp(mean(nll[name])))
        if details:
            effects = [v for s in details for v in s["intervention_delta"]]
            info[name].update(mean_probe=mean(s["probe_s"] for s in details),
                              mean_train=mean(s["train_s"] for s in details),
                              sites=[e["site"] for e in effects],
                              first_stage=sum(e["site"]%4<2 for e in effects),
                              last_two_layers=sum(e["site"]>=16 for e in effects),
                              positive={k:sum(e[k]>0 for e in effects) for k in ("prune","merge","swap")})
    contrasts = {f"{x}/{y}":paired([a-b for a,b in zip(nll[x],nll[y])])
                 for x in RULES for y in nll if x!=y}
    return dict(seeds=SEEDS, runs=info, contrasts=contrasts)


if __name__ == "__main__":
    import sys
    print(json.dumps(main(Path(sys.argv[1])), allow_nan=False, indent=2))
