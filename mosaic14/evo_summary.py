"""Validate D journals and emit one compact JSON record per completed run."""
import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import mean


def check(ok, desc):
    if not ok:
        raise ValueError(desc)


def summarize(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]
    check(rows[0]["event"] == "start" and rows[-1]["event"] == "end", "incomplete run")
    cfg = rows[0]["config"]
    seed, rule = cfg["seed"], cfg["evolution"]["rule"]
    data = [row for row in rows if row["event"] == "evolution"]
    check([r["step"] for r in data] == [cfg["steps"]//4, cfg["steps"]//2, cfg["steps"]],
          "unexpected fork schedule")
    events = [r["events"][0] for r in data]
    routes = sum(rows[0]["routes"], [])
    summaries, edges = [], []
    n = events[0]["batch_tokens"]
    check(events[0]["train_offset"] > rows[-1]["tokens"], "main/probe token overlap")
    for j, ev in enumerate(events):
        check(ev["train_offset"] == events[0]["train_offset"] + j*4*(n+1), "offset")
        check(ev["batch_tokens"] == n and ev["seconds"] > 0, "accounting")
        if j == 2:
            break
        probes = ev["probes"]
        sites = [(p["parent"], p["site"]) for p in probes]
        expected = sorted((a,i) for i,a in enumerate(routes) if routes.count(a)==3)
        if rule == "unchanged" and j:
            expected = expected[3:]
        check(expected == sites and len(sites) == 24-3*j, "candidate set")
        check(ev["adapt_tokens"] == 3*ev["score_tokens"] == 3*n*(1+len(probes)), "tokens")
        delta = [p["nll"] - ev["baseline"] for p in probes]
        check(all(math.isfinite(x) and x == p["delta_nll"] for p,x in zip(probes,delta)), "NLL")
        choices = dict(loss=delta.index(min(delta)),
                       random=Random(seed*100+j).randrange(len(delta)),
                       gradient=sites.index((ev["gradient"]["parent"],ev["gradient"]["site"])))
        s = choices.get(rule)
        check(choices == ev["choices"] and s == ev["selected"], "selection")
        if s is not None:
            a, i = sites[s]
            routes[i] = max(routes)+1
            edges.append(dict(parent=a, child=routes[i], site=i, step=data[j]["step"]))
        check(edges == ev["lineage"] and routes == sum(data[j]["routes"], []), "lineage")
        check(ev["active"] == len(set(routes)), "address count")
        extra = {}
        if cfg["evolution"].get("causal"):
            c = ev["causal"]
            m = c["batch_tokens"]
            check(c["train_offset"] > rows[-1]["tokens"] and
                  c["train_offset"] + 72*(2-j)*(m+1) == events[0]["train_offset"],
                  "causal offset")
            check(c["adapt_tokens"] == 320*m and c["score_tokens"] == 64*m, "causal tokens")
            trials = c["trials"]
            check([r["rule"] for r in trials] ==
                  ["unchanged","loss","gradient","random","repeat_unchanged"], "causal rules")
            ref = mean(trials[0]["nll"])
            effects = {}
            for trial in trials:
                name = trial["rule"]
                check(trial["selected"] == choices.get(name) and len(trial["nll"]) == 8,
                      "causal selection")
                v = mean(trial["nll"])
                effects[name] = dict(delta_vs_unchanged=v-ref)
                if name in choices:
                    check(len(trial["pruned_nll"]) == 8, "prune scores")
                    effects[name]["prune_delta"] = mean(trial["pruned_nll"])-v
            extra["causal"] = effects
        summaries.append(dict(**extra, delta_by_rule={k:delta[i] for k,i in choices.items()},
                              mean_delta=mean(delta), improving=sum(x<0 for x in delta)))
    final = events[-1]
    check(final["op"] == "intervene" and len(edges)==len(final["nll"]), "interventions")
    check(final["score_tokens"] == n*(1+3*len(edges)), "score budget")
    check(routes == sum(rows[-1]["routes"], []), "intervention leaked")
    effects = []
    for edge, row in zip(edges, final["nll"]):
        check(all(row[k]==v for k,v in edge.items()), "ancestry")
        effects.append(dict(**edge, **{k:row[k]-final["baseline"] for k in ("prune","merge","swap")}))
    dev = [r for r in rows if r["event"]=="dev"][-1]
    check(dev["step"] == cfg["steps"], "dev step")
    ppl = math.exp(dev["nll_sum"]/dev["n_tokens"])
    check(math.isclose(ppl,dev["ppl"]), "dev PPL")
    return dict(seed=seed, lr=cfg["lr"], steps=cfg["steps"], rule=rule, dev_ppl=ppl,
                main_tokens=rows[-1]["tokens"], params=rows[0]["params"],
                train_s=rows[-1]["train_s"], probe_s=sum(e["seconds"] for e in events),
                adapt_tokens=sum(e.get("adapt_tokens",0)+e.get("causal",{}).get("adapt_tokens",0) for e in events),
                score_tokens=sum(e["score_tokens"]+e.get("causal",{}).get("score_tokens",0) for e in events),
                forks=summaries, intervention_delta=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", nargs="+", type=Path)
    for path in parser.parse_args().journals:
        print(json.dumps(dict(path=str(path), **summarize(path)), allow_nan=False))
