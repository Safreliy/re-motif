"""Independent dev-only checks of actual B pairs and frozen specialization probes."""
import argparse
import json
import math
import random as rng
from pathlib import Path
from statistics import geometric_mean, median, stdev

if __package__:
    from .lineage import check, summarize
else:
    from lineage import check, summarize


def nll(d):
    n = sum(x["n_tokens"] for x in d["docs"])
    total = math.fsum(x["nll_sum"] for x in d["docs"])
    check(n == d["n_tokens"] and math.isclose(total, d["nll_sum"]), "wrong totals")
    check(math.isclose(math.exp(total/n), d["ppl"]), "wrong PPL")
    return total/n


def documents(d):
    return [(x["id"], x["n_tokens"]) for x in d["docs"]]


def interventions(payload, h):
    check(payload["split"] == "dev" and not payload["bf16"], "unexpected probe settings")
    base = payload["baseline"]
    loss = nll(base)
    names = h["final_ids"]
    expected = {(e["parent_ids"][0], e["child_id"]): e for e in h["events"]
                if e["op"] == "split" and names.get(e["src"]) == e["parent_ids"][0]
                and names.get(e["dst"]) == e["child_id"]}
    results = []
    for pair in payload["surviving_pairs"]:
        event = expected.pop((pair["parent"], pair["clone"]))
        check(pair["step"] == event["step"], "incorrect split time")
        x, y = (h["counts"][event[k]] for k in ("src", "dst"))
        changes = []
        for key, count in zip(("parent_only", "clone_only", "swap"), (y, x, x+y)):
            d = pair[key]
            check(documents(d) == documents(base) and d["changed_calls"] == count, key)
            delta = nll(d) - loss
            check(math.isclose(delta, d["delta_nll"], abs_tol=1e-10), "delta mismatch")
            changes.append(100*math.expm1(delta))
        check(math.isclose(min(changes[:2]), 100*math.expm1(pair["best_retie_delta_nll"]),
                           abs_tol=1e-8), "incorrect best retie")
        results.append(dict(step=event["step"], best_retie_pct=min(changes[:2]),
                            swap_pct=changes[2], weight_cos=pair["weight_cos"]))
    check(not expected, "missing surviving pairs")
    return results


def load(run):
    rows = [json.loads(s) for s in (run/"metrics.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    start = rows[0]
    cfg = start["config"]
    dev = [r for r in rows if r["event"] == "dev"]
    check(rows[-1]["event"] == "end" and rows[-1]["step"] == dev[-1]["step"] == cfg["steps"],
          "not a completed run")
    for d in dev:
        nll(d)
        check(documents(d) == documents(dev[-1]), "changed dev set")
    return start, dev[-1], rows


def training_config(cfg):
    """Storage flags may differ when the shared control was trained earlier."""
    return {k:v for k,v in cfg.items() if k not in ("model","evolution","save")}


def pair(guided, random, shared):
    starts, devs, rows = zip(*(load(p) for p in (guided, random, shared)))
    cfg = starts[0]["config"]
    for start, d in zip(starts, devs):
        check(start["data_sha256"] == starts[0]["data_sha256"], "different corpus")
        check(documents(d) == documents(devs[0]) and d["tokens"] == devs[0]["tokens"],
              "different budgets or documents")
        check(training_config(start["config"]) == training_config(cfg), "unpaired training settings")
    check(starts[0]["routes"] == starts[1]["routes"], "different starting graphs")
    check(starts[1]["config"]["model"] == cfg["model"], "different B models")
    info = [summarize(r) for r in rows[:2]]
    check(not info[0]["random"] and info[1]["random"] and info[0]["adaptive"] == info[1]["adaptive"],
          "invalid comparison")
    schedules = [[(e["step"], e["op"], e["active"]) for e in h["events"]] for h in info]
    check(schedules[0] == schedules[1], "unmatched operations")
    fixed = starts[2]["config"]
    check(not fixed.get("evolution") and fixed["model"] == dict(cfg["model"], blocks=len(info[0]["final_ids"])),
          "wrong final-budget control")
    result = dict(seed=cfg["seed"], schedule=schedules[0], adaptive=info[0]["adaptive"],
                  data_sha256=starts[0]["data_sha256"], tokens=devs[0]["tokens"],
                  _docs=[d["docs"] for d in devs], _model=cfg["model"],
                  _training={k:v for k,v in training_config(cfg).items() if k != "seed"})
    for key, p, h, start, d in zip(("guided", "random", "fixed"), (guided, random, shared),
                                    info+[None], starts, devs):
        result[key] = dict(run=p.name, ppl=math.exp(nll(d)), seconds=d["train_s"], params=start["params"])
        if h is None:
            continue
        result[key].update(conflicts=h["persistent_conflicts"], unanimous=h["unanimous_conflicts"],
                           duplicates=[e["duplicate_calls"] for e in h["events"]], counts=h["counts"])
        probe = p/"specialization.json"
        if probe.exists():
            obj = json.loads(probe.read_text(encoding="utf-8-sig"))
            check(obj["data_sha256"] == start["data_sha256"] and obj["steps"] == cfg["steps"]
                  and obj["history"]["final_routes"] == h["final_routes"], "probe source mismatch")
            check(documents(obj["baseline"]) == documents(d)[:len(obj["baseline"]["docs"])],
                  "probe not on dev prefix")
            result[key].update(pairs=interventions(obj, h), probe_tokens=obj["baseline"]["n_tokens"])
    return result


def compare(pairs, index):
    """Paired resampling of documents, using the same draws across all seeds."""
    ref = pairs[0]["_docs"][0]
    for p in pairs:
        for docs in p["_docs"]:
            check(documents(dict(docs=docs)) == documents(dict(docs=ref)), "unpaired documents")
    counts = [d["n_tokens"] for d in ref]
    diffs = [[a["nll_sum"]-b["nll_sum"] for a,b in zip(p["_docs"][0],p["_docs"][index])]
             for p in pairs]
    logs = [sum(row)/sum(counts) for row in diffs]
    mean = [sum(col)/len(col) for col in zip(*diffs)]
    rand = rng.Random(13)
    stats = []
    for _ in range(2000):
        ix = rand.choices(range(len(counts)), k=len(counts))
        stats.append(math.exp(sum(mean[i] for i in ix)/sum(counts[i] for i in ix)))
    stats.sort()
    return dict(ratio=math.exp(sum(logs)/len(logs)), per_seed=[math.exp(x) for x in logs],
                sd_log=stdev(logs) if len(logs)>1 else None, doc_interval=[stats[49],stats[1949]])


def aggregate(pairs):
    check(len({p["seed"] for p in pairs}) == len(pairs), "duplicate seed")
    check(len({p["adaptive"] for p in pairs}) == 1, "different protocols")
    for k in ("data_sha256","tokens","_model","_training"):
        check(all(x[k] == pairs[0][k] for x in pairs), "different "+k)
    result = dict(pairs=[{k:v for k,v in p.items() if not k.startswith("_")} for p in pairs],
                  vs_random=compare(pairs,1), vs_fixed=compare(pairs,2))
    for mode in ("guided", "random", "fixed"):
        data = [p[mode] for p in pairs]
        result[mode] = dict(geometric_ppl=geometric_mean(x["ppl"] for x in data))
        samples = [s for x in data for s in x.get("pairs", [])]
        if samples:
            result[mode].update(surviving=len(samples))
            for k in ("best_retie_pct", "swap_pct"):
                changes = [s[k] for s in samples]
                result[mode][k] = dict(median=median(changes), positive=sum(x>0 for x in changes),
                                       minimum=min(changes), maximum=max(changes))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", type=Path, required=True,
                        metavar=("B", "RANDOM", "FIXED"))
    args = parser.parse_args()
    print(json.dumps(aggregate([pair(*paths) for paths in args.pair]), indent=2, allow_nan=False))
