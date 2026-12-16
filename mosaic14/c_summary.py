"""Validate complete adaptive runs and print one JSON record per input metrics.jsonl."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(path):
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    initial, final = records[0], records[-1]
    check(initial["event"] == "start" and final["event"] == "end", "incomplete run")
    config, graph = initial["config"], final["graph"]
    check(graph["kind"] == "adaptive", "expected adaptive")
    dev = next(row for row in reversed(records) if row["event"] == "dev")
    step = final["step"]
    check(step == graph["steps"] == dev["step"], "step mismatch")
    check(final["tokens"] == step*config["batch"]*config.get("seq",config["model"].get("seq",256)),
          "training token count")
    docs = dev["docs"]
    nll = math.fsum(d["nll_sum"] for d in docs)
    tokens = sum(d["n_tokens"] for d in docs)
    check(tokens == dev["n_tokens"] and math.isclose(nll, dev["nll_sum"]), "dev sums")
    check(math.isclose(math.exp(nll/tokens), dev["ppl"]), "dev PPL")
    start = initial["graph"]["routes"]
    candidates, active = graph["candidates"], graph["routes"]
    switches, train, live = graph["switches"], graph["train_calls"], graph["live_calls"]
    check(len(candidates) == len(start) == len(active) == len(switches), "layer count")
    check(len(train) == len(live), "bank size")
    check(final["routes"] == active, "wrong end routes")
    mode = graph["mode"]
    check(mode == config["model"].get("options",{}).get("mode","fixed"), "router mode")
    decisions = (0 if mode == "fixed" else
                 len(range(graph["warmup"], min(step,graph["freeze"]), graph["interval"])))
    for ports, first, last, flips in zip(candidates, start, active, switches):
        check(len(ports) == 4 and len(set(ports)) == 4, "candidate pair")
        check(all(0 <= i < len(live) for i in ports), "out of bank")
        for row in first, last:
            check(row[1:] == ports[2:] and row[0] in ports[:2], "invalid assignment")
        check(0 <= flips <= decisions and flips%2 == int(first != last), "switch parity")
    counts = Counter(i for row in active for i in row)
    check([counts[i] for i in range(len(live))] == live, "live counts")
    check(live.count(0) == graph["unused"], "unused")
    check(sum(train) == step*len(active)*3, "training counts")
    second = Counter(i for row in candidates for i in row[2:])
    check(all(train[i] == step*n for i,n in second.items()), "second-stage counts")
    groups = Counter(tuple(row[:2]) for row in candidates)
    for (i,j), n in groups.items():
        check(train[i]+train[j] == step*n, "first-stage counts")
    if mode in ("fixed","balanced"):
        check(live == initial["graph"]["live_calls"] and train == [step*v for v in live],
              "quota violation")
    first_stage = [live[i] for pair in groups for i in pair]
    return dict(run=path.parent.name, sha256=hashlib.sha256(raw).hexdigest(), mode=mode,
                seed=config["seed"], lr=config["lr"], steps=step, dev_tokens=tokens,
                dev_ppl=math.exp(nll/tokens), train_s=final["train_s"],
                train_tokens_s=final["tokens"]/final["train_s"], decisions=decisions,
                switches=sum(switches), live=live, train=train, unused=graph["unused"],
                max_first_share=max(first_stage)/sum(first_stage))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        print(json.dumps(audit(path), allow_nan=False))
