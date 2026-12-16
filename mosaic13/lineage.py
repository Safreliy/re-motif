"""Verify an evolution log and reconstruct block IDs independent of physical slots."""
import argparse
import json
import math
import statistics
from itertools import combinations
from random import Random
from pathlib import Path


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def verify_norms(e):
    """Necessary norm conditions only. Elementwise state tests live in test_evolution."""
    before, after = e["norms_before"], e["norms_after"]
    for w in ("up", "down"):
        for suffix in ("", ".exp_avg", ".exp_avg_sq"):
            name = w + suffix
            x, y = before[name]
            u, v = after[name]
            check(all(math.isfinite(t) and t >= 0 for t in (x, y, u, v)), name)
            if e["op"] == "split":
                check(x == u == v, "clone mismatch " + name)
            else:
                check(u == 0, "residual in released row " + name)
                if e["op"] == "merge":
                    alpha = e["source_fraction"]
                    a, b = alpha*x, (1-alpha)*y
                    eps = (a+b)*1e-5
                    check(abs(a-b)-eps <= v <= a+b+eps, "merge norm bounds " + name)
                else:
                    check(y == v, "prune altered destination " + name)


def flatten(row):
    return [slot for layer in row["routes"] for slot in layer]


def duplicate_calls(row):
    return sum(len(layer)-len(set(layer)) for layer in row["routes"])


def verify_adaptive(e, ids, ports, draw):
    """Reconstruct all admissible pairs from the pre-update graph and stored scores."""
    op, cap = e["candidate"], e["capacity"]
    members = {a: [i for i, b in enumerate(ids) if a == b] for a in sorted(set(ids))}
    layers = {a: {i//ports for i in ix} for a, ix in members.items()}
    pairs = list(combinations(members, 2))
    if op == "split":
        pairs = [(a,i,j) for a in members for i,j in combinations(members[a],2)]
    if draw is not None:
        if e["op"] == "skip":
            check(e["reason"] == "paired_skip", "replay rejection reason")
        elif op == "split":
            a,i,j = draw.choice(pairs)
            moved = [j]+[x for x in members[a] if x not in (i,j) and draw.random() < .5]
            check(e["anchors"] == [i,j] and e["moved"] == moved, "random split choice")
        else:
            legal = [(a,b) for a,b in pairs if not layers[a] & layers[b]]
            if op == "prune":
                legal += [(b,a) for a,b in legal]
            check(draw.choice(legal) == (e["src"], e["dst"]), "random target choice")
        return

    if op == "prune":
        utility = {int(k):v for k,v in e["utilities"].items()}
        check(utility.keys() == members.keys() and min(utility.values()) == e["utility"] and
              statistics.median(utility.values()) == e["median_utility"], "utility mismatch")
        a = min(members, key=utility.get)
        pairs = [(a,b) for b in members if b != a]
    check(pairs == list(map(tuple,e["pairs"])) and len(pairs) == len(e["scores"]),
          "missing adaptive candidate")
    scores = dict(zip(pairs,e["scores"]))
    check(all(len(vec) == 3 and all(abs(x) <= 1.001 for x in vec) for vec in scores.values()),
          "invalid window scores")
    key = lambda p: statistics.median(scores[p])
    reason = None
    if op == "split":
        legal = [p for p in pairs if max(scores[p]) < 0 and key(p) <= -.01]
        if len(members) == cap:
            reason = "full_bank"
        elif not legal:
            reason = "no_persistent_conflict"
    else:
        legal = [(a,b) for a,b in pairs if not layers[a] & layers[b] and
                 (op == "prune" or min(scores[a,b]) >= .01)]
        if len(members) <= cap-2:
            reason = "minimum_bank"
        elif op == "prune" and 2*e["utility"] >= e["median_utility"]:
            reason = "not_low_utility"
        elif not legal:
            reason = "no_compatible_target"
    check(len(legal) == e["eligible"], "wrong eligible count")
    check(e.get("reason") == reason and (e["op"] == "skip") == bool(reason), "skip decision")
    if reason:
        return
    if op == "split":
        a,i,j = min(legal,key=key)
        check(e["anchors"] == [i,j] and scores[a,i,j] == e["cosines"], "wrong anchor pair")
        def sim(x,y):
            return key((a,min(x,y),max(x,y)))
        moved = [j]+[x for x in members[a] if x not in (i,j) and sim(x,j) > sim(x,i)]
        check(e["moved"] == moved, "wrong split allocation")
    else:
        best = max(legal,key=key)
        check(best == (e["src"],e["dst"]) and scores[best] == e["selected_scores"] and
              key(best) == e["similarity"], "wrong target selection")


def summarize(rows):
    start = rows[0]
    cfg = start["config"]
    check(start["event"] == "start" and cfg.get("evolution"), "need full B metrics.jsonl")
    steps = cfg["steps"]
    random = cfg["evolution"].get("random", False)
    adaptive = cfg["evolution"].get("adaptive", False)
    draw = Random(cfg["seed"]) if random else None
    capacity = cfg["model"].get("blocks", 8)
    ids = flatten(start)
    names = {i: f"b{i}" for i in range(capacity-2)}
    check(set(ids) == names.keys(), "incorrect starting bank")
    schedule = "split split merge split prune split".split()
    trail = []
    for row in rows[1:]:
        if row["event"] == "resume":
            check(row["config"] == cfg and row["data_sha256"] == start["data_sha256"],
                  "changed inputs on resume")
            trail = [r for r in trail if r["step"] <= row["step"]]
            check(flatten(row) == flatten(trail[-1] if trail else start), "resume graph mismatch")
        elif row["event"] == "evolution":
            trail.append(row)
    check(len(trail) == len(schedule), "expected six evolution events")
    events = []
    for i, (op, row) in enumerate(zip(schedule, trail), 1):
        e, = row["events"]
        step = steps*i//10
        check(e["step"] == row["step"] == step, "wrong step")
        check(e["capacity"] == capacity and e["random"] == random, "bad treatment")
        check(e["before"] == ids and e["after"] == flatten(row), "graph mismatch")
        if adaptive:
            check(not duplicate_calls(row), "adaptive graph contains duplicate calls")
            check(e["candidate"] == op and e["window_ends"] == [step-20, step-10, step],
                  "adaptive schedule")
            if random:
                check((e["op"] != "skip") == cfg["evolution"]["replay"][i-1], "replay mismatch")
            verify_adaptive(e, ids, len(start["routes"][0]), draw)
            if e["op"] == "skip":
                check(ids == e["after"] and not e["moved"] and e["active"] == len(names),
                      "graph changed on rejected decision")
                events.append(dict(step=step, op="skip", candidate=op, reason=e["reason"],
                                   active=len(names), moved=[], duplicate_calls=duplicate_calls(row)))
                continue
            if not random:
                check(not duplicate_calls(row) and e["eligible"] > 0, "ineligible operation")
                if op == "merge":
                    check(min(e["selected_scores"]) >= .01, "incompatible merge")
                if op == "prune":
                    check(e["utility"] < .5*e["median_utility"], "high utility prune")
        check(e["op"] == op, "wrong schedule")
        a, b = e["src"], e["dst"]
        moved = e["moved"]
        check(a in names and 0 <= b < capacity and a != b, "invalid block")
        check(moved and len(set(moved)) == len(moved) and
              all(0 <= k < len(ids) and ids[k] == a for k in moved), "invalid source sites")
        out = dict(step=step, op=op, src=a, dst=b, moved=moved,
                   duplicate_calls=duplicate_calls(row),
                   active=e["active"], parent_ids=[names[a]], child_id=None)
        fraction = ids.count(a)/(ids.count(a)+ids.count(b)) if op != "prune" else 0.
        check(e["source_fraction"] == fraction, "wrong state transfer coefficient")
        if op == "split":
            x, y = e["anchors"]
            check(b not in names and ids[x] == ids[y] == a and x not in moved and y in moved,
                  "split anchors not separated")
            check(len(e["cosines"]) == 3 and all(abs(c) <= 1.001 for c in e["cosines"]),
                  "invalid conflict measurements")
            med = statistics.median(e["cosines"])
            if adaptive:
                check(random or (med <= -.01 and max(e["cosines"]) < 0), "weak conflict")
            else:
                check(random or med == e["min_cos"], "non-minimum pair")
            out.update(median_cos=med, negative_steps=sum(c < 0 for c in e["cosines"]))
        else:
            check(b in names and len(moved) == ids.count(a), "incomplete redirection")
            out.update(similarity=e["similarity"], target_id=names[b])
            if op == "merge":
                check(random or adaptive or e["similarity"] == e["max_similarity"], "non-maximal merge")
                out["parent_ids"].append(names[b])
            else:
                check(random or e["utility"] == e["min_utility"], "non-minimal prune")
                out.update(utility=e["utility"])
            del names[a]
        if op != "prune":
            names[b] = out["child_id"] = f"b{b}@{step}"
        for k in moved:
            ids[k] = b
        check(set(ids) == names.keys() and ids == e["after"] and len(names) == e["active"],
              "inconsistent graph transition")
        verify_norms(e)
        events.append(out)
    counts = [ids.count(i) for i in range(capacity)]
    if rows[-1]["event"] == "end":
        check(flatten(rows[-1]) == ids, "final graph mismatch")
    return dict(seed=cfg["seed"], random=random, adaptive=adaptive, events=events, final_ids=names, counts=counts,
                initial_duplicate_calls=duplicate_calls(start),
                final_duplicate_fraction=duplicate_calls(trail[-1])/len(ids),
                final_routes=trail[-1]["routes"], dominant=max(counts)/len(ids),
                persistent_conflicts=sum(e.get("negative_steps", 0) >= 2 for e in events),
                unanimous_conflicts=sum(e.get("negative_steps", 0) == 3 for e in events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(p): summarize([json.loads(line) for line in
                                        p.read_text(encoding="utf-8-sig").splitlines()])
                      for p in args.logs}, indent=2, allow_nan=False))
