"""Predeclared three-window B decisions and paired control configs (dev only)."""
import argparse
import itertools
import json
from pathlib import Path
from statistics import median


def decide(op, ids, capacity, ports, windows, salience):
    """windows[w][i][j] is the median cosine for sites i,j on window w."""
    groups = {k: [i for i, b in enumerate(ids) if b == k] for k in sorted(set(ids))}
    if op == "split":
        pairs = [(a, i, j) for a in groups for i, j in itertools.combinations(groups[a], 2)]
        scores = [[w[i][j] for w in windows] for _, i, j in pairs]
        candidates = [k for k, v in enumerate(scores) if max(v) < 0 and median(v) <= -.01]
        evidence = dict(pairs=pairs, scores=scores, eligible=len(candidates))
        if len(groups) == capacity:
            return None, dict(reason="full_bank", **evidence)
        if not candidates:
            return None, dict(reason="no_persistent_conflict", **evidence)
        k = min(candidates, key=lambda n: median(scores[n]))
        a, i, j = pairs[k]
        b = min(set(range(capacity))-groups.keys())
        def sim(x, y):
            return median(w[x][y] for w in windows)
        moved = [j]+[x for x in groups[a] if x not in (i,j) and sim(x,j) > sim(x,i)]
        return (a, b, moved), dict(anchors=[i,j], cosines=scores[k], **evidence)

    layers = {a: {i//ports for i in sites} for a, sites in groups.items()}
    utility = {a: sum(salience[i] for i in sites) for a, sites in groups.items()}
    weakest = min(groups, key=utility.get)
    pairs = (list(itertools.combinations(groups, 2)) if op == "merge" else
             [(weakest, b) for b in groups if b != weakest])
    scores = [[sum(w[i][j] for i in groups[a] for j in groups[b]) /
               (len(groups[a])*len(groups[b])) for w in windows] for a,b in pairs]
    candidates = [k for k,(a,b) in enumerate(pairs) if layers[a].isdisjoint(layers[b])
                  and (op != "merge" or min(scores[k]) >= .01)]
    evidence = dict(pairs=pairs, scores=scores, eligible=len(candidates))
    if op == "prune":
        evidence.update(utility=utility[weakest], median_utility=median(utility.values()),
                        min_utility=utility[weakest], utilities=utility)
    if len(groups) <= capacity-2:
        return None, dict(reason="minimum_bank", **evidence)
    if op == "prune" and utility[weakest] >= .5*median(utility.values()):
        return None, dict(reason="not_low_utility", **evidence)
    if not candidates:
        return None, dict(reason="no_compatible_target", **evidence)
    k = max(candidates, key=lambda n: median(scores[n]))
    a,b = pairs[k]
    return (a,b,groups[a]), dict(similarity=median(scores[k]), selected_scores=scores[k], **evidence)


def controls(rows):
    if __package__:
        from .lineage import summarize
    else:
        from lineage import summarize
    h = summarize(rows)
    cfg = rows[0]["config"]
    if not cfg["evolution"].get("adaptive") or h["random"] or rows[-1]["event"] != "end":
        raise ValueError("need a complete adaptive non-random run")
    mask = [e["op"] != "skip" for e in h["events"]]
    k = len(h["final_ids"])
    return (dict(cfg, evolution=dict(adaptive=True, random=True, replay=mask)),
            dict(cfg, model=dict(cfg["model"], blocks=k), evolution=None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--fixed", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(s) for s in args.log.read_text(encoding="utf-8-sig").splitlines()]
    replay, fixed = controls(rows)
    for path, cfg in ((args.replay, replay), (args.fixed, fixed)):
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("replay", replay["evolution"]["replay"], "final K", fixed["model"]["blocks"])
