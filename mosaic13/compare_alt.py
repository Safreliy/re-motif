"""Conditional dev-only comparison of the other eligible flat_17 chain."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_stage import estimate
    from .evaluate_motifs import PRIMARY, FULL, SEEDS, validate
    from .pair_native import interpolate, read, require
else:
    from check_stage import estimate
    from evaluate_motifs import PRIMARY, FULL, SEEDS, validate
    from pair_native import interpolate, read, require


def verify_maps(selection, alternative):
    p = selection["proposal"]
    require(alternative["seed"] == list(SEEDS) and alternative["evaluation_ids"] == PRIMARY
            and alternative["extra_ids"] == FULL, "Unregistered seeds or split")
    assignments = []
    for variant in (p, alternative):
        src, dst, donor = [variant[k] for k in ("source", "target", "donor")]
        assignments.append([src,dst,donor])
        rows = [r[:] for r in p["flat_control"]]
        rows[dst][2:], rows[donor][2:] = rows[donor][2:], rows[dst][2:]
        require(rows == variant["model_patch"]["motif_routes"], "Unexpected route matrix")
        require(rows[src] == rows[dst] and len(set(map(tuple,rows))) == 5, "Bad reuse")
        require(list(map(Counter,zip(*rows))) == list(map(Counter,zip(*p["flat_control"]))),
                "Changed port frequencies")
    require(assignments == p["candidates"] == [[1,2,5],[2,1,3]], "Candidate mismatch")


def load_runs(root, selection, alternative):
    verify_maps(selection, alternative)
    runs = {}
    reference = None
    for seed in SEEDS:
        for kind in ("auto","alt","flat"):
            folder = root/f"{kind}_{seed}"
            records = [json.loads(s) for s in (folder/"metrics.jsonl").read_bytes().splitlines()]
            expected = selection
            if kind=="alt":
                expected = dict(selection, proposal=dict(selection["proposal"],
                                                        model_patch=alternative["model_patch"]))
            (actual_seed, model), validated = validate(records, expected)
            require(actual_seed==seed and model==("flat" if kind=="flat" else "hier"),folder.name)
            run = read(folder)
            signature = (run["settings"], validated["budget"])
            if reference is None:
                reference = signature
            require(reference==signature,"Different data, config or budget")
            runs[kind,seed] = run
    return runs


def compare(runs, left, right, ids):
    fixed, timed, seconds, ppls = [], [], [], []
    counts = np.array(runs[left,SEEDS[0]]["settings"][1])[ids]
    for s in SEEDS:
        a,b = runs[left,s],runs[right,s]
        t = float(min(a["times"][-1],b["times"][-1]))
        seconds.append(t)
        fixed.append((a["losses"][-1]-b["losses"][-1])[ids])
        timed.append((interpolate(a,t)-interpolate(b,t))[ids])
        ppls.append({r:float(np.exp(runs[r,s]["losses"][-1,ids].sum()/counts.sum()))
                     for r in (left,right)})
    def summarize(delta):
        stats = estimate(np.stack(delta),counts)
        del stats["meets_threshold"]
        return stats
    return dict(tokens=int(counts.sum()), ppl=ppls, common_seconds=seconds,
                equal_tokens=summarize(fixed), equal_time=summarize(timed))


def analyze(root):
    here = Path(__file__).parent
    original = (here/"motif_selection.json").read_text(encoding="utf8")
    selection = json.loads(original)
    alternative = json.loads((here/"motif_alt.json").read_text(encoding="utf8"))
    require(sha256(original.encode("utf8")).hexdigest()==alternative["selection_sha256"],
            "Changed source selection")
    runs = load_runs(root,selection,alternative)
    result = dict(split="dev", exploratory=True, seeds=SEEDS, donor=dict(auto=5,alt=3),
                  data_sha256=selection["data_sha256"])
    for label,ids in (("primary",PRIMARY),("full",FULL)):
        result[label] = dict(ids=ids, auto_over_alt=compare(runs,"auto","alt",ids),
                            alt_over_flat=compare(runs,"alt","flat",ids))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(analyze(parser.parse_args().root),indent=2,allow_nan=False))
