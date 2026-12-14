"""Verify a16 compiled program IDs, perturbation amplitude, masks and paired metrics."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from audit_grid import BRANCHES, KEYS, load_grid, paired, pair_summary, require


MODES = ("full", "near", "random", "fixed")


def compare(a, b, mode, ids):
    old, new = ids[a["job"]["id"]], ids[b["job"]["id"]]
    measures = dict(slot_changes=int((old != new).sum()), total_slots=old.size)
    require(len(a["job"]["map_sha"]) == len(b["job"]["map_sha"]) == 64, mode)
    search = a["job"]["search"]
    require(search["choices"] == dict(near=4, random=4, fixed=1, full=search["ports"])[mode],
            "support cardinality")
    m = a["job"]["support_eval"]["moments"]
    require(np.isfinite(m).all(), "BN")
    return dict(**measures, maps_changed=int(a["job"]["map_sha"] != b["job"]["map_sha"]),
                pred_changes=int((a["pred"] != b["pred"]).sum()), total_pred=len(a["pred"]),
                avg_move=float(np.mean(search["distance"])),
                mean_shift=float(np.mean(m, axis=0)[0]), std_shift=float(np.mean(m, axis=0)[1]),
                active_gen2=sum(search["gen2"]["selected"]))


def audit(root, archive):
    from audit_map_ids import verify
    torch.set_num_threads(1)
    names = [f"{m}_{p}{s}" for m in BRANCHES for p in MODES for s in ("", "_probe")]
    grid = load_grid(root, "a16", names)
    baseline = load_grid(root, "a15", BRANCHES)
    ids = verify(grid, baseline, archive)
    for key in KEYS:
        paired(*(grid[m][key] for m in names))
        for m in BRANCHES:
            origin = baseline[m][key]
            replica = grid[m+"_full"][key]
            paired(origin, replica)
            require(np.array_equal(origin["pred"], replica["pred"]), "a15 repeat")
    out = {}
    for mode in MODES:
        def summary(suffix):
            return pair_summary(grid, "static_"+mode+suffix, "frequency_"+mode+suffix)
        measurements = defaultdict(list)
        for m in BRANCHES:
            name = f"{m}_{mode}"
            for key in KEYS:
                row = compare(grid[name][key], grid[name+"_probe"][key], mode, ids)
                for k, v in row.items():
                    measurements[k].append(v)
        results = {k: sum(v) if isinstance(v[0], int) else float(np.mean(v))
                   for k, v in measurements.items()}
        out[mode] = dict(clean=summary(""), perturbed=summary("_probe"), **results)
    means = {m: v["clean"]["mean"] for m, v in out.items()}
    out["meets_quality"] = (means["near"]-means["full"] >= 1
                            and means["near"] > max(means["fixed"], means["random"]))
    out["more_stable"] = all(out["near"][k] < out["full"][k] for k in ("pred_changes", "maps_changed"))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.archive), indent=2, allow_nan=False))
