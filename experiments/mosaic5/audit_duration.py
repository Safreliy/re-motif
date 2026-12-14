"""Analyze 600 versus 3000 source updates, activation schedule and adaptation contrasts."""
import json
from pathlib import Path
import sys

import numpy as np

from audit_grid import KEYS, BRANCHES, load_grid, pair_summary, paired, require, score

SCHEDULES = ("short", "early", "late")
MODES = ("st80", "st", "st_aug", "fixed", "fixed_aug")


def verify_sources(root):
    checked = {}
    for bank in range(3):
        jobs = {}
        for schedule in SCHEDULES:
            for m in BRANCHES:
                path = (root / "a15" / f"s_{m}{bank}.json" if schedule == "short" else
                        root / "a14" / f"s_{schedule}_{m}{bank}.json")
                j = json.loads(path.read_bytes())
                require(j["steps"] == (600 if schedule == "short" else 3000), path)
                require(j["grow"] == ([1000, 2000] if schedule == "late" else [200, 400]), path)
                require(j["bank"] == bank and j["growth"] == (m == "frequency"), path)
                if schedule == "early":
                    require(j["first_step"] == 600, "source continuation")
                    ref = jobs["short", m]
                    require(j["history"][:len(ref["history"])] == ref["history"], "prefix history")
                    require(j["lineage"] == ref["lineage"], "prefix growth")
                jobs[schedule, m] = j
        for field in ("sampled_sha", "aug_sha", "head_sha"):
            long = {j[field] for (s, _), j in jobs.items() if s != "short"}
            require(len(long) == 1 and len(next(iter(long))) == 64, (field, bank))
        require(jobs["early", "static"]["final_sha"] == jobs["late", "static"]["final_sha"],
                "static source continuation")
        checked[bank] = {s: {m: 100*float(np.mean(jobs[s, m]["history"][-1]["hold"]))
                             for m in BRANCHES} for s in SCHEDULES}
    return checked


def audit(root):
    methods = [f"{s}_{m}_{a}" for s in SCHEDULES for m in BRANCHES for a in MODES
               if not (s == "short" and a == "st80")]
    g = load_grid(root, "a14", methods)
    for branch, cells in load_grid(root, "a15", BRANCHES).items():
        g[f"short_{branch}_st80"] = cells
    for key in KEYS:
        paired(*(cells[key] for cells in g.values()), samples=False, aug=False)
        for n, aug in ((80, False), (160, False), (160, True)):
            cells = [cells[key] for cells in g.values() if cells[key]["job"]["steps"] == n
                     and cells[key]["job"].get("aug", False) == aug]
            require(len(cells) == (6 if n == 80 else 12), "method grid")
            paired(*cells)
    for a in MODES:
        for key in KEYS:
            require(g["early_static_"+a][key]["job"]["logits_sha"] ==
                    g["late_static_"+a][key]["job"]["logits_sha"], "static logits")
    cross_aug = sum(g["late_static_st"][k]["job"]["sampled_sha"] !=
                    g["late_static_st_aug"][k]["job"]["sampled_sha"] for k in KEYS)
    results = {}
    contrasts = {}
    for s in SCHEDULES:
        rows = {a:pair_summary(g, f"{s}_static_{a}", f"{s}_frequency_{a}") for a in MODES}
        results[s] = rows
        v = {a: row["mean"] for a, row in rows.items()}
        gaps = {a: (row["static"]["gap"] + row["growth"]["gap"])/2 for a, row in rows.items()}
        contrasts[s] = dict(st160_vs_80=v["st"]-v["st80"], adapt=v["st"]-v["fixed"],
            adapt_aug=v["st_aug"]-v["fixed_aug"], aug_st=v["st_aug"]-v["st"],
            aug_fixed=v["fixed_aug"]-v["fixed"],
            interaction=v["st_aug"]-v["st"]-v["fixed_aug"]+v["fixed"],
            gap_st_change=gaps["st_aug"]-gaps["st"],
            gap_fixed_change=gaps["fixed_aug"]-gaps["fixed"])
    short, early, late = (results[s]["st80"]["mean"] for s in SCHEDULES)
    historical = load_grid(root, "a11", BRANCHES, keys=[k for k in KEYS if k[1] < 2])
    subset = [k for k in KEYS if k[1] < 2]
    historic = np.mean([score(historical[m], subset)["hard"] for m in BRANCHES])
    recent = np.mean([score(g[f"late_{m}_st80"], subset)["hard"] for m in BRANCHES])
    comparison = {}
    for label, keys in (("original", subset), ("extra_bank", [k for k in KEYS if k[1] == 2])):
        points = {s: float(np.mean([score(g[f"{s}_{m}_st80"], keys)["hard"]
                                    for m in BRANCHES])) for s in SCHEDULES}
        comparison[label] = dict(**points, duration=points["early"]-points["short"],
                                 joint=points["late"]-points["short"])
    return dict(subsets=comparison, source_hold=verify_sources(root), pairs=results, contrasts=contrasts,
                cross_augmentation_sampler_differences=cross_aug,
                historical_two_banks_pp=float(recent-historic),
                joint_pp=late-short, duration_pp=early-short, timing_pp=late-early)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
