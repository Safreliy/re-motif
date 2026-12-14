"""Pair sequential a20 proposals with identical pre-generation states and adaptation draws."""
import json
from pathlib import Path
import sys

from audit_grid import KEYS, load_grid, paired, score, require
from audit_factory import generations


def audit(root):
    names = ("all", "gradient", "random")
    grid = load_grid(root, "a20", names)
    for k in KEYS:
        paired(*(grid[m][k] for m in names))
    result = {}
    for m in names:
        rows = grid[m]
        out = dict(summary=score(rows), sources=[], relative_to_random={})
        for bank in range(3):
            jobs = [json.loads((root/f"a20/s_{tag}{bank}.json").read_bytes()) for tag in names]
            for key in ("sampled_sha", "aug_sha", "head_sha"):
                require(len({j[key] for j in jobs}) == 1, f"bank {bank}, {key}")
            gen = [j["lineage"][1] for j in jobs]
            require(all(y["before_sha"] == gen[0]["before_sha"] for y in gen), "checkpoint")
            require(all(y["guide_images"] == 800 for y in gen), "backward budget")
            item = jobs[names.index(m)]
            stats = generations(item["lineage"])[1]
            stats["source_seconds_after_resume"] = item["fit_s"]
            out["sources"].append(stats)
        for tag in ("c10", "c11", "all"):
            keys = [k for k in KEYS if k[0] == tag or tag == "all"]
            a = rows
            b = grid["random"]
            out["relative_to_random"][tag] = dict(
                delta=score(a, keys)["hard"]-score(b, keys)["hard"],
                changed=sum(int((a[k]["pred"] != b[k]["pred"]).sum()) for k in keys),
                wins=sum(int((a[k]["hit"] & ~b[k]["hit"]).sum()) for k in keys),
                losses=sum(int((~a[k]["hit"] & b[k]["hit"]).sum()) for k in keys))
        result[m] = out
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
