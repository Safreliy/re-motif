"""Verify a18 source-only equal-size candidate comparison from trial logs."""
import json
import sys
from pathlib import Path
from statistics import median

from audit_splits import require


def audit(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(rows) == 15, "expected 3 banks x 5 modes")
    report = []
    for bank in range(3):
        variants = [r for r in rows if r["bank"] == bank]
        base = next(r for r in variants if r["placement"] == "all")
        require(len(variants) == 5 and len({r["fit_sha"] for r in variants}) == 1, bank)
        quarter = next(r for r in variants if r["placement"] == "gradient")
        out = {}
        random_best = []
        for row in variants:
            mode = row["placement"]
            require(row["independent"] and row["accepted"] == [] and row["generation"] == 2, bank)
            require(len(row["trials"]) == 12 and row["before"] == base["before"], bank)
            require(row["price"] == 1e-6, "description penalty")
            for full, grad, trial in zip(base["trials"], quarter["trials"], row["trials"]):
                for field in ("index", "defs", "bits", "previous", "eligible"):
                    require(full[field] == trial[field], field)
                if mode == "random":
                    require(trial["replacements"] == grad["replacements"], "mask size")
                require(trial["previous"] == row["before"], "changed baseline")
                gain = row["before"]["ce"]-trial["ce"]-1e-6*trial["bits"]
                require(abs(gain-trial["gain"]) < 1e-9, "gain")
            gains = [t["gain"] for t in row["trials"]]
            if mode == "random":
                random_best.append(max(gains))
                mode += "_"+str(row["placement_seed"])
            out[mode] = dict(positive=sum(x > 0 for x in gains), best=max(gains))
        require(len(random_best) == 3 and len(out) == 5, "random seeds")
        out["median_random_best"] = median(random_best)
        out["random_recovers"] = median(random_best) > 0
        out["gradient_recovers_and_wins"] = out["gradient"]["best"] > max(0, median(random_best))
        report.append(out)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
