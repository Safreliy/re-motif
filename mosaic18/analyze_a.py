"""Convert pilot probe files into audit tables. Uses no held-out data."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(run, step, data):
    groups, roles = [], []
    for group, d in data["groups"].items():
        groups.append(dict(run=run, step=step, group=group, **d,
                           relative_update=d["update_l2"]/d["weight_l2"]
                           if d["weight_l2"] else None))
    for role, record in data["depth"].items():
        pairs = record["pairs"]
        valid = [p for p in pairs if p["cosine"] is not None]
        cos = [p["cosine"] for p in valid]
        ratios = [max(p["norms"])/min(p["norms"]) for p in valid]
        roles.append(dict(run=run, step=step, role=role, pairs=len(pairs), valid=len(cos),
                          negative=sum(c < 0 for c in cos),
                          cap_active=sum(c < 0 and r > 2 for c, r in zip(cos, ratios)),
                          cosine_median=median(cos) if cos else None,
                          cosine_min=min(cos, default=None), cosine_max=max(cos, default=None),
                          ratio_median=median(ratios) if ratios else None,
                          relative_sum_error=record["relative_sum_error"]))
    return groups, roles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tables = [[], []]
    for path in sorted(args.runs.glob("*/probe_*.json")):
        step = path.stem.removeprefix("probe_")
        if not step.isdecimal():
            continue
        data = json.loads(path.read_text(encoding="utf8"))
        for dest, rows in zip(tables, summarize(path.parent.name, int(step), data)):
            dest.extend(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("updates", "cosines"), tables):
        if not rows:
            raise ValueError(f"No {name} records under {args.runs}")
        with (args.out/f"a_{name}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: (r["run"], r["step"])))


if __name__ == "__main__":
    main()
