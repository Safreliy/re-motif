"""Apply the predeclared Olala cal rule to matched candidate scopes."""
import argparse
import json
import math
import statistics
from pathlib import Path

from .freeze import write


def scope(plan, arm):
    return {entry["layer"]: frozenset(entry["expert_ids"]) for entry in plan["arms"][arm]}


def select(args):
    plan = json.loads(args.registry.read_bytes())
    evidence = json.loads(args.evidence.read_bytes())
    grid = json.loads(args.grid.read_bytes())
    if plan["split"] != "cal":
        raise ValueError("Selection requires the new cal documents")
    baseline = evidence["native"]
    groups = {}
    for row in grid["matched_candidates"]:
        shared, private = row["shared"], row["private"]
        a, b = evidence[shared], evidence[private]
        if a["tokens"] != baseline["tokens"] or b["tokens"] != baseline["tokens"]:
            raise ValueError("Contrasts require equal scored text")
        selected = scope(plan, shared)
        if selected != scope(plan, private) or not selected:
            raise ValueError("Shared and private must replace exactly the same experts")
        cap_error = abs(a["patch_file_bytes"] - b["patch_file_bytes"]) / a["patch_file_bytes"]
        if cap_error > 0.01:
            raise ValueError(f"{shared} and {private} are outside the 1% physical byte tolerance")
        delta = (a["nll_sum"] - baseline["nll_sum"]) / a["tokens"]
        group = groups.setdefault(row["id"], {"scope": selected, "starts": {}})
        if group["scope"] != selected:
            raise ValueError(f"Different expert sets across starts of {row['id']}")
        seed = str(row["seed"])
        if seed in group["starts"]:
            raise ValueError(f"Repeated start of {row['id']}")
        group["starts"][seed] = dict(shared=shared, private=private, cal_delta_nll=delta,
                                      byte_gap=cap_error, file_bytes=a["patch_file_bytes"])
    rows = []
    for name, group in groups.items():
        starts = group["starts"]
        selected = group["scope"]
        mean_delta = statistics.fmean(start["cal_delta_nll"] for start in starts.values())
        mean_bytes = statistics.fmean(start["file_bytes"] for start in starts.values())
        rows.append(dict(id=name, starts=starts, experts=sum(map(len, selected.values())),
                         layers=sorted(selected), cal_delta_nll=mean_delta, file_bytes=mean_bytes,
                         passed=mean_delta <= math.log1p(0.005)))
    if not rows:
        raise ValueError("No matching shared/private scope was scored")
    eligible = [row for row in rows if row["passed"]]
    chosen = min(eligible or rows, key=lambda row: (-row["experts"], row["cal_delta_nll"],
                                                  row["file_bytes"], row["id"]))
    contrasts = {
        "shared-private": {"primary": True, "pairs": {
            seed: [row["shared"], row["private"]] for seed, row in chosen["starts"].items()
        }},
        "shared-native": {"pairs": {
            seed: [row["shared"], "native"] for seed, row in chosen["starts"].items()
        }},
    }
    contrasts.update(grid.get("secondary_contrasts", {}))
    arms = {"native"}
    for row in contrasts.values():
        if "coefficients" in row:
            for terms in row["coefficients"].values():
                arms.update(terms)
        else:
            for pair in row["pairs"].values():
                arms.update(pair)
    absent = arms - evidence.keys()
    if absent:
        raise ValueError(f"Uncalibrated test arms: {sorted(absent)}")
    output = dict(
        candidate_rule="Maximize matched expert coverage with cal ΔNLL <= ln(1.005). "
                       "Use mean NLL over paired starts. Tie-break by NLL, physical bytes and candidate ID. "
                       "If none passes, freeze largest matched scope as a failed-cal diagnostic.",
        primary_contrast="shared-private", contrast_table=contrasts, arms=sorted(arms),
        calibration_table=rows, selected=chosen, acceptable_cal_scope_found=bool(eligible),
    )
    write(args.output, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    select(parser.parse_args())


if __name__ == "__main__":
    main()
