"""Recompute Q12 and S20 comparisons from their public aggregate tables."""

import json
import math
from pathlib import Path
from statistics import mean


EXPERIMENTS = Path(__file__).resolve().parent.parent


def read(name):
    return json.loads((EXPERIMENTS / name / "metrics.json").read_bytes())


def close(actual, expected, label, *, abs_tol=1e-8):
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=abs_tol):
        raise ValueError(f"{label}: {actual:.10f} != {expected:.10f}")


def q12():
    result = read("Q12")
    for budget, comparison in result["training_dev"]["terminal"].items():
        early, late = comparison["E"], comparison["L"]
        close(mean(early["per_seed"]), early["mean"], budget)
        close(mean(late["per_seed"]), late["mean"], budget)
        split = list(zip(early["per_seed"], late["per_seed"], strict=True))
        delta = mean(a - b for a, b in split)
        close(delta, comparison["E-L"]["mean"], budget)
        scalar = f"{comparison['S']['mean']:.5f}" if "S" in comparison else "—"
        print(f"{budget:>6} E {early['mean']:.5f}, L {late['mean']:.5f}, S {scalar}, "
              f"E-L {delta:+.5f}, E wins {sum(a < b for a, b in split)}/{len(split)}")
    qwen = result["qwen_gpu_dev"]["arms"]["time"]
    for name in ("pg_sql", "pg_ops"):
        address = qwen["address"]["nll_nats_per_token"][name]
        lowrank = qwen["vq_lora"]["nll_nats_per_token"][name]
        print(f"GPU Qwen3 {name}: {address:.5f} versus {lowrank:.5f} "
              f"({math.expm1(address - lowrank) * 100:+.2f}% perplexity)")
    ctl = result["geometry_optimizer_dev"]
    h123 = [row for row in ctl["rows"] if row["arm"] == "H123" and row["steps"] == 2048]
    early = [row for row in ctl["original_control_rows"] if row["arm"] == "E" and row["steps"] == 2048]
    if sorted(row["seed"] for row in h123) != sorted(row["seed"] for row in early):
        raise ValueError("Mismatched optimizer seeds in the 2048-update pilot")
    print(f"Q12 optimizer dev: H123 {mean(r['dev_nll_nats_per_token'] for r in h123):.5f} "
          f"versus E {mean(r['dev_nll'] for r in early):.5f}")
    share = result["shared_bank_dev"]
    diff = share["comparisons"]["D_SHARED-D_CLONE"]["delta_nll_per_raw_token"]
    print(f"Q12 shared-bank development: {1-share['shared_export_bytes']/share['private_export_bytes']:.2%} "
          f"fewer file bytes, {diff:+.5f} NLL")
    b = result["primary_b"]
    if len(b["recovered_first_seed"]) != 4 or b["complete_pairs_available"] != 0 or b["held_effect"] is not None:
        raise ValueError("Q12 B receipt requires four recovered files, zero complete pairs and a missing effect")
    print(f"Q12 recovery: {sum(b['recovery_seconds'].values()):.3f} executor seconds")


def cell_difference(block, first, second):
    a, b = block["cells"][first], block["cells"][second]
    differences = [x - y for x, y in zip(a["per_seed_bpb"], b["per_seed_bpb"], strict=True)]
    close(mean(a["per_seed_bpb"]), a["mean_bpb"], first)
    close(mean(b["per_seed_bpb"]), b["mean_bpb"], second)
    return differences


def s20():
    result = read("S20")
    ops = result["postgresql_ops_primary_held"]
    second = result["secondary_held"]
    sql, retention = second["pg_sql->pg_sql"], second["pg_ops->wt"]
    timed = result["postgresql_ops_12_second_held"]
    for test, name in ((ops, "PG Ops"), (sql, "PG SQL"), (retention, "WikiText after PG Ops"), (timed, "PG Ops at 12s")):
        for role in ("early_reset", "late_reset"):
            patches = (f"{role}:lowrank", f"{role}:address")
            deltas = cell_difference(test, *patches)
            label = f"{role}:lowrank-address"
            official = test["contrasts"][label]
            close(mean(deltas), official["mean_bpb"], label)
            print(f"S20 {name}, {role}: address {test['cells'][patches[1]]['mean_bpb']:.5f}, "
                  f"low-rank {test['cells'][patches[0]]['mean_bpb']:.5f}, low-rank minus address {mean(deltas):+.5f}")
    early = cell_difference(ops, "early_reset:lowrank", "early_reset:address")
    late = cell_difference(ops, "late_reset:lowrank", "late_reset:address")
    interaction = [e - l for e, l in zip(early, late, strict=True)]
    official = ops["contrasts"]["interaction"]
    if len(interaction) != 8 or min(interaction) <= 0:
        raise ValueError("Expected eight positive paired interactions")
    close(mean(interaction), official["mean_bpb"], "PG Ops interaction")
    lower, upper = official["ci95_seed_and_cluster"]
    print(f"S20 PG Ops interaction {mean(interaction):+.6f} [{lower:+.6f}, {upper:+.6f}]")
    qwen = result["cpu_qwen_held"]["pg_ops/short"]
    cells = qwen["estimates"]
    control = qwen["contrasts"]["two/lowrank_minus_address"]
    differences = [cells[f"two/lowrank/{seed}"] - cells[f"two/address/{seed}"] for seed in control["per_seed"]]
    for key, actual in zip(control["per_seed"], differences, strict=True):
        close(actual, control["per_seed"][key], "Qwen3 short PG Ops")
    close(mean(differences), control["estimate"], "Qwen3 two-layer difference")
    print(f"S20 two-layer Qwen3 low-rank minus address {mean(differences):+.5f} nats per token")
    pilot = result["cpu_optimizer_dev"]
    geo = pilot["geometry"]["geo_all"]
    early = mean(row["early_bpb"] for row in geo)
    late = mean(row["late_bpb"] for row in geo)
    combined = mean(row["treatment_bpb"] for row in geo)
    print(f"S20 geometry optimizer: E {early:.5f}, H123 {combined:.5f}, L {late:.5f}, "
          f"gap reduction {(early-combined)/(early-late):.2%}")
    hist = {
        role: mean(row["treatment_bpb"] for row in pilot["historical_adamw"] if row["arm"] == role)
        for role in ("early_reset", "late_reset")
    }
    print(f"S20 historical AdamW gap {hist['early_reset']-hist['late_reset']:.5f} bpb")


if __name__ == "__main__":
    q12()
    s20()
