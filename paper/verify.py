"""Recompute the two paper tables from compact, paired records. Standard library only."""

import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as stats

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("private", "scalar", "postvq")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def check(actual, expected, context):
    require(math.isclose(actual, expected, abs_tol=1e-9, rel_tol=1e-9),
            f"{context} got {actual}, expected {expected}")


def read_study(name):
    folder = ROOT / "experiments" / name
    seen = set()
    for line in (folder / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, rel = line.split("  ", 1)
        path = (folder / rel).resolve()
        require(folder in path.parents and rel not in seen, rel)
        seen.add(rel)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel)
    require("metrics.json" in seen, name)
    print(f"{name}: verified {len(seen)} files")
    return json.loads((folder / "metrics.json").read_bytes())


def paired_p(differences):
    """Exact one-sided randomization over signs of paired log-perplexity gains."""
    observed = sum(differences)
    signs = itertools.product((-1, 1), repeat=len(differences))
    extreme = sum(sum(x * y for x, y in zip(s, differences)) >= observed - 1e-12
                  for s in signs)
    return extreme / (2 ** len(differences))


def verify_q11(study):
    a = study["A"]
    require(len(a["runs"]) == 42 and len(a["cells"]) == 8, "Q11 run count")
    require(study["execution"]["completed"] == 94, "Q11 job count")
    require(all(r["bytes"] == 5479167 for r in a["runs"]), "Q11 byte budget")
    print("Table 1 | seconds | seeds | early | scalar | late | gains (%)")
    for cell in a["cells"]:
        horizon, rule, seeds = cell["horizon"], cell["rule"], cell["seeds"]
        rows = [r for r in a["runs"] if r["horizon"] == horizon]
        values = {(r["seed"], r["arm"]): r[rule] for r in rows}
        require(len(seeds) == (5 if horizon == 1200 else 3), "seed count")
        require(len(rows) == len(values) == 3 * len(seeds), "complete triples")
        ppl = {k: stats.geometric_mean(values[s, k] for s in seeds) for k in ARMS}
        for k in ARMS:
            check(ppl[k], cell["ppl"][k], (horizon, rule, k))
        gains = []
        tests = []
        for alt in ARMS[1:]:
            target = cell["comparisons"][alt]
            gains.append(100 * (1 - ppl["private"] / ppl[alt]))
            check(gains[-1], target["gain_pct"], alt)
            delta = [math.log(values[s, alt] / values[s, "private"]) for s in seeds]
            require(sum(x > 0 for x in delta) == target["wins"], alt)
            if horizon == 1200 and rule == "terminal":
                p = paired_p(delta)
                check(p, target["p"], alt)
                tests.append((p, alt))
        adjusted = 0.0
        for i, (p, alt) in enumerate(sorted(tests)):
            adjusted = max(adjusted, min(1, p * (len(tests) - i)))
            check(adjusted, cell["comparisons"][alt]["p_holm"], "Holm")
            check(adjusted, 0.0625, "primary contrast")
        if rule == "terminal":
            print(horizon, len(seeds), *(f"{x:.2f}" for x in [*ppl.values(), *gains]))
    rows = a["matched_dev"]
    require(len(rows) == 6, "matched dev")
    for seed in (32101, 32107):
        triple = [r for r in rows if r["seed"] == seed]
        require({r["arm"] for r in triple} == set(ARMS), "missing arm")
        require(len({(r["order_sha"], r["original_starts"]) for r in triple}) == 1,
                "batch order or token exposure differs")
        require(all(r["steps"] == 8192 and r["labels"] == 134217728 for r in triple),
                "matched step budget")
    print("Matched dev:", *(f"{stats.geometric_mean(r['dev_terminal'] for r in rows if r['arm'] == k):.2f}"
                            for k in ARMS))
    check(100 * (study["C"]["results"]["ind_ppl"] / study["C"]["results"]["norm_ppl"] - 1),
          study["C"]["results"]["delta_pct"], "Q11 Qwen")


def verify_s19(study):
    spec = study["canonical_export"]
    check(spec["patch_header_bytes"] + spec["index_payload_bytes"],
          spec["per_domain_patch_bytes"], "patch size")
    check(spec["base_bytes"] + 3 * spec["per_domain_patch_bytes"],
          spec["base_and_three_patches_bytes"], "three patches")
    b = study["B"]
    obs = {}
    for r in b["nll_by_seed_and_domain"]:
        key = (r["key"], r["scored_domain"])
        require(key not in obs, key)
        obs[key] = r["nll_sum"] / r["target_bytes"] / math.log(2)
        check(obs[key], r["bits_per_byte"], key)

    print("Table 2 | domain | base gain | full recovery (%) | low-rank gains at matched targets and time")
    for domain in ("pg_sql", "pg_ops", "brown"):
        table = []
        for budget, anchor in (("positions", 6144), ("seconds", 24)):
            ref = b["contrasts"][budget][domain]
            improvements = {}
            for arm in ("projected", "low_rank", "full", "ste"):
                gains = []
                for seed in (19301, 19307, 19313):
                    label = f"{budget}/{seed}/{domain}/{arm}/{anchor}"
                    gains.append(obs[f"base/{seed}", domain] - obs[label, domain])
                improvements[arm] = stats.mean(gains)
            gain = improvements["projected"]
            recovery = gain / improvements["full"]
            check(gain, ref["projected_vs_base"]["gain_bpb"], domain)
            check(recovery, ref["projected_vs_base"]["full_gain_recovery_pooled"], domain)
            for k in ("low_rank", "full", "ste"):
                check(gain - improvements[k], ref["projected_vs_" + k]["gain_bpb"], k)
            if budget == "positions":
                table.extend([f"{gain:.5f}", f"{100 * recovery:.2f}"])
            table.append(f"{gain - improvements['low_rank']:.5f}")
        print(domain, *table)

    for source, target in (("pg_ops", "pg_sql"), ("pg_sql", "pg_ops")):
        rows = b["selected_matrix_bpb"]["positions"].values()
        for arm in ("projected", "low_rank"):
            def average_gain(profile):
                return stats.mean(r["wt"][target] - r[profile + "/" + arm][target] for r in rows)
            print(f"Transfer {source} -> {target}, {arm}: "
                  f"{100 * average_gain(source) / average_gain(target):.1f}%")

    d = study["D"]["contrasts"]["pg_sql"]["positions"]
    check(d["address_minus_vq"]["delta_nll_per_token"] - d["vq_lora_minus_vq"]["delta_nll_per_token"],
          d["address_minus_vq_lora"]["delta_nll_per_token"], "S19 Qwen")


if __name__ == "__main__":
    verify_q11(read_study("Q11"))
    verify_s19(read_study("S19"))
    print("All checks passed.")
