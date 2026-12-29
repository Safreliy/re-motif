"""Recompute published comparisons from aggregate scores. Standard library only."""
from pathlib import Path
import json
from math import exp, isclose, isfinite
from statistics import mean

HERE = Path(__file__).resolve().parent


def close(x, y, tolerance=1e-7):
    if not isclose(x, y, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{x} != {y}")


def require(predicate, label):
    if not predicate:
        raise ValueError(label)


def pct(a, b):
    return 100 * (a / b - 1)


def check_prior(data):
    panels = data["Q3"]["panels"]
    for panel in panels.values():
        close(exp(panel["candidate_nll"]), panel["candidate_ppl"])
        close(exp(panel["baseline_nll"]), panel["baseline_ppl"])
        close(pct(panel["candidate_ppl"], panel["baseline_ppl"]), panel["ppl_delta_pct"])
    close(panels["test"]["ppl_delta_pct"], -0.278876, 1e-6)
    cost = data["Q3"]["costs"]
    for key in ("repair_bytes", "macs", "total_bytes"):
        require(cost["shared"][key] == cost["private"][key], "Q3 " + key)
    s = data["S3"]["arms"]
    close(pct(s["shared"]["ppl"], s["private"]["ppl"]), data["S3"]["primary"]["delta_ppl_percent"])
    cost_key = "full_serialized_weight_payload_bytes"
    require(s["private"]["cost"][cost_key] - s["shared"]["cost"][cost_key] == 540, "S3 bytes")
    for panel in data["Q5"].values():
        shared, frozen = (panel["arms"][k] for k in ("shared", "frozen"))
        for arm in (shared, frozen):
            close(exp(mean(arm["nll_per_fit"])), arm["ppl"])
            require(arm["bytes"] == [152497504] * 3, "Q5 bytes")
        close(pct(shared["ppl"], frozen["ppl"]), panel["effect"]["ppl_pct"])
        require(all(x < y for x, y in zip(shared["nll_per_fit"], frozen["nll_per_fit"])), "Q5 direction")
    for usage in data["Q5_usage"].values():
        require(sum(usage["distinct_sites_per_atom_hist"].values()) == 512, "Q5 atoms")
        require(usage["useful_weights"] + usage["escape_weights"] == usage["covered_weights"], "Q5 coverage")
    print("Q3 / S3 / Q5 verified")


def check_q7(data):
    scores = data["runs"]
    n = data["tokens_per_seed"]
    count = 0
    for name, run in scores.items():
        seeds = run["seeds"]
        require(len(set(seeds)) == len(seeds) > 0, "seeds " + name)
        for key, arm in run["arms"].items():
            values = arm["nll_sum"]
            require(len(values) == len(seeds) and all(isfinite(v) and v > 0 for v in values), key)
            size = 1062525740 if name.startswith("w4") else 1118057516
            if name == "ps1" and key == "CE.tied_equal":
                size -= 36160
            require(arm["bytes"] == size, name + " " + key)
            count += len(values)

    def ppl(name, key):
        return exp(mean(scores[name]["arms"][key]["nll_sum"]) / n)

    def mixed(name, obj):
        return min(ppl(name, key) for key in scores[name]["arms"]
                   if key.startswith(obj + ".") and key.split(".")[1] in
                   {"constant_seed", "mixed", "fast_mixed", "nested_mixed"})

    pairs = [
        ("w1", "KD.within", -0.08466), ("w2", "KD.within", -0.07581),
        ("w3", "KD.within_base", -0.17491), ("l1", "KD.global_shared", -0.15138),
        ("l3", "KD.global_shared", -0.12375), ("abc-a-full", "KD.a_shared", -0.04002),
        ("abc-b-select", "KD.b_shared", -0.08627), ("abc-b-replica", "KD.b_shared", -0.10194),
        ("abc-c-full", "KD.c_dynamic", -0.00506),
        ("j1", "CE.post", -0.19879), ("ps1", "CE.post", -0.15970)]
    for name, key, expected in pairs:
        candidate, baseline = ppl(name, key), mixed(name, key.split(".")[0])
        delta = pct(candidate, baseline)
        close(delta, expected, 0.000006)
        print(f"{name:14s} {key:20s} {candidate:9.5f} vs {baseline:9.5f} {delta:+.5f}%")
    require(set(scores["j1"]["seeds"]).isdisjoint(scores["ps1"]["seeds"]), "CE seeds overlap")
    for name in ("j1", "ps1"):
        arms = scores[name]["arms"]
        close(mixed(name, "CE"), ppl(name, "CE.fast_mixed"))
        require(all(x < y for x, y in zip(arms["CE.post"]["nll_sum"],
                                         arms["CE.fast_mixed"]["nll_sum"])), "CE contrasts")
    close(pct(ppl("ps1", "CE.shared_post"), ppl("ps1", "CE.post")), 0.426089, 1e-6)
    close(pct(ppl("w4", "KD.within_base"), mixed("w4-early", "KD")), 0.063869, 1e-6)
    close(mixed("w5", "KD"), 28.49213535)
    print(f"{count} Q7 aggregate entries verified, including reused checkpoints")


if __name__ == "__main__":
    check_prior(json.loads((HERE / "evidence.json").read_bytes()))
    check_q7(json.loads((HERE / "q7.json").read_bytes()))
