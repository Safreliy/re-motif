"""Paired byte-LM comparison by article, with separate initialization variation.

Panel JSON: {"split_sha256": "...", "evaluations": [{"candidate": "full",
"seed": 25, "weight_sha256": "...", "docs": [{"sha256": "...",
"bytes": 4096, "nll_sum": 4352.0}]}]}.
Plan JSON: {"seeds": [25, 26, 27], "primary": ["full", "mid-tree"],
"secondary": [["full", "wide"]]}.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

# Two-sided 95% Student critical values, indexed by degrees of freedom 1..30.
T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)
BOOT_SEED = 26026
BOOT_REPEATS = 10000


def document_panel(panel, manifest):
    expected = {key: n - 1 for key, n in manifest["docs"]}
    if len(expected) != len(manifest["docs"]) or not expected:
        raise ValueError("Manifest document IDs must be unique and nonempty")
    if panel["split_sha256"] != manifest["sha256"]:
        raise ValueError("Panel split SHA differs from document manifest")
    evaluators = {}
    for evaluation in panel["evaluations"]:
        key = (evaluation["candidate"], evaluation["seed"])
        if key in evaluators:
            raise ValueError(f"Duplicate evaluation {key}")
        digest = evaluation["weight_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid weight SHA at {key}")
        docs = {}
        for row in evaluation["docs"]:
            doc = row["sha256"]
            value = row["nll_sum"]
            if doc in docs or row["bytes"] != expected.get(doc):
                raise ValueError(f"Missing, repeated or miscounted document {doc} at {key}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid NLL sum for {doc} at {key}")
            docs[doc] = value
        if docs.keys() != expected.keys():
            raise ValueError(f"Missing document at {key}")
        evaluators[key] = (docs, digest)
    return expected, evaluators


def bootstrap(doc_sums, doc_lengths, seed, repeats):
    rng = random.Random(seed)
    n = len(doc_sums)
    weights = set(doc_lengths)
    if len(weights) == 1:
        denom = sum(doc_lengths)
        draws = [sum(rng.choices(doc_sums, k=n)) / denom for _ in range(repeats)]
    else:
        samples = list(zip(doc_sums, doc_lengths))
        draws = []
        for _ in range(repeats):
            draw = rng.choices(samples, k=n)
            draws.append(sum(x for x, _ in draw) / sum(w for _, w in draw))
    return sorted(draws)


def compare(expected, evaluations, seeds, pair):
    if len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("A pair requires two different candidates")
    left, right = pair
    result = linear_contrast(expected, evaluations, seeds, {left: 1, right: -1})
    by_seed = {}
    for seed, row in result["starts"].items():
        by_seed[seed] = {
            "left_sha256": row["weight_sha256"][left], "right_sha256": row["weight_sha256"][right],
            "delta_nll": row["delta_nll"], "left_nll": row["nll"][left], "right_nll": row["nll"][right],
        }
    result.update({
        "pair": [left, right], "starts": by_seed,
        "left_nll": statistics.fmean(row["left_nll"] for row in by_seed.values()),
        "right_nll": statistics.fmean(row["right_nll"] for row in by_seed.values()),
        "delta_byte_ppl_percent": 100 * math.expm1(result["delta_nll"]),
    })
    return result


def linear_contrast(expected, evaluations, seeds, weights):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and unique")
    ids = list(expected)
    lengths = list(expected.values())
    total_bytes = sum(lengths)
    margins = []
    by_seed = {}
    for seed in seeds:
        runs = {candidate: evaluations[candidate, seed] for candidate in weights}
        sums = [sum(weight * runs[candidate][0][i] for candidate, weight in weights.items()) for i in ids]
        margins.append(sums)
        by_seed[seed] = {
            "weight_sha256": {candidate: run[1] for candidate, run in runs.items()},
            "nll": {candidate: sum(run[0][i] for i in ids) / total_bytes for candidate, run in runs.items()},
            "delta_nll": sum(sums) / total_bytes,
        }
    per_doc = [statistics.fmean(diffs) for diffs in zip(*margins)]
    overall = sum(per_doc) / total_bytes
    draws = bootstrap(per_doc, lengths, BOOT_SEED, BOOT_REPEATS)
    lo, hi = draws[BOOT_REPEATS * 25 // 1000], draws[BOOT_REPEATS * 975 // 1000 - 1]
    p_article = (1 + sum(abs(d - overall) >= abs(overall) for d in draws)) / (1 + len(draws))
    sample = [row["delta_nll"] for row in by_seed.values()]
    seed_sd = statistics.stdev(sample) if len(sample) > 1 else None
    seed_ci = None
    if len(sample) >= 3:
        # For >31 starts use the df=30 critical value conservatively.
        half_width = T95[min(len(sample) - 2, 29)] * seed_sd / math.sqrt(len(sample))
        seed_ci = [overall - half_width, overall + half_width]
    return {
        "weights": weights,
        "docs": len(ids),
        "bytes_per_start": total_bytes,
        "starts": by_seed,
        "delta_nll": overall,
        "article_ci95": [lo, hi],
        "article_p_two_sided": p_article,
        "seed_sd": seed_sd,
        "seed_t_ci95": seed_ci,
    }


def holm(rows):
    running = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: x["article_p_two_sided"])):
        running = max(running, min(1.0, (len(rows) - i) * row["article_p_two_sided"]))
        row["article_p_holm"] = running


def bind_frozen_panel(plan, freeze_sha, manifest, rows):
    split_sha = plan["data"]["test"]["sha256"]
    if split_sha != manifest["sha256"]:
        raise ValueError("Panel manifest disagrees with the frozen test SHA")
    checkpoint = {(run["candidate"], run["seed"]): run for run in plan["runs"]}
    candidate_seeds = plan.get("test_candidate_seeds") or {
        candidate: plan["seeds"] for candidate in plan["test_candidates"]
    }
    required = {(candidate, seed) for candidate, seeds in candidate_seeds.items() for seed in seeds}
    mode = plan.get("test_execution", "producer")
    if mode not in ("producer", "cpu_fp32"):
        raise ValueError("Unknown frozen test execution mode")
    received = set()
    for row in rows:
        key = (row["candidate"], row["seed"])
        if key in received or key not in required:
            raise ValueError(f"Unexpected or duplicate test score: {key}")
        run = checkpoint[key]
        if (row["weight_sha256"], row["log_sha256"], row["split_sha256"], row["freeze_sha256"]) != (
            run["weight_sha256"], run["log_sha256"], split_sha, freeze_sha
        ):
            raise ValueError(f"A test evaluation does not match the freeze: {key}")
        precision = "fp32" if mode == "cpu_fp32" else run["precision"]
        if row["precision"] != precision or row["step"] != run.get("target_steps", plan["target_steps"]):
            raise ValueError(f"Wrong precision or horizon for frozen test: {key}")
        if mode == "cpu_fp32" and row.get("device") != "cpu":
            raise ValueError(f"Wrong device for frozen CPU test: {key}")
        received.add(key)
    if required != received:
        raise ValueError(f"Missing test scores: {sorted(required - received)}")
    return {"split_sha256": split_sha, "evaluations": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("panel", type=Path, nargs="+", help="Panel JSON or frozen evaluator JSON receipts")
    args = parser.parse_args()
    raw_freeze = args.plan.read_bytes()
    plan, manifest = json.loads(raw_freeze), json.loads(args.manifest.read_bytes())
    if plan.get("protocol") == "mosaic26-equal-byte-freeze-r1":
        freeze_sha = hashlib.sha256(raw_freeze).hexdigest()
        if plan["artifacts"]["statistics"]["sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            raise ValueError("Statistical code SHA differs from the freeze")
        if plan["data"]["test"]["manifest_sha256"] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
            raise ValueError("Document manifest SHA differs from the freeze")
        rows = [json.loads(p.read_bytes()) for p in args.panel]
        if len(rows) == 1 and "evaluations" in rows[0]:
            rows = rows[0]["evaluations"]
        panel = bind_frozen_panel(plan, freeze_sha, manifest, rows)
    else:
        freeze_sha = None
        if len(args.panel) != 1:
            parser.error("Provide one aggregate score panel when no test freeze is supplied")
        panel = json.loads(args.panel[0].read_bytes())
    expected, evaluations = document_panel(panel, manifest)
    primary = compare(expected, evaluations, plan["seeds"], plan["primary"])
    expansion = None
    if plan.get("extension"):
        extended = plan["extension"]
        if extended["pair"] != plan["primary"]:
            raise ValueError("Extension differs from the frozen primary pair")
        expansion = {
            "additional_starts": compare(expected, evaluations, extended["seeds"], plan["primary"]),
            "all_starts": compare(expected, evaluations, [*plan["seeds"], *extended["seeds"]], plan["primary"]),
        }
    secondary = [compare(expected, evaluations, plan["seeds"], pair) for pair in plan["secondary"]]
    interaction = None
    if plan.get("tree_specialization_interaction"):
        interaction = linear_contrast(expected, evaluations, plan["seeds"],
                                      {"ab": 1, "tree": -1, "spec": -1, "mid": 1})
    holm(secondary if interaction is None else [*secondary, interaction])
    direct = []
    for pair in plan.get("direct", []):
        abc_budget, control_budget = pair["budget_by_arm"]
        direct.append({**pair, "analysis": compare(expected, evaluations, [pair["seed"]], pair["pair"]),
                       "budget_difference_percent": 100 * (abc_budget / control_budget - 1),
                       "confirmatory_seed_count": False})
    print(json.dumps({
        "split_sha256": panel["split_sha256"],
        "freeze_sha256": freeze_sha,
        "test_execution": plan.get("test_execution", "producer") if freeze_sha else None,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_repeats": BOOT_REPEATS,
        "confirmatory_seed_count": len(plan["seeds"]) >= 3,
        "primary": primary,
        "primary_extension": expansion,
        "secondary": secondary,
        "direct": direct,
        "tree_specialization_interaction": interaction,
    }, indent=2))


if __name__ == "__main__":
    main()
