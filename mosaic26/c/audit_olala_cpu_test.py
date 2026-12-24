"""Recompute both Olala contrast tables from an authorized CPU panel and check D's aggregates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import stdev

ANALYSIS_SHA = "2bf080f8ddd85b9d71a3ed0ec067a561855081f02e891057ff9bc014dc52e538"
D_SUMMARY_SHA = "1fcea65c2426f4bc5eb751aef29d9e21880ec2a414905e006e59ed61230f3fa4"
METRIC = "nll_target_tokens_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, label):
    if not condition:
        raise ValueError(label)


def load(path, expected):
    check(digest(path) == expected, f"SHA mismatch for {path.name}")
    return json.loads(path.read_bytes())


def read_scores(path, expected, arm, identity, document_order, targets):
    check(digest(path) == expected, f"Score SHA mismatch for {arm}")
    header, *body, final = [json.loads(row) for row in path.read_bytes().splitlines()]
    layers = [row["layer"] for row in body if "layer" in row]
    scores = [row for row in body if "doc_id" in row]
    check(
        layers == list(range(36)) and len(scores) + 36 == len(body)
        and header["arm"] == final["arm"] == arm and final["status"] == "complete"
        and header["device"] == "cpu" and header["split"] == "test" and header["metric"] == METRIC
        and header["tiled"] and header["cpu_shared_panel"]
        and header["torch"] == identity["runtime"]
        and all(header[key] == identity[key] for key in
                ("header_sha256", "plan_sha256", "documents_sha256")),
        f"Invalid score header or layer records for {arm}",
    )
    check(
        [row["doc_id"] for row in scores] == document_order
        and all(row["arm"] == arm and row["tokens"] == targets and math.isfinite(row["nll_sum"])
                for row in scores),
        f"Article pairing or target count mismatch for {arm}",
    )
    nll_totals = [row["nll_sum"] for row in scores]
    check(
        final["tokens"] == len(scores) * targets
        and math.isclose(final["nll_sum"], math.fsum(nll_totals), rel_tol=1e-12)
        and math.isclose(final["ppl"], math.exp(final["nll_sum"] / final["tokens"]), rel_tol=1e-12),
        f"Invalid run totals for {arm}",
    )
    aggregate = {key: final[key] for key in (
        "nll_sum", "tokens", "ppl", "modeled_file_bytes", "replaced_native_bytes", "patch_file_bytes"
    )}
    return nll_totals, aggregate


def contrast(spec, scores, targets, samples, signs, percentiles):
    terms = spec["coefficients"] if "coefficients" in spec else {
        seed: {pair[0]: 1, pair[1]: -1} for seed, pair in spec["pairs"].items()
    }
    count = len(next(iter(scores.values())))
    check(terms and all(sum(weights.values()) == 0 for weights in terms.values()),
          "Contrast weights must sum to zero")
    differences = {
        seed: [sum(weight * scores[arm][i] for arm, weight in weights.items()) for i in range(count)]
        for seed, weights in terms.items()
    }
    pooled = [math.fsum(values) / len(differences) for values in zip(*differences.values(), strict=True)]
    denominator = count * targets
    observed = sum(pooled)
    draws = sorted(sum(pooled[i] for i in sample) / denominator for sample in samples)
    bounds = [draws[int((len(draws) - 1) * p)] for p in percentiles]
    extreme = sum(abs(sum(value if sign else -value for value, sign in zip(pooled, row, strict=True)))
                  >= abs(observed) for row in signs)
    per_seed = {seed: sum(values) / denominator for seed, values in differences.items()}
    delta = observed / denominator
    return dict(delta_nll=delta, ci95_documents=bounds, delta_ppl_percent=100 * math.expm1(delta),
                ci95_ppl_percent=[100 * math.expm1(bound) for bound in bounds],
                paired_seed_delta_nll=per_seed,
                seed_stdev=stdev(per_seed.values()) if len(per_seed) > 1 else None,
                disagreement_p=(extreme + 1) / (len(signs) + 1), documents=count, tokens=denominator)


def calculate(selections, scores, analysis, targets):
    doc_count = len(next(iter(scores.values())))
    bootstrap = analysis["document_bootstrap"]
    permutation = analysis["secondary_multiplicity"]
    resample = random.Random(bootstrap["seed"])
    sign_flip = random.Random(permutation["seed"])
    samples = [tuple(resample.randrange(doc_count) for _ in range(doc_count))
               for _ in range(bootstrap["replicates"])]
    signs = [tuple(sign_flip.getrandbits(1) for _ in range(doc_count))
             for _ in range(permutation["replicates"])]
    families = {}
    for family, selection in selections.items():
        table = selection["contrast_table"]
        rows = {key: contrast(spec, scores, targets, samples, signs, bootstrap["percentiles"])
                for key, spec in table.items()}
        secondary = sorted((key for key in table if not table[key].get("primary")),
                           key=lambda key: rows[key]["disagreement_p"])
        adjusted = 0.0
        for remaining, key in zip(range(len(secondary), 0, -1), secondary, strict=True):
            adjusted = max(adjusted, min(1.0, remaining * rows[key]["disagreement_p"]))
            rows[key]["holm_p"] = adjusted
        families[family] = dict(primary_contrast=selection["primary_contrast"], contrasts=rows)
    return families


def compare(first, second):
    if isinstance(first, dict):
        check(first.keys() == second.keys(), "Aggregate fields differ")
        return max((compare(first[key], second[key]) for key in first), default=0.0)
    if isinstance(first, list):
        check(len(first) == len(second), "Aggregate vector lengths differ")
        return max((compare(left, right) for left, right in zip(first, second)), default=0.0)
    if type(first) is float:
        check(type(second) in (int, float) and math.isclose(first, second, rel_tol=0, abs_tol=1e-12),
              "Aggregate numerical disagreement")
        return abs(first - second)
    check(type(first) is type(second) and first == second, "Aggregate values differ")
    return 0.0


def audit(args):
    analysis = load(args.analysis_lock, ANALYSIS_SHA)
    release = load(args.release, args.release_sha)
    binding = load(args.binding, args.binding_sha)
    panel = load(args.run_dir / "cpu-panel-receipt.json", args.receipt_sha)
    selections = {}
    for family, path in (("native", args.native_selection), ("a", args.a_selection)):
        expected = analysis["files_sha256"][f"mosaic26/d/results/selection-{family}.json"]
        check(release["selections"][f"{family}_sha256"] == expected, "Selection freeze differs")
        selections[family] = load(path, expected)
    expected_order = list(selections["native"]["arms"]) + [
        arm for arm in selections["a"]["arms"] if arm != "native"
    ]
    identity = panel["identity"]
    check(
        release["operator"] == "C" and release["status"] == "approved_local_cpu"
        and binding["release_sha256"] == args.release_sha and panel["status"] == "complete"
        and identity["test_binding"] == dict(release_sha256=args.release_sha, binding_sha256=args.binding_sha)
        and identity["device"] == "cpu" and identity["tiled"] and identity["threads"] == 2
        and identity["runtime"] == release["execution"]["torch"]
        and identity["model_header_sha256"] == binding["header_sha256"]
        and identity.get("metric", METRIC) == binding["metric"] == METRIC
        and all(identity[key] == binding[key] for key in ("plan_sha256", "documents_sha256"))
        and identity["panel_sha256"] == release["code_sha256"]["mosaic26/d/cpu_panel.py"]
        and expected_order == release["arm_order"] == list(panel["outputs_sha256"])
        and len(set(expected_order)) == 22,
        "Panel identity, execution or arm order differs from the approved release",
    )
    documents = load(args.documents, binding["documents_sha256"])
    test = release["test"]
    windows = documents["windows"]
    ids = [window["doc_id"] for window in windows]
    targets = test["prefix_tokens"] - test["score_from"]
    check(
        documents["split"] == "test" and documents["source_sha256"] == test["source_sha256"]
        and documents["manifest_sha256"] == test["manifest_sha256"]
        and documents["tokenizer_sha256"] == test["tokenizer_sha256"]
        and len(ids) == len(set(ids)) == test["documents"] == 24
        and test["targets"] == len(ids) * targets == 3048
        and all(len(window["tokens"]) == test["prefix_tokens"]
                and window["score_from"] == test["score_from"] for window in windows),
        "Scoring windows differ from the approved geometry or source",
    )
    sorted_indices = sorted(range(len(ids)), key=ids.__getitem__)
    scores, runs = {}, {}
    for arm in expected_order:
        totals, runs[arm] = read_scores(args.run_dir / f"{arm}.jsonl", panel["outputs_sha256"][arm],
                                        arm, dict(identity, header_sha256=binding["header_sha256"]),
                                        ids, targets)
        scores[arm] = [totals[i] for i in sorted_indices]
    families = calculate(selections, scores, analysis, targets)
    reference = load(args.d_summary, args.d_summary_sha)
    check(
        reference["summarizer_sha256"] == D_SUMMARY_SHA
        and reference["release_sha256"] == args.release_sha
        and reference["binding_sha256"] == args.binding_sha
        and reference["panel_receipt_sha256"] == args.receipt_sha
        and reference["analysis_lock_sha256"] == ANALYSIS_SHA
        and reference["arm_order"] == expected_order
        and reference["windows_sha256"] == binding["documents_sha256"]
        and reference["plan_sha256"] == binding["plan_sha256"],
        "D summary does not refer to the same sealed panel or code",
    )
    discrepancy = max(compare(runs, reference["runs"]), compare(families, reference["families"]))
    return {
        "schema": "mosaic26-olala-cpu-test-independent-audit-v1",
        "release_sha256": args.release_sha,
        "binding_sha256": args.binding_sha,
        "panel_receipt_sha256": args.receipt_sha,
        "d_summary_sha256": args.d_summary_sha,
        "d_code_sha256": D_SUMMARY_SHA,
        "c_code_sha256": digest(Path(__file__)),
        "analysis_lock_sha256": ANALYSIS_SHA,
        "conditions": len(expected_order),
        "documents": len(ids),
        "targets_per_condition": test["targets"],
        "contrasts": sum(len(group["contrasts"]) for group in families.values()),
        "max_absolute_aggregate_difference": discrepancy,
        "families": families,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "release", "binding", "documents", "analysis-lock",
                 "native-selection", "a-selection", "d-summary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("release-sha", "binding-sha", "receipt-sha", "d-summary-sha"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    result = audit(args)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(digest(args.output))


if __name__ == "__main__":
    main()
