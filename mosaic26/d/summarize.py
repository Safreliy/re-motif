"""Summarize paired Olala PPL and storage from completed 36-layer receipts."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics


def read_run(path):
    lines = [json.loads(line) for line in path.read_bytes().splitlines()]
    run = lines[-1]
    layers = [row for row in lines if "layer" in row]
    if run.get("status") != "complete" or [row["layer"] for row in layers] != list(range(36)):
        raise ValueError(f"Incomplete or unordered full-model run {path}")
    docs = {}
    for row in lines:
        if "doc_id" in row:
            if row["doc_id"] in docs:
                raise ValueError(f"Duplicate document in {path}")
            docs[row["doc_id"]] = (row["tokens"], row["nll_sum"])
    if (sum(tokens for tokens, _ in docs.values()) != run["tokens"] or
            not math.isclose(sum(nll for _, nll in docs.values()), run["nll_sum"], rel_tol=1e-12)):
        raise ValueError(f"Document sums differ from the run total {path}")
    peaks = [row["peak_allocated_bytes"] for row in layers if row["peak_allocated_bytes"] is not None]
    peaks.extend(row["load_peak_allocated_bytes"] for row in layers
                 if row.get("load_peak_allocated_bytes") is not None)
    for key in ("embedding_peak_allocated_bytes", "final_peak_allocated_bytes"):
        if run.get(key) is not None:
            peaks.append(run[key])
    patched = {
        row["layer"]: {
            "route_fraction": row["patched_slots"] / sum(row["route_counts"]),
            "live_experts": sum(count > 0 for count in row["route_counts"]),
            "packed_bytes": row["packed_bytes"],
            "retained_bf16_bytes": row["native_expert_tensor_bytes"],
            "forward_seconds": row["forward_seconds"],
        }
        for row in layers if row["removed_bf16_bytes"]
    }
    memory = {"max_allocated_bytes": max(peaks) if peaks else None,
              "includes_layer_load_transients": all("load_peak_allocated_bytes" in row for row in layers),
              "patched_layers": patched,
              "forward_seconds": sum(row["forward_seconds"] for row in layers)}
    return lines[0], run, docs, memory


def bootstrap(paired, repetitions):
    rng = random.Random(261035)
    docs = len(paired)
    values = []
    for _ in range(repetitions):
        sample = [paired[rng.randrange(docs)] for _ in range(docs)]
        values.append(sum(diff for _, diff in sample) / sum(count for count, _ in sample))
    values.sort()
    return [values[int((repetitions - 1) * fraction)] for fraction in (0.025, 0.975)]


def sign_flip(paired, repetitions):
    rng = random.Random(261036)
    differences = [diff for _, diff in paired]
    absolute = abs(sum(differences))
    extremes = 0
    for _ in range(repetitions):
        signed = sum(diff if rng.getrandbits(1) else -diff for diff in differences)
        extremes += abs(signed) >= absolute
    return (extremes + 1) / (repetitions + 1)


def linear_comparison(runs, coefficients, repetitions):
    all_docs = None
    by_seed = {}
    for seed, terms in coefficients.items():
        if sum(terms.values()) != 0:
            raise ValueError("A contrast must sum to zero")
        reference = next(iter(terms))
        meta, _, baseline, _ = runs[reference]
        tokens = {doc: row[0] for doc, row in baseline.items()}
        for name in terms:
            other_meta, _, docs, _ = runs[name]
            for key in ("split", "metric", "documents_sha256", "header_sha256"):
                if meta[key] != other_meta[key]:
                    raise ValueError(f"Different inputs on a paired contrast: {key}")
            if tokens != {doc: row[0] for doc, row in docs.items()}:
                raise ValueError("The pair did not score the same documents and token counts")
        if all_docs is None:
            all_docs = tokens
        elif tokens != all_docs:
            raise ValueError("The starts did not score the same documents")
        by_seed[seed] = {doc: sum(weight * runs[name][2][doc][1] for name, weight in terms.items())
                         for doc in tokens}
    total = sum(all_docs.values())
    differences = [(tokens, statistics.fmean(by_seed[seed][doc] for seed in by_seed))
                   for doc, tokens in sorted(all_docs.items())]
    delta = sum(diff for _, diff in differences) / total
    interval = bootstrap(differences, repetitions)
    seeds = {seed: sum(docs.values()) / total for seed, docs in by_seed.items()}
    sd = statistics.stdev(seeds.values()) if len(seeds) > 1 else None
    return dict(delta_nll=delta, ci95_documents=interval, delta_ppl_percent=100 * math.expm1(delta),
                ci95_ppl_percent=[100 * math.expm1(bound) for bound in interval],
                paired_seed_delta_nll=seeds, seed_stdev=sd, disagreement_p=sign_flip(differences, repetitions),
                documents=len(differences), tokens=total)


def summarize(args):
    runs = {path.stem: read_run(path) for path in args.runs}
    comparisons = json.loads(args.comparisons.read_bytes())
    contrasts = {}
    for name, spec in comparisons.items():
        if "coefficients" in spec:
            weights = spec["coefficients"]
        else:
            weights = {seed: {first: 1, second: -1} for seed, (first, second) in spec["pairs"].items()}
        contrasts[name] = linear_comparison(runs, weights, args.repetitions)
    secondary = sorted((name for name, spec in comparisons.items() if not spec.get("primary")),
                       key=lambda name: contrasts[name]["disagreement_p"])
    last = 0.0
    for rank, name in enumerate(secondary):
        adjusted = min(1.0, contrasts[name]["disagreement_p"] * (len(secondary) - rank))
        last = max(last, adjusted)
        contrasts[name]["holm_p"] = last
    return {"runs": {name: {**run, **memory} for name, (_, run, _, memory) in runs.items()},
            "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--repetitions", type=int, default=10000)
    args = parser.parse_args()
    print(json.dumps(summarize(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
