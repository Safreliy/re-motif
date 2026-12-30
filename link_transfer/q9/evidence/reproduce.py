"""Recompute NLL, PPL, paired article intervals, byte ledgers and training costs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
Q9_LAYERS = (0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 26, 27)
COMPARISONS = (
    ("q8_l4_96", "select", "mixed", ("private",), 60, 262090, 3),
    ("q8_l8_768", "select", "mixed", ("private",), 60, 262090, 3),
    ("q9_l8_screen", "inner_full", "norm", ("private", "shared"), 55, 175952, 2),
    ("q9_l12_screen", "inner_full", "norm", ("private", "shared"), 55, 175952, 2),
    ("q9_final", "confirm", "norm", ("private",), 51, 219802, 3),
    ("q9_final", "select", "norm", ("private",), 60, 262090, 3),
)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def csv_rows(filename, expected_digest):
    path = ROOT / filename
    require(sha256(path.read_bytes()).hexdigest() == expected_digest, filename)
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def load_evidence(provenance):
    documents = defaultdict(dict)
    for row in csv_rows("documents.csv", provenance["sha256"]["documents.csv"]):
        n = int(row["token_count"])
        s = float(row["nll_sum"])
        doc = int(row["document_id"])
        require(n > 0 and math.isfinite(s) and s > 0, "Invalid article sum")
        matrix = documents[row["series"], row["panel"]]
        series = matrix.setdefault((int(row["seed"]), row["arm"]), {})
        require(doc not in series, "Duplicate article")
        series[doc] = (n, s)
    runs = {}
    for row in csv_rows("runs.csv", provenance["sha256"]["runs.csv"]):
        key = (row["series"], int(row["seed"]), row["arm"])
        require(key not in runs, "Duplicate run")
        for field in (
            "layers", "steps", "checkpoint", "train_tokens", "full_bytes",
            "untouched_bytes", "header_bytes", "changed_bytes", "model_elements",
            "vq_replaced_elements", "vq_shared_elements", "index_bytes", "bank_bytes",
            "coeff_bytes", "local_transform_bytes",
        ):
            row[field] = int(row[field])
        for field in ("train_s", "fit_s", "ready_s", "wall_s"):
            row[field] = float(row[field]) if row[field] else None
        require(
            row["full_bytes"] == row["untouched_bytes"] + row["header_bytes"] + row["changed_bytes"],
            "Invalid byte ledger",
        )
        require(row["steps"] >= row["checkpoint"] and row["steps"] > 0, "Invalid step count")
        require(0 <= row["vq_shared_elements"] <= row["vq_replaced_elements"] <= row["model_elements"], "Invalid physical coverage")
        require(row["source_sha256"] in provenance["receipts"], "Unknown receipt")
        if row["series"].startswith("q9_"):
            require(285 <= row["fit_s"] <= 300, "Fit time outside T300 corridor")
        if row["series"] == "q9_final":
            require(tuple(map(int, row["layer_ids"].split(","))) == Q9_LAYERS, "Changed final layer scope")
        runs[key] = row
    bound = {(group, seed, arm) for (group, _), matrix in documents.items() for seed, arm in matrix}
    require(bound == runs.keys(), "Unbound article or run")
    return documents, runs


def receipt_from_archive(archive, provenance, project, digest):
    source = provenance["receipts"][digest]
    require(source["archive"] == project, "Unexpected archive")
    raw = archive.read(source["member"])
    require(sha256(raw).hexdigest() == digest, "Source receipt SHA-256")
    envelope = json.loads(raw)
    payload = envelope["payload"]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    require(sha256(encoded).hexdigest() == envelope["sha256"], "Source payload SHA-256")
    return payload


def verify_archive(path, project, provenance, documents, runs):
    with ZipFile(path) as archive:
        require(archive.comment.decode("ascii") == provenance["sources"][project], "Source revision")
        for (group, seed, arm), run in runs.items():
            if group.split("_")[0].upper() != project:
                continue
            payload = receipt_from_archive(archive, provenance, project, run["source_sha256"])
            require(payload["cfg"]["seed"] == seed and payload["arm"] == run["source_arm"], "Source identity")
            require(payload["ledger"]["bytes"] == run["full_bytes"], "Source byte ledger")
            require(payload["ledger"]["sha256"] == run["student_sha256"], "Source student digest")
            require(payload["updates"] == run["steps"] and payload["train_s"] == run["train_s"], "Source fit usage")
            for (src_group, panel), matrix in documents.items():
                if src_group != group:
                    continue
                data = payload if panel == "select" else payload[panel]
                sums = {row["id"]: (row["n_tokens"], row["nll_sum"]) for row in data["articles"]}
                require(sums == matrix[seed, arm], "Source numerical article data")


def ratio_percent(delta):
    return 100 * math.expm1(delta)


def paired_draws(mean_delta, counts, rng, draws):
    # One set of resampled articles applies to every paired seed.
    result = np.empty(draws)
    probs = np.full(len(counts), 1 / len(counts))
    for start in range(0, draws, 2000):
        batch = result[start:start + 2000]
        w = rng.multinomial(len(counts), probs, size=len(batch))
        batch[:] = (w @ mean_delta) / (w @ counts)
    return result


def relative_stats(a, b, counts, rng, draws, alpha=None):
    diff = a - b
    delta = float((diff.sum(axis=1) / counts.sum()).mean())
    boot = paired_draws(diff.mean(axis=0), counts, rng, draws)
    if alpha is not None:
        upper = float(np.quantile(boot, 1 - alpha, method="higher"))
        return delta, [ratio_percent(upper)]
    bounds = np.quantile(boot, [.025, .975])
    return delta, [ratio_percent(float(x)) for x in bounds]


def compare(documents, runs, registered):
    final_rng = np.random.Generator(np.random.PCG64(registered["rng"]))
    history_rng = np.random.default_rng(88349)
    fit_draws = 50000
    print("Series | Panel | Control | Candidate | PPL control | PPL candidate | ΔPPL % | CI bound(s) % | Δ bytes | fit s control / candidate | mean updates")
    for group, panel, control, variants, n_docs, n_tokens, n_seeds in COMPARISONS:
        group_docs = documents[group, panel]
        seeds = sorted({seed for seed, _ in group_docs})
        require(len(seeds) == n_seeds, "Wrong number of seeds")
        ids = sorted(group_docs[seeds[0], control])
        counts_table = {i: group_docs[seeds[0], control][i][0] for i in ids}
        counts = np.array(list(counts_table.values()), dtype=np.float64)
        require(len(ids) == n_docs and counts.sum() == n_tokens, "Wrong coverage")
        require(len(group_docs) == len(seeds) * (1 + len(variants)), "Unexpected extra observations")

        def matrix(arm):
            values = []
            for seed in seeds:
                articles = group_docs[seed, arm]
                require({i: v[0] for i, v in articles.items()} == counts_table, "Unpaired article labels")
                values.append([articles[i][1] for i in ids])
            return np.array(values, dtype=np.float64)

        baseline = matrix(control)
        ppl_base = math.exp(baseline.sum(axis=1).mean() / n_tokens)
        for arm in variants:
            test = matrix(arm)
            ppl = math.exp(test.sum(axis=1).mean() / n_tokens)
            if group == "q9_final":
                require(seeds == registered["seeds"], "Wrong registered seed")
                delta, bounds = relative_stats(
                    test, baseline, counts, final_rng, registered["draws"], .05 / registered["family"]
                )
                panel_ref = registered["panels"][panel]
                official = panel_ref["contrasts"][0]
                predictions = [
                    (delta, official["delta_nll"]),
                    (bounds[0], 100 * official["upper_relative_ppl"]),
                    (ppl, panel_ref["pooled_ppl"]["arm0"]),
                    (ppl_base, panel_ref["pooled_ppl"]["arm1"]),
                ]
                require(all(math.isclose(a, b, rel_tol=0, abs_tol=1e-10) for a, b in predictions),
                        "Registered comparison does not reproduce")
            else:
                delta, bounds = relative_stats(test, baseline, counts, history_rng, fit_draws)
            r_base = [runs[group, seed, control] for seed in seeds]
            r_test = [runs[group, seed, arm] for seed in seeds]
            byte_deltas = {p["full_bytes"] - q["full_bytes"] for p, q in zip(r_test, r_base)}
            delta_bytes = "/".join(str(n) for n in sorted(byte_deltas))
            # Q8 did not record the same fit timer. Display pure training seconds for Q8.
            clock = "train_s" if group.startswith("q8_") else "fit_s"
            time = " / ".join(f"{mean(r[clock] for r in rows):.2f}" for rows in (r_base, r_test))
            steps = " / ".join(f"{mean(r['steps'] for r in rows):.1f}" for rows in (r_base, r_test))
            bound_text = ", ".join(f"{n:+.5f}" for n in bounds)
            print(f"{group} | {panel} | {control} | {arm} | {ppl_base:.5f} | {ppl:.5f} | "
                  f"{ratio_percent(delta):+.6f} | {bound_text} | {delta_bytes} | {time} | {steps}")


def check_benchmarks(provenance, runs, path):
    data = json.loads((ROOT / "benchmark.json").read_bytes())
    pending = {key for key in runs if key[0] == "q9_final"}
    for item in data["final"]:
        key = "q9_final", item["seed"], item["arm"]
        require(key in pending, "Missing or repeated benchmark")
        pending.remove(key)
        require(runs[key]["source_sha256"] == item["source_sha256"], "Unpaired benchmark")
        times = item["seconds"]
        require(len(times) == 3 and min(times) > 0, "Missing timed pass")
        require(not item["teacher_resident"] and item["replay_abs"] == 0, "Reload mismatch")
        require(math.isclose(item["labels_per_s"], 3 * item["n_tokens"] / sum(times)), "Throughput")
        if path is not None:
            with ZipFile(path) as archive:
                r = receipt_from_archive(archive, provenance, "Q9", item["source_sha256"])
            require(all(item[k] == v for k, v in r["benchmark"].items()), "Raw benchmark mismatch")
            require(r["replay_abs"] == item["replay_abs"], "Replay mismatch")
            require(sum(s["trainable"] for s in r["stats"].values()) == item["trainable"], "Parameters")
    require(not pending, "Incomplete set of final measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q8-archive", type=Path)
    parser.add_argument("--q9-archive", type=Path)
    args = parser.parse_args()
    provenance = json.loads((ROOT / "provenance.json").read_bytes())
    docs, runs = load_evidence(provenance)
    check_benchmarks(provenance, runs, args.q9_archive)
    for name, path in [("Q8", args.q8_archive), ("Q9", args.q9_archive)]:
        if path is not None:
            verify_archive(path, name, provenance, docs, runs)
            print(f"{name} source receipt SHA-256 and data match.")
    compare(docs, runs, provenance["registered"])


if __name__ == "__main__":
    main()
