"""Recompute paired development-set comparisons from the archived XX logs."""
import gzip
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DOMAINS = ("python", "sql", "prose")
SEEDS = (2001, 2002, 2003)
BOOTSTRAP_SEED = 20261218


def read_rows(name):
    path = ROOT / name
    data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    result = {row["id"]: row for row in rows}
    assert len(result) == len(rows)
    return result


def compare(values, *, task=False):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    by_domain = []
    transform = (lambda x: x * 100) if task else (lambda x: np.expm1(x) * 100)
    for domain in DOMAINS:
        delta = values[domain]
        by_domain.append(delta[rng.integers(len(delta), size=(20_000, len(delta)))].mean(axis=1))
    mean = np.mean([values[d].mean() for d in DOMAINS])
    draws = np.mean(by_domain, axis=0)
    return dict(delta=float(transform(mean)), ci95=transform(np.quantile(draws, [.025, .975])).tolist())


def language():
    teacher = read_rows("nll-teacher.jsonl")
    ids = {domain: sorted(i for i, row in teacher.items() if row["domain"] == domain) for domain in DOMAINS}

    def values(name):
        names = [f"nll-{name}-{seed}.jsonl" for seed in SEEDS] if name not in ("teacher", "dp6") else [f"nll-{name}.jsonl"]
        runs = [read_rows(path) for path in names]
        for rows in runs:
            assert len(rows) == 18 and set(rows) == set(teacher)
            for i, row in rows.items():
                reference = teacher[i]
                assert all(row[field] == reference[field] for field in ("domain", "group", "token_sha256"))
                assert row["targets"] == 255 and np.isclose(row["nll"], row["nll_sum"] / row["targets"], rtol=1e-10)
        return {domain: np.mean([[rows[i]["nll"] for i in ids[domain]] for rows in runs], axis=0) for domain in DOMAINS}

    shared = values("shared")
    result = {
        "shared_ppl": float(math.exp(np.mean(list(shared.values())))),
        "shared_domain_ppl": {domain: float(math.exp(shared[domain].mean())) for domain in DOMAINS},
        "paired": {},
    }
    for name in ("teacher", "dp6", "frozen", "owner", "private", "off", "perm", "zero"):
        reference = values(name)
        deltas = {domain: shared[domain] - reference[domain] for domain in DOMAINS}
        result["paired"][name] = {
            "ref_ppl": float(math.exp(np.mean(list(reference.values())))),
            "wins": int(sum(np.count_nonzero(deltas[d] < 0) for d in DOMAINS)),
            **compare(deltas),
        }
    return result


def cpu_tasks():
    teacher = read_rows("r42_teacher_480_tasks_dev.jsonl")
    dp6 = read_rows("r40_cpu_dp6_12_tasks_dev.jsonl") | read_rows("r42_cpu_dp6_468_tasks_dev.jsonl")
    shared = read_rows("r40_cpu_shared2001_12_tasks_dev.jsonl") | read_rows("r42_cpu_shared2001_468_tasks_dev.jsonl.gz")
    ids = {domain: sorted(i for i, row in teacher.items() if row["domain"] == domain) for domain in DOMAINS}
    result = {}
    for name, rows in (("teacher", teacher), ("dp6", dp6), ("shared2001", shared)):
        assert len(rows) == 480 and set(rows) == set(teacher)
        for i, row in rows.items():
            assert row["token_sha256"] == teacher[i]["token_sha256"] and row["pred"] == int(np.argmax(row["logits"]))
        result[name] = dict(correct=sum(row["correct"] for row in rows.values()),
                            domain={d: sum(rows[i]["correct"] for i in ids[d]) for d in DOMAINS})
    for name, a, b in (("shared_vs_dp6", shared, dp6), ("shared_vs_teacher", shared, teacher), ("dp6_vs_teacher", dp6, teacher)):
        deltas = {d: np.array([a[i]["correct"] - b[i]["correct"] for i in ids[d]]) for d in DOMAINS}
        result[name] = compare(deltas, task=True)
    return result


if __name__ == "__main__":
    print(json.dumps({"language_dev": language(), "cpu_tasks_dev_R42_seed2001": cpu_tasks()},
                     ensure_ascii=False, indent=2))
