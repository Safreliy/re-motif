"""Validate the published XXVI aggregates with Python 3.11+, without training data."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from .JOINT.audit_byte_lm_aggregates import audit

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_bytes())


def check(condition, label):
    if not condition:
        raise ValueError(label)


def language_model():
    metrics = ROOT / "e/metrics"
    freeze = (ROOT / "c/main-freeze.json").read_bytes()
    raw = (metrics / "byte-lm-test.json").read_bytes()
    published = load("JOINT/byte-lm-test-audit.json")
    receipt = load("b/test-receipt.json")
    check(hashlib.sha256(raw).hexdigest() == receipt["test_sha256"], "test SHA")
    result = audit(freeze, raw, receipt["freeze_sha256"],
                   (metrics / "byte-lm-test-receipt.json").read_bytes(),
                   (metrics / "byte-lm-cpu-intake.json").read_bytes())
    result["source_commit"] = receipt["e_commit"]
    check(result == published, "independent audit and stored receipt disagree")
    summary = json.loads(raw)
    print(f'CPU FP32: {result["models_verified_by_weight_sha"]} checkpoints, '
          f'{result["secondary_holm_tests"]} Holm tests, {result["direct_tests"]} direct comparisons')
    for row in [summary["primary"], summary["primary_extension"]["all_starts"], *summary["secondary"]]:
        left, right = row["pair"]
        if left != "abc" or right not in {"tree", "dense", "wide", "moe"}:
            continue
        pairs = row["starts"].values()
        delta = mean(r["left_nll"] - r["right_nll"] for r in pairs)
        check(math.isclose(delta, row["delta_nll"], abs_tol=1e-12), row["pair"])
        print(f'  {left} - {right}, {len(pairs)} seeds: {delta:+.6f} nats/byte, '
              f'byte PPL {100 * math.expm1(delta):+.4f}%')
    for row in summary["direct"]:
        print(f'  {row["metric"]} vs {row["control"]}, seed {row["seed"]}: '
              f'{row["analysis"]["delta_nll"]:+.6f} nats/byte')


def olala():
    table = load("c/olala-cpu-test-summary.json")
    runs = table["runs"]
    check(len(runs) == 22 and table["documents"] == 24, "Olala evaluation panel")
    for name, r in runs.items():
        check(r["tokens"] == 3048, name)
        check(math.isclose(math.exp(r["nll_sum"] / r["tokens"]), r["ppl"], rel_tol=1e-10), name)

    def change(arms, controls):
        # Compare matched runs in log space, then convert to a relative change.
        deltas = [math.log(runs[x]["ppl"] / runs[y]["ppl"])
                  for x, y in zip(arms, controls, strict=True)]
        return 100 * math.expm1(mean(deltas))

    def codec(kind):
        return [f"l00-l18-l35-{kind}256{suffix}" for suffix in ("", "-2502", "-2503")]

    shared = codec("shared")
    native = runs["native"]["modeled_file_bytes"]
    saving = native - mean(runs[k]["modeled_file_bytes"] for k in shared)
    check(saving == 674491053, "Olala size")
    print(f'Olala: {len(runs)} conditions, modeled file saving {saving:,} B ({100 * saving/native:.3f}%)')
    print(f'  shared vs native: {change(shared, ["native"] * 3):+.5f}% PPL')
    print(f'  shared vs private: {change(shared, codec("private")):+.5f}% PPL')
    adaptive = [f"a-adaptive-{s}" for s in (26, 27, 28)]
    replay = [f"a-replay-{s}" for s in (26, 27, 28)]
    print(f'  adaptive vs replay: {change(adaptive, replay):+.5f}% PPL')


if __name__ == "__main__":
    language_model()
    olala()
