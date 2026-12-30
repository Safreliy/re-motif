"""Recompute the published paired Brown statistics from aggregate NLL receipts."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def paired(left, right, draw, quantiles):
    delta = left - right
    values = delta[draw].mean(axis=1)
    return {
        "delta_nll": float(delta.mean()),
        "ci95": np.quantile(values, quantiles, method="linear").tolist(),
        "better": int(np.count_nonzero(delta < 0)),
        "equal": int(np.count_nonzero(delta == 0)),
        "worse": int(np.count_nonzero(delta > 0)),
    }


def require_close(a, b, description):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, err_msg=description)


def reproduce(data):
    bootstrap = data["bootstrap"]
    rng = np.random.default_rng(np.random.SeedSequence(bootstrap["seed_sequence"]))
    draws = rng.integers(0, data["documents"], size=(bootstrap["draws"], data["documents"]), dtype=np.int16)
    sha = hashlib.sha256(draws.astype("<i2", copy=False).tobytes()).hexdigest()
    if sha != bootstrap["draw_sha256_int16_le"]:
        raise ValueError(f"Bootstrap draw hash mismatch: {sha}")

    by_seed = {}
    model_means = {}
    for seed, models in data["runs"].items():
        vectors = {}
        model_means[seed] = {}
        for arm, run in models.items():
            sums = np.asarray(run["nll_sum_by_document"], dtype=np.float64)
            if sums.shape != (data["documents"],) or not np.isfinite(sums).all() or (sums < 0).any():
                raise ValueError(f"Invalid document NLL in {seed}/{arm}")
            vectors[arm] = sums / data["targets_per_document"]
            nll = math.fsum(sums) / (len(sums) * data["targets_per_document"])
            ppl = math.exp(nll)
            expected = data["expected_trial_means"][seed][arm]
            require_close([nll, ppl], [expected["nll"], expected["ppl"]], f"{seed}/{arm}")
            model_means[seed][arm] = {"nll": nll, "ppl": ppl, "package_bytes": run["package_bytes"]}
        by_seed[seed] = vectors

    common_arms = set.intersection(*(set(vectors) for vectors in by_seed.values()))
    by_seed["average_fixed_seeds"] = {
        arm: np.stack([vectors[arm] for vectors in by_seed.values()]).mean(axis=0)
        for arm in sorted(common_arms)
    }
    contrasts = {}
    for series, expected_contrasts in data["expected_paired"].items():
        contrasts[series] = {}
        for name, expected in expected_contrasts.items():
            left, right = name.split("-", 1)
            actual = paired(by_seed[series][left], by_seed[series][right], draws, bootstrap["quantiles"])
            require_close([actual["delta_nll"], *actual["ci95"]],
                          [expected["delta_nll"], *expected["ci95"]], f"{series}/{name}")
            if any(actual[key] != expected[key] for key in ("better", "equal", "worse")):
                raise ValueError(f"Document counts differ in {series}/{name}")
            contrasts[series][name] = actual
    return model_means, contrasts, sha


def main():
    source = Path(__file__).with_name("brown-nll.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    models, contrasts, draw_hash = reproduce(data)
    print(f"Verified {sum(map(len, models.values()))} model receipts")
    for series, series_rows in contrasts.items():
        for name, values in series_rows.items():
            delta = values["delta_nll"]
            low, high = values["ci95"]
            print(f"{series:19} {name:33} {delta:+.9f} [{low:+.9f}, {high:+.9f}]")
    main_run = models[str(data["primary_seed"])]
    mixed, selective = main_run["mixed"]["ppl"], main_run["selective"]["ppl"]
    print(f"Primary perplexity {mixed:.6f} -> {selective:.6f} ({100 * (selective / mixed - 1):+.4f}%)")
    print(f"Bootstrap draw SHA-256 {draw_hash}")


if __name__ == "__main__":
    main()
