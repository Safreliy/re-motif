"""Verify the published open snapshot and reproduce the headline pilot metrics."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_json(relative_path):
    return json.loads((ROOT / relative_path).read_bytes())


def check_manifest():
    records = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for record in records:
        expected, relative_path = record.split("  ", 1)
        path = ROOT / relative_path
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Hash mismatch: {relative_path}")
    print(f"Verified {len(records)} hashes.")


def report():
    smoke = read_json("results/S-open-v3/summary.json")
    print("Open reference regression:")
    for name, result in smoke["arms"].items():
        print(f"  {name}: {result['matched_tokens_and_reference']}/30, "
              f"max NLL delta {result['nll_max_abs_delta']}")
    micro = read_json("results/B-MICRO-QMV-01/bounded/case-00000.json")["row"]
    kernels = micro["kernels"]
    exact = sum(item["fraction_exact_bf16"] == 1 for item in kernels)
    speedup = math.exp(-sum(math.log(item["device_ratio_candidate_over_control"])
                            for item in kernels) / len(kernels))
    print(f"Fused microkernel: exact {exact}/{len(kernels)}, {speedup:.3f}x.")
    print("Open single-layer external-codec NLL (three families per layer):")
    panel = read_json("audit/E02-open.json")["layers"]
    for layer, result in panel.items():
        scores = result["nll"]
        formatted = ", ".join(f"{key}={scores[key]:.5f}" for key in
                              ("q4_0_layer", "shared", "private", "mixed_equal"))
        print(f"  L{layer}: {formatted}")
    quality = read_json("audit/Q-open-scored.json")["domains"]
    print("Open strict task scores:")
    for domain, result in quality.items():
        print(f"  {domain}: DP6 {result['dp6']['scores_on_finished']['strict']}/"
              f"{result['dp6']['planned']}, J30 {result['shared2001']['scores_on_finished']['strict']}/"
              f"{result['shared2001']['planned']}")


if __name__ == "__main__":
    check_manifest()
    report()
