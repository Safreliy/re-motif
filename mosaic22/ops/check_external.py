"""Recalculate the bounded E comparison from its SHA-verified case receipt."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def summarize(directory):
    terminal_raw = (directory / "terminal.json").read_bytes()
    case_raw = (directory / "case-00000.json").read_bytes()
    plan_raw = (directory / "manifest-bounded.json").read_bytes()
    case_sha = hashlib.sha256(case_raw).hexdigest()
    plan_sha = hashlib.sha256(plan_raw).hexdigest()
    case = json.loads(case_raw)
    terminal = json.loads(terminal_raw)
    if (terminal["status"] != "complete" or terminal["plan_sha256"] != plan_sha
            or case["plan_sha256"] != plan_sha or terminal["receipts"] != [case_sha]):
        raise RuntimeError("External receipt binding mismatch")
    row = case["row"]
    if row["stop"] != "fixed" or row["token_match"] is not True:
        raise RuntimeError("External fixed-token case failed")
    network = row["network"]
    base = network["q4_0_selected"]
    names = ("dp6_network", "fp8_selected", "q4_0_selected", "q4_0_shared", "q4_0_private",
             "q4_0_pruning_control", "mixed_q4_q5_equal_bytes")
    out = {}
    for name in names:
        arm = network[name]
        deltas = []
        for test, ref in zip(arm, base, strict=True):
            if test["tokens"] != ref["tokens"] or not test["tokens"]:
                raise RuntimeError("External NLL is not computed on matched tokens")
            deltas.append((test["nll_sum"] - ref["nll_sum"]) / test["tokens"])
        n = len(deltas)
        if sum(item["tokens"] for item in arm) != row["tokens"]:
            raise RuntimeError("External target token count changed")
        # Enumerate n**n source-cluster resamples and round CI endpoints outwards.
        bootstrap = sorted(sum(values) / n for values in itertools.product(deltas, repeat=n))
        last = len(bootstrap) - 1
        out[name] = {
            "nll_per_token": sum(item["nll_sum"] for item in arm) / row["tokens"],
            "paired_delta_vs_q4_0": sum(deltas) / n,
            "bootstrap_95_percentile": [bootstrap[math.floor(0.025 * last)],
                                        bootstrap[math.ceil(0.975 * last)]],
            "using_all_27_bootstrap_resamples": len(bootstrap) == 27,
        }
    return {
        "id": "E-LOCAL-01", "status": "complete", "case_sha256": case_sha,
        "sources": len(base), "target_tokens": row["tokens"], "scope": row["scope"],
        "wall_s": row["wall_s"], "network_nll": out,
        "limitations": "Three open sources. Native latency and all-layer GGUF excluded. Small exploratory intervals.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    opt = parser.parse_args()
    print(json.dumps(summarize(opt.directory), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
