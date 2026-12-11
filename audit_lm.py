"""Verify recorded WikiText LM runs without retraining or reading checkpoints.

Run python audit_lm.py --data data results/lm/seed* from the repository root.
Checks corpus, code and batch-order hashes, architecture, logs and metric
conversions. The original held-out NLL is an input to this audit.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import torch


def check(value, expected, label):
    if value != expected:
        raise ValueError(f"{label} expected {expected}, got {value}")


def verify_eval(metrics, size):
    check(metrics["tokens"], size - 1, "evaluation targets")
    nats = metrics["nats"]
    if not math.isfinite(nats) or nats < 0:
        raise ValueError("invalid NLL")
    for field, expected in [("bpb", nats * math.log2(math.e)), ("perplexity", math.exp(nats))]:
        if not math.isclose(metrics[field], expected, rel_tol=1e-10):
            raise ValueError(f"inconsistent {field}")
    return math.log2(metrics["perplexity"])


def audit(run, root, data):
    manifest = json.loads((run / "manifest.json").read_bytes())
    for name in ("lm_models.py", "train_lm.py"):
        check(sha256((root / name).read_bytes()).hexdigest(), manifest["sources"][name], name)
    check(manifest["corpus"], json.loads((data / "metadata.json").read_bytes()), "metadata")
    sizes = {}
    for split in ("train", "val", "test"):
        stream = (data / f"{split}.bin").read_bytes()
        info = manifest["corpus"]["splits"][split]
        sizes[split] = len(stream)
        check(len(stream), info["tokens"], split)
        check(sha256(stream).hexdigest(), info["sha256"], split)

    cfg = manifest["config"].copy()
    seed = cfg.pop("seed")
    t, batch = cfg["context"], cfg["batch"]
    windows = (sizes["train"] - 1) // t
    batches = windows // batch
    generator = torch.Generator().manual_seed(seed)
    order_hash = sha256()
    for _ in range(cfg["epochs"]):
        permutation = torch.randperm(windows, generator=generator)
        order_hash.update(permutation[:batches * batch].numpy().astype("<i8").tobytes())
    check(order_hash.hexdigest(), manifest["order_sha256"], "order")
    steps = batches * cfg["epochs"]
    scores = {}
    for kind in cfg["variants"]:
        record = json.loads((run / f"{kind}.json").read_bytes())
        model = record["model"]
        check(model["variant"], kind, "variant")
        check(model["context_length"], t, "context")
        types = {"dense": 0, "motif": 32, "motif_small": 8}[kind]
        check(model["basis_types"], types, "basis size")
        check(model["basis_parameters"], types * (2 * 64**2 + 3 * 64), "basis parameters")
        uses = Counter(i for row in model["layout"] for i in row)
        check(dict(uses), {i: 128 // types for i in range(types)}, "layout")
        check(model["uses_per_type"], [uses[i] for i in range(types)], "reuse")
        width, depth = 256, 8
        hidden = 1024 if types else 1088
        check((model["width"], model["depth"], model["ffn_width"]), (width, depth, hidden), "shape")
        # Tied token embeddings, positional embeddings, final norm, then
        # attention, two layer norms and the up/down projections per block.
        base = (256 + t + 2) * width
        block = 4 * width**2 + 4 * width + 2 * width * hidden
        check(model["parameters"], base + depth * block + model["basis_parameters"], "parameters")
        rows = [json.loads(line) for line in (run / f"{kind}.jsonl").read_text().splitlines()]
        expected_steps = [i for i in range(1, steps + 1) if i in (20, steps) or i % 100 == 0]
        check([r["step"] for r in rows], expected_steps, "logged steps")
        check(rows[-1], record["final"], "final log")
        for row in rows:
            check(row["tokens"], row["step"] * batch * t, "training targets")
            check(math.isclose(row["tokens_per_second"] * row["seconds"], row["tokens"]), True, "speed")
            if "val" in row:
                verify_eval(row["val"], sizes["val"])
        verify_eval(record["final"]["val"], sizes["val"])
        scores[kind] = verify_eval(record["test"], sizes["test"])
    print(run, seed, steps * batch * t, scores)
    return seed, cfg, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    results = {}
    config = None
    for run in args.runs:
        seed, cfg, scores = audit(run, args.root, args.data)
        if seed in results:
            raise ValueError(f"repeated seed {seed}")
        if config is not None:
            check(cfg, config, "paired configuration")
        config = cfg
        results[seed] = scores
    for kind in config["variants"]:
        avg = mean(s[kind] for s in results.values())
        delta = mean(s[kind] - s["dense"] for s in results.values())
        print(f"{kind} mean test bits/byte {avg:.6f}, paired difference vs dense {delta:+.6f}")


if __name__ == "__main__":
    main()
