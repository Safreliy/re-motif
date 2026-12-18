import math
from random import Random
from statistics import median

import torch

LIMIT = {"fp32": (1e-4, 1e-3, .03), "bf16": (.03, .10, .35)}


def errors(a, b):
    # Avoid flattening all weights into one extra GPU allocation.
    diff, norm, peaks = [], [], []
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape
        delta = y.float() - x.float()
        diff.append(torch.linalg.vector_norm(delta))
        norm.append(torch.linalg.vector_norm(x.float()))
        peaks.append(delta.abs().amax())
    l2 = torch.linalg.vector_norm
    rel = l2(torch.stack(diff)) / l2(torch.stack(norm)).clamp_min(1e-12)
    return dict(relative=rel.item(), max_abs=torch.stack(peaks).max().item())


def check(ref, alt, precision):
    assert ref.keys() == alt.keys()
    metrics = {}
    passed = True
    for key, limit in zip(("logits", "grad", "delta"), LIMIT[precision]):
        if key not in ref:
            continue
        result = errors(ref[key], alt[key])
        passed &= result["relative"] <= limit and math.isfinite(result["max_abs"])
        metrics[key] = dict(result, limit=limit)
    return dict(metrics=metrics, passed=passed)


def interval(data):
    rng = Random(170704)
    draws = sorted(median(rng.choices(data, k=len(data))) for _ in range(4000))
    return [median(data), draws[99], draws[3899]]


def summarize(rows):
    a, b = [], []
    for block in rows:
        assert [x["side"] for x in block] == list("ABBA")
        x, y, z, w = [r["tok_s"] for r in block]
        a.append((x+w)/2)
        b.append((y+z)/2)
    return dict(blocks=len(rows), A=interval(a), B=interval(b),
                ratio=interval([y/x for x, y in zip(a, b)]))
