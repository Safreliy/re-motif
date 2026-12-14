"""Reconstruct the last and modal decisions independently of the trainer."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def mode(history, n):
    # Compute count, then last occurrence for each ID separately, in NumPy.
    rank = np.arange(1, len(history) + 1)[:, None, None, None]
    totals, scores = [], []
    for port in range(n):
        mask = history == port
        count = mask.sum(axis=0)
        totals.append(count)
        scores.append((len(history) + 1) * count + (rank * mask).max(axis=0))
    winner = np.argmax(scores, axis=0)
    ties = np.sum(np.asarray(totals) == np.max(totals, axis=0), axis=0) > 1
    return winner, ties


def levels(history):
    step = history[1:] != history[:-1]
    count = step.sum(axis=0)
    return dict(per_step=step.mean((0, 2, 3)), any=(count > 0).mean((1, 2)),
                repeated=(count > 1).mean((1, 2)), frequent=(count >= 5).mean((1, 2)),
                transient=((history[2:] == history[:-2]) & step[1:]).mean((0, 2, 3)),
                first_last=(history[0] != history[-1]).mean((1, 2)))


def load(root, name):
    meta = json.loads((root / (name + ".json")).read_bytes())
    with np.load(root / (name + ".npz")) as f:
        raw = dict(f)
    assert np.array_equal(raw["pred"], raw["logits"].argmax(-1))
    assert int((raw["pred"] == raw["y"]).sum()) == meta["correct"]
    assert meta["split"] == "validation"
    return meta, raw


def run(root, eval_window=False, width=48):
    baseline, observe, finish = {48: ("a21", "a23", "a24"), 64: ("a22", "a26", "a27")}[width]
    summaries = defaultdict(list)
    for file in sorted((root / observe).glob("*_observe_*.json")):
        meta, raw = load(root / observe, file.stem)
        family = meta["method"].split("_")[0]
        src = torch.load(root / meta["source"], map_location="cpu", weights_only=True)
        spec = dict(src["hard"], tasks=1)
        n = 16 + sum(map(len, spec["defs"]))
        h = raw["route_history"]
        assert h.shape == (80, 6, width, 4) and h.min() >= 0 and h.max() < n
        winner, ties = mode(h[:40], n)

        def check(method, folder, expected):
            name = file.stem.replace("_observe_", "_" + method + "_")
            m, data = load(root / folder, name)
            assert all(np.array_equal(raw[key], data[key]) for key in ("support_id", "example_id", "y"))
            for key in ("head_sha", "sampled_sha", "aug_sha", "source"):
                assert m[key] == meta[key]
            if expected is not None:
                payload = json.dumps(dict(spec, ids=expected.tolist()), sort_keys=True).encode()
                assert hashlib.sha256(payload).hexdigest() == m["map_sha"]
            if method == "st":
                assert m["map_sha"] == meta["map_sha"]
                assert np.array_equal(data["logits"], raw["logits"])
            if folder == finish:
                assert np.array_equal(h[:40], data["route_history"])
                assert meta["window_sha"] == m["window_sha"]
            return data

        st = check("st", baseline, h[-1])
        fixed = check("fixed", baseline, None)
        metrics = {prefix + "_" + key: value for prefix, seq in (
            ("all", h), ("first", h[:40]), ("second", h[40:])) for key, value in levels(seq).items()}
        metrics.update(modal_diff=(winner != h[39]).mean((1, 2)),
                       tie_rate=ties.mean((1, 2)), final_diff=(h[39] != h[-1]).mean((1, 2)),
                       st_acc=(st["pred"] == st["y"]).mean(), fixed_acc=(fixed["pred"] == fixed["y"]).mean())
        if eval_window:
            for method, ids in (("last", h[39]), ("modal", winner)):
                data = check(method, finish, ids)
                metrics[method + "_acc"] = (data["pred"] == data["y"]).mean()
                metrics[method + "_vs_st"] = (data["pred"] != st["pred"]).mean()
            metrics["last_minus_st_pp"] = 100 * (metrics["last_acc"] - metrics["st_acc"])
            metrics["modal_minus_last_pp"] = 100 * (metrics["modal_acc"] - metrics["last_acc"])
            metrics["modal_minus_st_pp"] = 100 * (metrics["modal_acc"] - metrics["st_acc"])
        summaries[family].append(metrics)
        summaries["both"].append(metrics)
    assert len(summaries["both"]) == 36
    return {name: {k: np.mean([r[k] for r in rows], axis=0).round(8).tolist() for k in rows[0]}
            for name, rows in sorted(summaries.items())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--eval-window", action="store_true")
    p.add_argument("--width", type=int, choices=[48, 64], default=48)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.eval_window, args.width), indent=2, allow_nan=False))
