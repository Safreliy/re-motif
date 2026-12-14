"""Audit actual hard maps in trainer directories; no images or held-out labels needed."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from model import BASE, DILATIONS, GROUPS


def _port_info(defs):
    ports = [(i, 0, []) for i in range(BASE)]
    for t, outputs in enumerate(defs, BASE):
        added = []
        for output in outputs:
            children = [c for c, _, _ in output]
            assert all(0 <= c < len(ports) for c in children)
            added.append((t, 1 + max(ports[c][1] for c in children), children))
        ports.extend(added)
    return ports


def dense_macs(spec, classes):
    """Weight MACs per image, including zero padded cells, excluding preparation."""
    w = spec["width"]
    p = spec.get("pyramid", False)
    sizes = [16 if p and i < 2 else 8 for i in range(len(DILATIONS))]
    levels = [s * s * w**2 * (9 if spec["spatial"] or s == 16 else 1) for s in sizes]
    return dict(patch=3072 * w, levels=levels, head=4 * w * classes,
                total=3072 * w + sum(levels) + 4 * w * classes)


def summarize(spec, base=None):
    ids = np.asarray(spec["ids"]).reshape(-1, len(DILATIONS), spec["width"], GROUPS)
    t = len(ids)
    ports = _port_info(spec["defs"])
    assert ids.min() >= 0 and ids.max() < len(ports)
    out = dict(tasks=t, calls_per_map=ids[0].size,
               fraction_grown=float((ids >= BASE).mean()),
               fraction_grown_level=(ids >= BASE).mean(axis=(0, 2, 3)).tolist(),
               active_ports=np.unique(ids).tolist(), unique_maps=len(np.unique(ids.reshape(t, -1), axis=0)))
    if t > 1:
        u, v = np.triu_indices(t, 1)
        delta = ids[u] != ids[v]
        out.update(disagreement=float(delta.mean()),
                   disagreement_level=delta.mean(axis=(0, 2, 3)).tolist(),
                   pairwise=delta.mean(axis=(1, 2, 3)).tolist())
    if base is not None:
        delta = ids != np.asarray(base["ids"]).reshape(ids.shape)
        out.update(changed=float(delta.mean()), changed_level=delta.mean(axis=(0, 2, 3)).tolist())
    stats = defaultdict(lambda: dict(direct=0, nested=0, levels=Counter(), scales=Counter(),
                                     grids=Counter(), physical_step=Counter(),
                                     parents=Counter(), task_calls=Counter(), output_ports=Counter()))

    def visit(p, n, task, level, parent=None):
        kind, depth, children = ports[p]
        stat = stats[kind]
        stat["depth"] = depth
        stat["direct" if parent is None else "nested"] += n
        stat["levels"][level] += n
        side = 16 if spec.get("pyramid", False) and level < 2 else 8
        step = DILATIONS[level] if spec["spatial"] or side == 16 else 0
        stat["scales"][step] += n
        stat["grids"][side] += n
        stat["physical_step"][step * (32 // side)] += n
        stat["task_calls"][task] += n
        stat["output_ports"][p] += n
        if parent is not None:
            stat["parents"][parent] += n
        for child in children:
            visit(child, n, task, level, kind)

    for task in range(t):
        for level, row in enumerate(ids[task]):
            for port, count in enumerate(np.bincount(row.flatten())):
                if count:
                    visit(port, int(count), task, level)
    out["types"] = dict(stats)
    out["cross_grid_types"] = sorted(kind for kind, stat in stats.items() if len(stat["grids"]) > 1)
    return out


def inspect(path):
    meta = json.loads(path.read_bytes())
    checkpoint = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    if "hard" not in checkpoint:
        return None
    spec = checkpoint["hard"]
    n = BASE + sum(map(len, spec["defs"]))
    assert torch.equal(checkpoint["state"]["routes"][..., :n].argmax(-1), torch.tensor(spec["ids"]))
    stats = summarize(spec, checkpoint.get("base"))
    stats["macs"] = dense_macs(spec, checkpoint["config"]["classes"])
    stats.update({k: meta[k] for k in ("bank", "task", "support", "method", "id", "source",
                                        "k", "steps", "split") if k in meta})
    if path.with_suffix(".npz").exists():
        with np.load(path.with_suffix(".npz")) as raw:
            assert np.array_equal(raw["logits"].argmax(-1), raw["pred"])
            correct = raw["pred"] == raw["y"]
            assert int(correct.sum()) == meta["correct"]
            stats["acc"] = float(correct.mean())
            stats["per_class"] = [float(correct[raw["y"] == c].mean()) for c in np.unique(raw["y"])]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    metrics = defaultdict(lambda: defaultdict(list))
    for path in sorted(args.directory.glob("*.json")):
        if not path.with_suffix(".pt").exists():
            continue
        row = inspect(path)
        if not row:
            continue
        if not args.summary:
            print(json.dumps(row, allow_nan=False))
            continue
        key = row["id"] if row["tasks"] > 1 else row["method"]
        for k in ("disagreement", "unique_maps", "fraction_grown", "changed", "acc"):
            if k in row:
                metrics[key][k].append(row[k])
    if args.summary:
        for key, values in sorted(metrics.items()):
            data = {k: round(float(np.mean(vals)), 6) for k, vals in values.items()}
            print(json.dumps(dict(id=key, n=len(values["fraction_grown"]), **data)))


if __name__ == "__main__":
    main()
