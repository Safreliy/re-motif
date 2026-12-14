"""Measure availability, selection and sensitivity per level on the a16 validation pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from model_pilot import load_transfer

from model import BASE


def _depth(spec):
    depth = [0] * BASE
    for definition in spec["defs"]:
        depth.extend([1 + max(depth[child] for child, _, _ in out) for out in definition])
    return np.asarray(depth)


def paired(directory, record, experiment):
    paths = [directory / (meta["id"] + ".pt") for meta in (record, experiment)]
    left, right = [load_transfer(f) for f in paths]
    assert left["base"] == right["base"]
    assert record["head_sha"] == experiment["head_sha"]
    assert record["sampled_sha"] == experiment["sampled_sha"]
    assert record["source"] == experiment["source"]
    for key, value in left["state"].items():
        if key == "bank.mix":
            diff = float((value - right["state"][key]).abs().max())
            assert 0 < diff < 1.1e-6
        elif key.startswith("bank."):
            assert torch.equal(value, right["state"][key])
    initial = np.asarray(left["base"]["ids"])
    depth = _depth(left["base"])
    old, new = [np.asarray(d["hard"]["ids"]) for d in (left, right)]
    n = len(depth)
    assert n == record["search"]["ports"]
    masks = [d["state"]["routes"][..., :n].numpy() > -100 for d in (left, right)]
    assert np.array_equal(*masks)
    mode = record["neighborhood"]
    available = masks[0] if mode != "fixed" else np.eye(n, dtype=bool)[initial]
    assert np.all(available.sum(-1) == record["search"]["choices"])
    for indices in (initial, old, new):
        assert np.take_along_axis(available, indices[..., None], axis=-1).all()
    out = dict(changed=(old != new).mean((1, 2)), adapted=(old != initial).mean((1, 2)),
               distance=np.asarray(record["search"]["distance"]))
    for gen in (1, 2):
        result = record["search"][f"gen{gen}"]
        offered = available[..., depth == gen].any(-1)
        picked = depth[old] == gen
        assert np.array_equal(offered.sum((1, 2)), result["available_slots"])
        assert np.array_equal(picked.sum((1, 2)), result["selected"])
        out[f"available_{gen}"] = offered.mean((1, 2))
        out[f"selected_{gen}"] = picked.mean((1, 2))
        out[f"new_{gen}"] = (picked & (old != initial)).mean((1, 2))
        out[f"flipped_{gen}"] = (picked & (old != new)).mean((1, 2))
    with np.load(paths[0].with_suffix(".npz")) as a, np.load(paths[1].with_suffix(".npz")) as b:
        for field in ("example_id", "support_id", "y"):
            np.testing.assert_array_equal(a[field], b[field])
        out["prediction_changes"] = (a["pred"] != b["pred"]).mean()
        out["accuracy"] = (a["pred"] == a["y"]).mean()
    return out


def analyze(directory):
    groups = defaultdict(dict)
    for path in sorted(directory.glob("*.json")):
        meta = json.loads(path.read_bytes())
        assert meta["split"] == "validation"
        key = (meta["method"].split("_")[0], meta["neighborhood"],
               meta["task"], meta["bank"], meta["support"])
        assert meta["probe"] not in groups[key]
        groups[key][meta["probe"]] = meta
    assert len(groups) == 144
    summary = defaultdict(list)
    for key, pair in groups.items():
        summary[key[:2]].append(paired(directory, pair[False], pair[True]))
    for key, rows in sorted(summary.items()):
        assert len(rows) == 18
        yield dict(family=key[0], mode=key[1], pairs=len(rows),
                   **{k: np.mean([r[k] for r in rows], axis=0).round(8).tolist() for k in rows[0]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(list(analyze(p.parse_args().directory)), indent=2, allow_nan=False))
