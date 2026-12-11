"""From project root: python -m results.tiles.verify [output_directory]."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from nsgraph.composition_data import make_data
from train_tiles import batches, build, count


def sha256(items):
    h = hashlib.sha256()
    for value in items:
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, config, partial):
    report = []
    expected = set()
    for stage in ("pilot", "main"):
        series = config[stage]
        for seed in series["seeds"]:
            data = make_data(seed, config["n_train"], config["n_eval"])
            split_hashes = {k:sha256(pair) for k,pair in data.items()}
            data_hash = sha256(t for k in ("train","val","test","ood") for t in data[k])
            order = batches(seed+10000, config["n_train"], series["steps"], config["batch_size"])
            order_hash = sha256([order])
            epoch = torch.arange(config["n_train"])
            for indices in order.flatten().split(config["n_train"]):
                require(torch.equal(indices.sort().values, epoch), "Not a complete epoch")
            verified = []
            init = {}
            for spec in series["runs"]:
                variant, d, w, c = spec
                name = f"{stage}-{variant}-{d}x{w}-c{c}-s{seed}"
                expected.add(name)
                path = root / name
                if partial and not (path / "metrics.json").is_file():
                    continue
                row = json.loads((path / "metrics.json").read_text())
                require(row["run_id"] == name, name)
                require(row["data_seed"] == seed and row["batch_seed"] == seed+10000, name)
                require(row["data_sha256"] == data_hash and row["batch_sha256"] == order_hash,
                        f"{name} data or order mismatch")
                for file in ("train_tiles.py", "tile_graph.py", "nsgraph/composition_data.py",
                             "nsgraph/composition_controls.py"):
                    require(hashlib.sha256(Path(file).read_bytes()).hexdigest()
                            == row["source_sha256"][file], f"{name} source changed: {file}")
                model, macs, graph = build(*spec, config["dim"], seed)
                require(macs == row["macs"] and count(model) == row["params"], name)
                require(graph == json.loads((path / "graph.json").read_text()), f"{name} graph")
                if variant in ("shared", "untied"):
                    # Hash tensors in occurrence order so shared and untied have the same expansion.
                    core = model[2]
                    tensors = [*model[0].parameters(), *model[4].parameters()]
                    for placement in core.placements:
                        tensors.extend(core.tiles[placement.type].parameters())
                    h = sha256(t.detach() for t in tensors)
                    key = f"{d}x{w}-c{c}"
                    require(init.setdefault(key,h) == h, f"{name} initialization differs")
                verified.append(name)
            report.append(dict(stage=stage, seed=seed, checked=len(verified),
                               split_sha256=split_hashes, data_sha256=data_hash,
                               batch_sha256=order_hash, expanded_init_sha256=init))
    actual = {p.parent.name for p in root.glob("*/metrics.json")}
    require(actual <= expected, f"Unexpected runs {actual - expected}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/tiles"))
    parser.add_argument("--partial", action="store_true", help="Only check completed runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(Path("configs/tiles.json").read_text())
    print(json.dumps(verify(args.root, cfg, args.partial), indent=2))
