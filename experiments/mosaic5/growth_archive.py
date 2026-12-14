"""Verify that calls in compact maps really use the original bank, without images.

Run with a directory containing the original source paths referenced in index.json,
then archives, then --methods and the exact method names. No metric pooling.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

import torch

import codec
from growth_reuse import aggregate


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def audit(root, archives, methods):
    groups = defaultdict(list)
    sources = {}
    seen = set()
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for row in json.loads(z.read("index.json")):
                meta = row["meta"]
                if meta["method"] not in methods:
                    continue
                if not meta["growth"]:
                    raise ValueError("expected grown library")
                name = meta["source"]
                if name not in sources:
                    source = codec.from_checkpoint(root / name)
                    # Encode the entire common library, definitions and spatial flags.
                    # Counter num_batches_tracked is excluded by the deployment codec.
                    encoded, _ = codec.encode(source.transfer(5))
                    sources[name] = (encoded, source.hard_map())
                expected, spec = sources[name]
                bank, task = [z.read(row[k] + "." + k) for k in ("bank", "task")]
                assert bank == expected and digest(bank) == row["bank"]
                assert digest(task) == row["task"]
                hard = codec.decode(bank, task).hard_map()
                assert digest(json.dumps(hard, sort_keys=True).encode()) == meta["map_sha"]
                key = (meta["method"], meta["split"], meta["k"], meta["bank"], name)
                identity = key + (meta["task"], meta["support"])
                assert identity not in seen
                seen.add(identity)
                groups[key].append((meta["task"], hard))
    assert groups and set(methods) == {key[0] for key in groups}
    result = []
    for (method, split, k, seed, name), rows in sorted(groups.items()):
        encoded, spec = sources[name]
        stats = aggregate(name, digest(encoded), spec, rows, per_task=True)
        for item in stats["components"]:
            for field in ("direct", "nested"):
                assert sum(r[field] for r in item["by_task"].values()) == item[field]
            assert sum(item["grid"].values()) == item["direct"] + item["nested"]
        stats.update(method=method, split=split, k=k, seed=seed, source_match=True,
                     slots=len(rows) * 6 * spec["width"] * 4)
        result.append(stats)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archives", type=Path, nargs="+")
    p.add_argument("--methods", nargs="+", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.root, args.archives, args.methods), indent=2, allow_nan=False))
