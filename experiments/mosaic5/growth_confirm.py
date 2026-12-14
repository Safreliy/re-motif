"""Count actual compound calls in q01 from the logged hard trajectories."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import torch

from growth_reuse import aggregate
from model_finish_audit import audit


def count(root):
    grouped = defaultdict(list)
    sources = {}

    def add(job, source, spec):
        if job["growth"]:
            name = job["source"]
            sources[name] = source
            grouped[name].append((job["task"], spec))

    summary = audit(root, ["q01"], "confirm", add)
    assert (summary["maps"], summary["paired"], summary["sources"]) == (120, 30, 20)
    assert len(grouped) == 10
    locked = json.loads((root / "b50.lock.json").read_bytes())
    results = []
    for name, rows in sorted(grouped.items()):
        assert len(rows) == 6
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        assert digest == locked[name]
        report = aggregate(name, digest, sources[name], rows, per_task=True)
        report["spatial"] = sources[name]["spatial"]
        results.append(report)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(count(Path(sys.argv[1])), indent=2))
