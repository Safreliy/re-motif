"""Verify pilot hard maps using only source PTs, transfer metadata and NPZ."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from model_pilot import BUNDLE, PLANS, unpack


def check(root):
    seen = set()
    plans = {}
    probes = set()
    with np.load(BUNDLE, allow_pickle=False) as records:
        for plan, expected in zip(PLANS, (288, 72, 54, 18, 72)):
            sha = hashlib.sha256()
            count = 0
            for path in sorted((root / plan).glob("*.npz")):
                meta = json.loads(path.with_suffix(".json").read_bytes())
                if meta.get("probe"):
                    probes.add("probe_" + Path(meta["source"]).stem)
                # Deliberately ignore any transfer PTs, even if present.
                unpack(path, meta, records)
                assert meta["pt_sha"] not in seen
                seen.add(meta["pt_sha"])
                count += 1
                sha.update(bytes.fromhex(meta["map_sha"]))
            assert count == expected, (plan, count)
            plans[plan] = dict(maps=count, map_digest=sha.hexdigest())
        assert len(probes) == 6 and set(records.files) == seen | probes
    return dict(total=len(seen), plans=plans, probe_matrices=len(probes),
                sha256=hashlib.sha256(BUNDLE.read_bytes()).hexdigest())


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
