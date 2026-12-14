"""Compare the first three b50 seeds against their earlier validation sources."""
import json
from pathlib import Path
import sys

import torch


def replay(root):
    matches = []
    for path in sorted((root / "b50").glob("s_*.json")):
        current = json.loads(path.read_bytes())
        seed = current["bank"]
        if seed >= 3:
            continue
        prefix = current["id"].removesuffix("_" + str(seed))
        previous = root / ("a22" if current["spatial"] else "b10") / f"{prefix}{seed}.json"
        old = json.loads(previous.read_bytes())
        fields = ("head_sha", "map_sha", "final_sha", "sampled_sha", "aug_sha")
        assert all(current[k] == old[k] for k in fields)
        for step in current["lineage"] + old["lineage"]:
            del step["seconds"]
        assert current["lineage"] == old["lineage"]
        banks = [torch.load(f.with_suffix(".pt"), map_location="cpu", weights_only=True)
                 for f in (path, previous)]
        assert banks[0]["hard"] == banks[1]["hard"]
        a, b = [bank["state"] for bank in banks]
        assert a.keys() == b.keys()
        for k, x in a.items():
            assert x.dtype == b[k].dtype and torch.equal(x, b[k]), (path, k)
        matches.append(dict(first=old["id"], repeat=current["id"], tensors=len(a),
                            trials=sum(len(log["trials"]) for log in current["lineage"]),
                            donor_probes=sum(len(log["removals"]) for log in current["lineage"]),
                            **{k:current[k] for k in fields}))
    assert len(matches) == 12
    return matches


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
