"""Preserve the 288 deployed a16 maps as uint8, checked against original map digests."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import torch

from audit_splits import require


def extract(folder, target):
    torch.set_num_threads(1)
    ids, mixes = {}, {}
    worst = 0.
    for path in sorted(folder.glob("*.pt")):
        job = json.loads(path.with_suffix(".json").read_bytes())
        require(sha256(path.read_bytes()).hexdigest() == job["pt_sha"], path)
        obj = torch.load(path, map_location="cpu", weights_only=True)
        spec = obj["hard"]
        n = 16+sum(map(len, spec["defs"]))
        raw = obj["state"]["routes"][..., :n]
        idx = raw.argmax(-1)
        require(idx.tolist() == spec["ids"], path)
        initial = torch.tensor(obj["base"]["ids"])
        if job["fixed"]:
            require(torch.equal(idx, initial), path)
        else:
            allowed = raw > -100
            require((allowed.sum(-1) == job["search"]["choices"]).all(), path)
            require(allowed.gather(-1, initial.unsqueeze(-1)).all(), path)
        ids[path.stem] = idx.numpy().astype(np.uint8)
        key = job["growth"], job["bank"], job["probe"]
        mix = obj["state"]["bank.mix"]
        require(torch.equal(mix, mixes.setdefault(key, mix)), "non-paired mix")
    require(len(ids) == 288 and len(mixes) == 12, "map coverage")
    for (growth, bank, probe), v in mixes.items():
        if not probe:
            gen = torch.Generator().manual_seed(6131+bank)
            local = v+torch.empty_like(v).uniform_(-1e-6, 1e-6, generator=gen)
            saved = mixes[growth, bank, True]
            worst = max(worst, float((local-saved).abs().max()))
    print("max local probe reconstruction error", worst)
    np.savez_compressed(target, **ids)


def verify(grid, baseline, archive):
    with np.load(archive, allow_pickle=False) as raw:
        require(len(raw.files) == 288, "missing a16 IDs")
        ids = {}
        for cells in grid.values():
            for k, cell in cells.items():
                job = cell["job"]
                name = job["id"]
                ids[name] = raw[name]
                branch = "frequency" if job["growth"] else "static"
                src = baseline[branch][k]["path"].with_suffix(".pt")
                spec = torch.load(src, map_location="cpu", weights_only=True)["hard"]
                spec["ids"] = ids[name].tolist()
                require(sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == job["map_sha"], name)
    return ids


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
