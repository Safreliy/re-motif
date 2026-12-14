"""Count composite ports before and after the mean-source-logit transfer prior."""
import argparse
import json
from pathlib import Path

import torch

from model_pilot import load_transfer

from growth_audit import _port_info
from model import Mosaic


def inspect(path, transfers=()):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = Mosaic(**ck["config"]).set_map(ck["hard"])
    m.load_state_dict(ck["state"])
    ports = _port_info(m.defs)
    source = torch.tensor(m.hard_map()["ids"])
    prior = torch.tensor(m.transfer(5).hard_map()["ids"])
    assert torch.equal(m.routes[:, ..., :len(ports)].mean(0).argmax(-1), prior)
    depth = torch.tensor([d for _, d, _ in ports])
    result = dict(bank=path.stem, slots=prior.numel(), tasks=m.tasks)
    for gen in (1, 2):
        selected = depth[source] == gen
        overlap = selected.int().sum(0)
        kept = depth[prior] == gen
        result[f"gen{gen}"] = dict(choices=int((depth == gen).sum()), source=int(selected.sum()),
                                  prior=int(kept.sum()), source_by_task=selected.flatten(1).sum(1).tolist(),
                                  prior_by_level=kept.flatten(1).sum(1).tolist(),
                                  overlap_histogram=torch.bincount(overlap.flatten(), minlength=m.tasks + 1).tolist())
    if transfers:
        rows = {}
        for target in transfers:
            task = load_transfer(target)
            assert task["hard"]["defs"] == ck["hard"]["defs"]
            assert torch.equal(torch.tensor(task["base"]["ids"]), prior)
            for key, value in ck["state"].items():
                if key.startswith("bank."):
                    assert torch.equal(task["state"][key], value)
            final = torch.tensor(task["hard"]["ids"])
            rows[target.stem] = {f"gen{g}": int((depth[final] == g).sum()) for g in (1, 2)}
        result["after"] = rows
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transfers", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    transfers = {}
    if args.transfers:
        for file in sorted(args.directory.glob("*.json")):
            meta = json.loads(file.read_bytes())
            if "source" in meta:
                transfers.setdefault(Path(meta["source"]).name, []).append(file.with_suffix(".pt"))
    rows = [inspect(path, transfers.get(path.name, ())) for path in sorted(args.directory.glob("s_*.pt"))]
    if args.transfers:
        assert all("after" in row for row in rows)
    if not rows:
        raise ValueError("no source banks")
    print(json.dumps(rows, allow_nan=False, indent=2))
