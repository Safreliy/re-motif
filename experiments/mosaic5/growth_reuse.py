"""Trace calls across grids/tasks only when all shared bank tensors actually match."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from model_pilot import load_transfer

from growth_audit import summarize, _port_info
from model import BASE


def signature(checkpoint):
    """Include bank tensors, definitions and spatial conventions, excluding the readout."""
    spec = checkpoint["hard"]
    fields = {k: v for k, v in spec.items() if k not in ("tasks", "ids")}
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode())
    for key, tensor in sorted(checkpoint["state"].items()):
        if key.startswith("bank."):
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def inspect_bank(root, source_name, targets):
    bank = torch.load(root / source_name, weights_only=True, map_location="cpu")
    sig = signature(bank)
    def verified():
        for target in targets:
            row = load_transfer(root / (target["id"] + ".pt"))
            if signature(row) != sig:
                raise ValueError("changed bank: " + target["id"])
            yield target["task"], row["hard"]
    return aggregate(source_name, sig, bank["hard"], verified())


def aggregate(source_name, sig, spec, verified_maps, per_task=False):
    source = summarize(spec)
    components = {}
    for kind, depth, _ in _port_info(spec["defs"]):
        if kind < BASE:
            continue
        s = source["types"].get(kind, {})
        components[kind] = dict(type_id=kind, generation=depth, source_tasks=len(s.get("task_calls", {})),
                                source_direct=s.get("direct", 0), source_nested=s.get("nested", 0),
                                source_grids=s.get("grids", {}), direct=0, nested=0, grid=Counter(),
                                maps=0, both_grids=0, tasks=Counter(), parents=Counter())
    tasks = []
    for task, hard in verified_maps:
        tasks.append(task)
        summary = summarize(hard)
        for kind, stats in components.items():
            if per_task:
                sub = stats.setdefault("by_task", {}).setdefault(
                    task, dict(maps=0, direct=0, nested=0, grid=Counter()))
                sub["maps"] += 1
                current = summary["types"].get(kind, {})
                for key in ("direct", "nested"):
                    sub[key] += current.get(key, 0)
                sub["grid"].update(current.get("grids", {}))
            if kind not in summary["types"]:
                continue
            active = summary["types"][kind]
            stats["maps"] += 1
            stats["both_grids"] += int(kind in summary["cross_grid_types"])
            stats["tasks"][task] += 1
            stats["grid"].update(active["grids"])
            stats["direct"] += active["direct"]
            stats["nested"] += active["nested"]
            stats["parents"].update(active["parents"])
    return dict(bank=source_name, signature=sig, maps=len(tasks),
                tasks=sorted(set(tasks)), components=list(components.values()))


def audit(directory, methods):
    groups = defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        info = json.loads(path.read_bytes())
        if info.get("method") not in methods:
            continue
        assert info["growth"]
        name = Path(info["source"]).name
        groups[name].append(info)
    if not groups:
        raise ValueError("no matching jobs")
    return [inspect_bank(directory, name, targets) for name, targets in sorted(groups.items())]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--methods", nargs="+", default=["frequency48", "frequency64"])
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.directory, args.methods), indent=2, allow_nan=False))
