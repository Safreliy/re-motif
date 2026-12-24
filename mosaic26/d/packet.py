"""Run independent Olala arms sequentially and retain each completed receipt."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def rebuild(args):
    import torch

    from .weights import Ranges, sha
    from .wire import restore_package

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = args.plan.parent
    plan = json.loads(args.plan.read_bytes())
    ranges = Ranges(args.ranges)
    bound = root / "bound-plan.json"
    receipt = root / "restore-receipt.json"
    if bound.exists() and receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if saved["input_plan_sha256"] != sha(args.plan) or saved["bound_plan_sha256"] != sha(bound):
            raise ValueError("An existing rebuilt plan differs from the inputs")
        return bound
    if bound.exists() or receipt.exists():
        raise FileExistsError("Incomplete bound-plan receipt")
    records = {}
    progress = root / "restore-progress.jsonl"
    if progress.exists():
        for line in progress.read_bytes().splitlines():
            row = json.loads(line)
            records[row.pop("path")] = row
    for specs in plan["arms"].values():
        for spec in specs:
            if "recipe" not in spec:
                continue
            source = root / spec.pop("recipe")
            source_sha = spec.pop("recipe_sha256")
            if sha(source) != source_sha:
                raise ValueError(f"Wire recipe differs from the plan: {source}")
            dest = root / spec["artifact"]
            dest.parent.mkdir(exist_ok=True)
            if spec["artifact"] not in records:
                row = restore_package(source, dest, ranges, torch.device(args.recipe_device),
                                      args.allow_index_differences)
                with progress.open("a", encoding="utf-8") as stream:
                    print(json.dumps({"path": spec["artifact"], **row}), file=stream)
                records[spec["artifact"]] = row
            row = records[spec["artifact"]]
            if (row["recipe_sha256"] != source_sha or row["artifact_sha256"] != sha(dest)
                    or row["source_file_sha256"] != spec["sha256"]):
                raise ValueError("Rebuilt artifact differs from its stored receipt")
            spec["sha256"] = row["artifact_sha256"]
    with bound.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(dict(input_plan_sha256=sha(args.plan), bound_plan_sha256=sha(bound),
                       artifacts=records,
                       native_ranges={path.name: digest for path, digest in ranges.verified.items()}),
                  stream, indent=2)
    return bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("documents", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--recipe-device", default="cpu")
    parser.add_argument("--allow-index-differences", action="store_true")
    args = parser.parse_args()
    if args.rebuild:
        if args.freeze:
            raise ValueError("Test requires previously materialized and frozen artifacts")
        args.plan = rebuild(args)
    plan = json.loads(args.plan.read_bytes())
    for arm in args.arm or plan["arms"]:
        output = args.plan.parent / f"{arm}.jsonl"
        if output.exists():
            rows = output.read_bytes().splitlines()
            if rows and json.loads(rows[-1]).get("status") == "complete":
                from .weights import sha
                begin = json.loads(rows[0])
                if begin["plan_sha256"] == sha(args.plan) and begin["documents_sha256"] == sha(args.documents):
                    continue
            raise FileExistsError(f"Quarantine partial output before retry: {output}")
        command = [sys.executable, "-B", "-m", "mosaic26.d.evaluate", str(args.plan),
                   str(args.documents), str(output), "--arm", arm, "--model", str(args.model),
                   "--ranges", str(args.ranges), "--device", args.device]
        if arm.endswith("-eager"):
            command.append("--no-tiled")
        if args.freeze:
            command.extend(["--freeze", str(args.freeze)])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
