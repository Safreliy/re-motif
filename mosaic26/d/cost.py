"""Aggregate measured Olala search and execution wall cost from immutable receipts."""
import argparse
import json
from pathlib import Path


def report(path):
    local = {}
    for parent in ("local-cal", "cross-local"):
        for file in sorted((path / parent).glob("*.json")):
            row = json.loads(file.read_bytes())
            artifact = row.get("artifact_sha256")
            elapsed = row.get("wall_seconds", row.get("seconds"))
            if artifact and elapsed is not None:
                local[artifact] = dict(candidate=file.stem, elapsed_seconds=elapsed,
                                       fit_seconds=row.get("fit_seconds"))
    gpu = {}
    for folder in sorted(path.glob("*-gpu")):
        receipt_path = folder / "gpu.receipt.json"
        if not receipt_path.exists():
            continue
        receipt = json.loads(receipt_path.read_bytes())
        assemblies = folder / "restore-receipt.json"
        restore_seconds = 0.0
        if assemblies.exists():
            restored = json.loads(assemblies.read_bytes())
            restore_seconds = sum(row["elapsed_seconds"] for row in restored["artifacts"].values())
        scored, diagnostics = {}, {}
        for file in sorted(folder.glob("*.jsonl")):
            rows = [json.loads(line) for line in file.read_bytes().splitlines()]
            end = rows[-1]
            if end.get("status") != "complete":
                raise ValueError(f"Incomplete scoring artifact {file}")
            if "tokens" not in end:
                diagnostics[file.stem] = end
                continue
            scored[file.stem] = {"tokens": end["tokens"], "elapsed_seconds": end["elapsed_seconds"],
                                 "forward_seconds": sum(row["forward_seconds"] for row in rows if "layer" in row)}
        gpu[folder.name] = dict(status=receipt["status"], worker_seconds=receipt["elapsed_s"],
                                device_restore_seconds=restore_seconds, scores=scored, diagnostics=diagnostics)
    return {
        "cpu_package_count": len(local),
        "cpu_wall_seconds": sum(row["elapsed_seconds"] for row in local.values()),
        "cpu_fit_seconds_where_separated": sum(row["fit_seconds"] or 0.0 for row in local.values()),
        "gpu_worker_wall_seconds": sum(row["worker_seconds"] for row in gpu.values()),
        "restore_wall_seconds_in_gpu_workers": sum(row["device_restore_seconds"] for row in gpu.values()),
        "gpu_forward_wall_seconds_in_workers": sum(score["forward_seconds"] for row in gpu.values()
                                                   for score in row["scores"].values()),
        "cpu": list(local.values()), "gpu": gpu,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(report(parser.parse_args().results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
