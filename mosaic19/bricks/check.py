"""Check routed brick summary arithmetic and compare matching quantization rows."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from .pilot import paired_ci


def close(actual, expected, *, tolerance=2e-6):
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError((actual, expected))


def check(path):
    report = json.loads(path.read_bytes())
    here = Path(__file__).with_name("pilot.py")
    if hashlib.sha256(here.read_bytes()).hexdigest() != report["code_sha256"]:
        raise ValueError("Pilot code hash differs")
    width = report["config"]["width"]
    source_bytes = 256 * 3 * (2048 * 512 + 4 * 16 * 4)
    for name, var in report["variants"].items():
        maps, sources = var["maps"], var["sources"]
        if len(maps) != 256 or len(set(sources)) != var["groups"]:
            raise ValueError((name, "Invalid graph dimensions"))
        for ids in maps:
            if len(ids) != len(set(ids)) or any(i < 0 or i >= len(sources) for i in ids):
                raise ValueError((name, "Invalid choice of bank group"))
        n = sum(map(len, maps))
        matrix_bytes = width * 2048 * 2
        expected = (2 * len(sources) + n) * matrix_bytes + 2 * n + 4 * 257 + 20
        if expected != var["bytes"] or sum(var["payload"].values()) != expected:
            raise ValueError((name, "Byte count differs"))
        for split, phases in var["metrics"].items():
            for phase, metrics in phases.items():
                totals = [sum(row[j] for row in metrics["docs"].values()) for j in range(4)]
                close(totals[0] / totals[1], metrics["expert_nmse"])
                close(totals[2] / totals[3], metrics["moe_nmse"])
                yield [
                    path.name, report["config"]["layer"], width, split, name, phase,
                    expected, source_bytes / expected, metrics["expert_nmse"],
                    metrics["moe_nmse"], metrics["excluded"]["nmse"],
                    metrics["rare_train_le8"]["nmse"], metrics["mean_naive_groups"],
                    metrics["mean_unique_groups"],
                ]


def compare(path, controls):
    report = json.loads(path.read_bytes())
    variants = report["variants"]
    metrics = variants["shared"]["metrics"]["dev"]["ridge"]
    for line in controls.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["method"] != "energy":
            continue
        if row["sha256"] != report["inputs_sha256"]["dev"]:
            raise ValueError("Capture SHA256 differs")
        docs = metrics["docs"]
        if docs.keys() != row["docs"].keys():
            raise ValueError("Document IDs differ")
        for key in docs:
            for j in (1, 3):
                close(docs[key][j], row["docs"][key][j], tolerance=5e-4)
        return {
            "controls_sha256": hashlib.sha256(controls.read_bytes()).hexdigest(),
            "brick_summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "control_bytes": row["bytes"],
            "source_bytes": row["source_bytes"],
            "control_moe_nmse": row["moe_nmse"],
            "brick_moe_nmse": metrics["moe_nmse"],
            "paired_shared_minus_quant_moe_ci95": paired_ci(docs, row["docs"]),
        }
    raise ValueError("Missing energy control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    if args.controls:
        print(json.dumps([compare(path, args.controls) for path in args.summaries], indent=2))
        return
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("summary", "layer", "width", "split", "variant", "phase",
                     "bytes", "fp8_compression", "expert_nmse", "moe_nmse",
                     "excluded_nmse", "rare_nmse", "mean_naive_groups", "mean_unique_groups"))
    for path in args.summaries:
        writer.writerows(check(path))


if __name__ == "__main__":
    main()
