"""Build a queue for freeze or the once-only post-verification evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def measurement(name, args):
    return dict(id=name, args=["mosaic17/ops/module.py", *args.split()], gib=.1)


def build(sha=None):
    if sha is None:
        import plan
        return plan.queue + [
            dict(id="preflight", args=["mosaic17/ops/preflight.py"], gib=.1),
            measurement("dispatch", "bench.extra dispatch runs/dispatch.jsonl"),
            measurement("extra", "bench.extra --out runs/extra.jsonl --precisions bf16 --seconds 210"),
        ]
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid SHA")
    root = Path("mosaic17/runs")
    frozen = (root / "freeze.json").read_bytes()
    preflight = json.loads((root / "dev-result.json").read_bytes())
    if (sha != hashlib.sha256(frozen).hexdigest() or sha != preflight["manifest_sha256"]
            or sha != (root / "freeze.sha256").read_text().strip()
            or set(preflight["scores"]) != {"n1a", "n2a", "n3a", "m1", "m2", "m3"}
            or (root / "sealed-started.json").exists()):
        raise ValueError("Failed freeze or replay guard")
    return [
        dict(id="sealed", args=["mosaic17/ops/staged_eval.py", "sealed", "runs",
                                 r"D:\MosaicXV\sealed15", "--sha256", sha, "--stdin", "n1a"], gib=.1),
        measurement("extra1", "bench.extra --out runs/extra1.jsonl --batches 1 --seconds 200"),
        measurement("extrakv", "bench.extra --out runs/extrakv.jsonl --batches 16 "
                    "--modes prefill decode --seconds 240"),
        measurement("extra32", "bench.extra --out runs/extra32.jsonl --batches 16 --modes train "
                    "--precisions fp32 --seconds 230"),
        measurement("repeat1", "bench --out runs/repeat1.jsonl --batches 1 --modes train "
                    "--pairs 0 --precisions bf16 --blocks 21 --seconds 90"),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha")
    print(json.dumps(build(parser.parse_args().sha), indent=2))
