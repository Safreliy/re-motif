"""Bind the cal probe to a checkpoint from a verified preceding GPU job."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def producer_checkpoint_sha(checkpoint, training_manifest_sha):
    checkpoint = checkpoint.resolve()
    root = checkpoint.parents[1]
    with (root / "job.json").open("rb") as stream:
        manifest_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = json.loads((root / "gpu.receipt.json").read_bytes())
    if receipt["manifest_sha256"] != manifest_sha or manifest_sha != training_manifest_sha:
        raise ValueError("Producer receipt does not match the fixed training manifest")
    if receipt["status"] != "passed":
        raise ValueError("The training package did not finish")
    return receipt["outputs_sha256"][checkpoint.relative_to(root).as_posix()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cal", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--training-manifest-sha256", required=True)
    parser.add_argument("--docs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    expected = producer_checkpoint_sha(args.checkpoint, args.training_manifest_sha256)
    sys.argv = [
        "mosaic26.b.probe", str(args.checkpoint), str(args.cal), str(args.out),
        "--sha", expected, "--docs", str(args.docs), "--batch", str(args.batch),
    ]
    runpy.run_module("mosaic26.b.probe", run_name="__main__")


if __name__ == "__main__":
    main()
