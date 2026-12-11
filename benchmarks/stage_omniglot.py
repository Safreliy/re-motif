"""Emit the paired main-run command plan, or execute its CPU validation jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from .staged import MANIFEST, manifest


def commands(data, output, *, checkpoint_root=None, gate_file=None):
    spec = manifest()
    settings = [arg for key, value in spec["configuration"].items()
                for arg in ("--" + key.replace("_", "-"), str(value))]
    if (checkpoint_root is None) != (gate_file is None):
        raise ValueError("Test staging needs both a checkpoint root and a gate authorization file")
    split = "valid" if gate_file is None else "test"
    for seed in spec["seeds"]:
        for variant in spec["selection"]["report_all"]:
            identifier = f"{variant}-{seed}"
            command = [sys.executable, "-m", "benchmarks.run_omniglot",
                       "--design", "staged", "--split", split, "--data", str(data),
                       "--output", str(Path(output) / identifier), "--seed", str(seed),
                       "--variant", variant, *settings]
            if gate_file is not None:
                checkpoint = Path(checkpoint_root) / identifier / "checkpoint.pt"
                command.extend(("--gate-file", str(gate_file), "--checkpoint", str(checkpoint)))
            yield command


def execute(command):
    output = Path(command[command.index("--output") + 1])
    if (output / "resources.json").is_file():
        config = json.loads((output / "config.json").read_text())
        for field in ("split", "design", "variant", "seed"):
            if str(config[field]) != command[command.index("--" + field) + 1]:
                raise ValueError(f"Existing run in {output} has a different {field}")
        if config["main_manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
            raise ValueError(f"Existing run in {output} uses a different manifest")
        return
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--gate-file")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    plan = tuple(commands(args.data, args.output, checkpoint_root=args.checkpoint_root,
                          gate_file=args.gate_file))
    if args.execute:
        if args.gate_file:
            missing = [Path(command[command.index("--checkpoint") + 1])
                       for command in plan if not Path(command[command.index("--checkpoint") + 1]).is_file()]
            if missing:
                parser.error(f"Missing {len(missing)} paired checkpoints, including {missing[0]}")
        with ThreadPoolExecutor(max_workers=args.jobs) as worker:
            list(worker.map(execute, plan))
    else:
        for command in plan:
            print(shlex.join(command))


if __name__ == "__main__":
    main()
