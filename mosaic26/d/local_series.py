"""Run predeclared Olala CPU controls with per-arm checkpoints and deadlines."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .weights import sha


def run(args):
    chosen = json.loads(args.plan.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "2"
    journal = args.output / "series.jsonl"
    for arm in chosen:
        layer, size, mode, seed = [arm[key] for key in ("layer", "size", "mode", "seed")]
        name = f"L{layer:02d}-{size}-{mode}-{seed}"
        artifact = args.output / f"{name}.pt"
        metrics = args.output / f"{name}.json"
        log = args.output / f"{name}.log"
        if metrics.exists() and artifact.exists():
            row = json.loads(metrics.read_bytes())
            if sha(artifact) != row["artifact_sha256"]:
                raise ValueError(f"Existing artifact differs from its manifest: {name}")
            continue
        partials = [path for path in (artifact, artifact.with_suffix(".pt.tmp"),
                                      artifact.with_suffix(".tmp"), metrics, log) if path.exists()]
        if partials:
            if not args.retry:
                raise FileExistsError(f"Incomplete prior arm: {name}. Use --retry after review.")
            quarantine = args.output / f"{name}-interrupted-{time.time_ns()}"
            quarantine.mkdir()
            for path in partials:
                path.rename(quarantine / path.name)
        command = [
            sys.executable, "-B", "-m", "mosaic26.d.fit", "--device", "cpu",
            "--ranges", str(args.ranges), "--capture", str(args.captures / arm["capture"]),
            "--output", str(args.output), "--layer", str(layer), "--size", str(size),
            "--mode", mode, "--seed", str(seed),
        ]
        if arm.get("cap_from"):
            reference = args.output / arm["cap_from"]
            if not reference.is_file():
                raise FileNotFoundError(f"Missing byte-cap reference for {name}: {reference}")
            command.extend(["--cap-from", str(reference)])
        for option in ("iterations", "samples", "group_size", "functional_steps"):
            if option in arm:
                command.extend(["--" + option.replace("_", "-"), str(arm[option])])
        started = time.monotonic()
        status = "complete"
        try:
            with log.open("x", encoding="utf-8") as stream:
                subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                               check=True, timeout=args.timeout_s)
        except subprocess.TimeoutExpired:
            status = "timeout"
        except subprocess.CalledProcessError:
            status = "failed"
        row = dict(id=name, status=status, seconds=time.monotonic()-started,
                   plan_sha256=sha(args.plan), artifact_sha256=sha(artifact) if artifact.exists() else None)
        with journal.open("a", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)
        print(json.dumps(row), flush=True)
        if status != "complete":
            raise RuntimeError(f"{name}: {status}; details in {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=360)
    parser.add_argument("--retry", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
