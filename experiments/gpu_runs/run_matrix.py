"""Run the paired CUDA bank-size study sequentially and retain each raw log."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[601, 602, 603])
    parser.add_argument("--occurrences", type=int, choices=(32, 128), default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-updates", type=int, default=0)
    args = parser.parse_args()
    large_bank = args.occurrences // 2
    cases = [
        (f"motif-{banks}", "motif", banks)
        for banks in (large_bank // 4, large_bank // 2, large_bank)
    ]
    cases += [
        (f"untied-{args.occurrences}", "untied", large_bank),
        (f"dense-match-{large_bank}", "dense", large_bank),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name, variant, banks in cases:
            stem = f"{name}-{seed}"
            final = args.output / f"{stem}.jsonl"
            if final.exists():
                continue
            partial = final.with_suffix(".partial")
            log = final.with_suffix(".stderr")
            receipt = final.with_suffix(".receipt.json")
            cmd = [
                sys.executable, "-u", "-m", "experiments.bank_scaling",
                "--variant", variant, "--banks", str(banks),
                "--occurrences", str(args.occurrences),
                "--device", "cuda", "--seed", str(seed), "--epochs", str(args.epochs),
                "--max-updates", str(args.max_updates),
            ]
            start = time.perf_counter()
            print(f"Running {stem}", flush=True)
            with partial.open("w", encoding="utf-8") as out, log.open("w", encoding="utf-8") as err:
                result = subprocess.run(cmd, stdout=out, stderr=err, check=False)
            receipt.write_text(json.dumps({
                "argv": cmd[1:],
                "returncode": result.returncode,
                "wall_seconds": time.perf_counter() - start,
            }, indent=2) + "\n", encoding="utf-8")
            result.check_returncode()
            with partial.open(encoding="utf-8") as out:
                last = None
                for line in out:
                    last = json.loads(line)
            if last is None or last["kind"] != "resources":
                raise RuntimeError(f"{stem} completed without a resource record")
            partial.replace(final)


if __name__ == "__main__":
    main()
