"""Repeat D with independent fit shuffles or a fixed recipe at multiple lengths."""
import argparse
from pathlib import Path
from .run import main as run


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--lengths", type=int, nargs="+", default=[48])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--map-list", nargs="+", help="one matched map path per seed")
    args, common = p.parse_known_args()
    if args.map_list and len(args.map_list) != len(args.seeds):
        raise ValueError("The map list must match calibration seeds")
    for i, seed in enumerate(args.seeds):
        job = [arg.replace("{seed}", str(seed)) for arg in common]
        if args.map_list:
            job.extend(["--map", args.map_list[i]])
        for length in args.lengths:
            out = args.out / f"s{seed}.L{length}"
            run(job + ["--out", str(out), "--seed", str(seed), "--length", str(length)]
                + (["--longest"] if length >= 96 else []))


if __name__ == "__main__":
    main()
