"""Apply disjoint masks and maps to both domains without recalibration."""
import argparse
import glob
from pathlib import Path

from .run import main as run


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--maps", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compact", type=Path, required=True)
    args, common = p.parse_known_args()
    paths = []
    for pattern in args.maps:
        matched = sorted(glob.glob(pattern))
        if not matched:
            raise FileNotFoundError(pattern)
        paths.extend(Path(s) for s in matched)
    keys = [f"{path.parent.name}.{path.stem}" for path in paths]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate map names")
    common += ["--compact", str(args.compact), "--variants", "fp16", "compact"]
    run(common+["--out", str(args.out/"base")])
    for path, key in zip(paths, keys):
        run(common+["--map", str(path), "--out", str(args.out/key)])


if __name__ == "__main__":
    main()
