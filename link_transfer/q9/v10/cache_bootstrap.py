"""Set the Q8 cache before importing the GPU experiment entry point."""

import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(__file__).resolve().parent
    script = (root / sys.argv[1]).resolve(strict=True)
    if not script.is_relative_to(root) or not script.is_file() or script.suffix != ".py":
        raise ValueError("Expected a Python entry point inside the Q8 run directory")

    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(root / "torchinductor-cache")
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
