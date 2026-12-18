"""Freeze pre-selected contrasts, persist SHA, and validate every dev reload."""
import hashlib
from pathlib import Path
import subprocess
import sys

runs = Path("runs")
subprocess.run([sys.executable, "-u", "mosaic17/ops/module.py", "eval.final",
                "freeze", "runs", "runs/pairs.json", "--stdin", "n1a"], check=True)
sha = hashlib.sha256((runs / "freeze.json").read_bytes()).hexdigest()
with (runs / "freeze.sha256").open("x", encoding="ascii") as out:
    print(sha, file=out)
print("frozen", sha, flush=True)
subprocess.run([sys.executable, "-u", "mosaic17/ops/staged_eval.py", "dev", "runs",
                r"D:\MosaicXV\extended", "--sha256", sha, "--stdin", "n1a"], check=True)
