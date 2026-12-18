"""Run a package in mosaic17 while retaining the operator output directory."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
