"""Frame archive bytes locally to avoid large SSH stdin transfers on Windows."""
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.stream import send

stage = sys.argv[1]
if stage not in ("dev", "sealed", "smoke"):
    raise ValueError(stage)
names = sys.argv[sys.argv.index("--stdin") + 1:]
paths = []
for name in names:
    if name not in "n1a m1 n2a m2 n3a m3".split():
        raise ValueError(name)
    path = Path(name + ".staged")
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != json.loads(Path("runs", name, "result.json").read_bytes())["sha256"]:
        raise ValueError("Staged SHA mismatch")
    paths.append(path)

buffer = io.BytesIO()
send(paths, buffer)
buffer.seek(0)
sys.stdin = io.TextIOWrapper(buffer)
runpy.run_module("eval.final", run_name="__main__", alter_sys=True)
if stage in ("smoke", "sealed"):
    for path in paths:
        path.unlink()
