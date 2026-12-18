"""Stage a verified scratch archive for a short evaluation window over SCP."""
from archive import remote
from pathlib import Path
import hashlib
import json
import subprocess
import sys

name, = sys.argv[1:]
if name not in "n1a m1 n2a m2 n3a m3".split():
    raise ValueError("Unknown finalist")
local = Path("scratch/archive") / (name + ".pt")
destination = "C:/MosaicXVII/" + name + ".staged"
expected = json.loads(Path("mosaic17/runs", name, "result.json").read_bytes())["sha256"]
with local.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
        raise ValueError("Archive mismatch")
size = local.stat().st_size
available = int(remote(f"if (Test-Path '{destination}') {{throw 'Exists'}}; [IO.DriveInfo]::new('C').AvailableFreeSpace"))
if available < 10.55 * 2**30 + size:
    raise SystemExit("Wait for more headroom")
subprocess.run(["scp", str(local), "gpu-5070-ti:" + destination], check=True)
if remote(f"(Get-FileHash -LiteralPath '{destination}').Hash").lower() != expected:
    raise ValueError("Staging mismatch")
print(name, size, expected)
