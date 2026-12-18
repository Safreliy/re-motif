"""Rotate only completed XVII finalists into operator scratch, after checking host budget."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess


def remote(cmd):
    encoded = base64.b64encode(("$ErrorActionPreference='Stop';" + cmd).encode("utf-16le")).decode()
    return subprocess.check_output(["ssh", "gpu-5070-ti", "powershell -NoProfile -EncodedCommand " + encoded],
                                   text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices="n1a m1 n2a m2 n3a m3".split())
    parser.add_argument("--available-mib", type=int, required=True,
                        help="Remaining allocation under the owner's shared laptop cap")
    parser.add_argument("--rotate", action="store_true")
    a = parser.parse_args()
    result = json.loads(Path("mosaic17/runs", a.run, "result.json").read_bytes())
    assert result["step"] == 8192 and result["dev"]["tokens"] > 0
    target = Path("scratch/archive")
    target.mkdir(exist_ok=True)
    dest = target / (a.run + ".pt")
    source = "C:/MosaicXVII/runs/" + a.run + "/weights.pt"
    checks = f"""
    $file = Get-Item '{source}'
    foreach ($obj in $file,$file.Directory,$file.Directory.Parent,$file.Directory.Parent.Parent) {{
        if ($obj.Attributes -band 1024) {{throw 'reparse'}}
    }}
    if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne '{result["sha256"]}') {{throw 'hash'}}
    """
    size = int(remote(checks + "$file.Length"))
    if not dest.exists():
        if min(shutil.disk_usage(target).free, a.available_mib * 2**20) < size + 32 * 2**20:
            raise SystemExit("Insufficient host allocation")
        partial = dest.with_suffix(".partial")
        if partial.exists():
            raise SystemExit("Inspect previous partial before retry")
        subprocess.run(["scp", "gpu-5070-ti:" + source, str(partial)], check=True)
        with partial.open("rb") as f:
            os.fsync(f.fileno())
            if hashlib.file_digest(f, "sha256").hexdigest() != result["sha256"]:
                raise SystemExit("Archive check failed")
        partial.rename(dest)
        fd = os.open(target, os.O_DIRECTORY)
        os.fsync(fd)
        os.close(fd)
    if dest.stat().st_size != size:
        raise SystemExit("Size mismatch")
    with dest.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != result["sha256"]:
            raise SystemExit("Local digest mismatch")
    print(a.run, size, result["sha256"], flush=True)
    if a.rotate:
        print(remote(checks + "Remove-Item -LiteralPath $file.FullName; [IO.DriveInfo]::new('C').AvailableFreeSpace"))


if __name__ == "__main__":
    main()
