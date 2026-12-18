"""Read remote XVIII code hashes, optionally check against a package directory."""
import base64
import hashlib
from pathlib import Path
import subprocess
import sys

SCRIPT = r"""
$ErrorActionPreference='Stop'
$base='C:\MosaicXVIII'
function Visit-Source($item) {
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'unexpected reparse'}
    if ($item.PSIsContainer) {
        foreach ($child in Get-ChildItem -Force -LiteralPath $item.FullName) {Visit-Source $child}
    } else {
        $hash=(Get-FileHash -Algorithm SHA256 -LiteralPath $item.FullName).Hash.ToLower()
        $path=$item.FullName.Substring($base.Length+1).Replace('\','/')
        Write-Output "$hash  $path"
    }
}
if ((Get-Item $base).Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'root reparse'}
Visit-Source (Get-Item "$base\mosaic18")
"""


def manifest():
    code = base64.b64encode(SCRIPT.encode("utf-16le")).decode()
    result = subprocess.check_output(["ssh", "gpu-5070-ti",
        "powershell -NoProfile -NonInteractive -EncodedCommand " + code], text=True)
    return dict(sorted(line.split("  ", 1)[::-1] for line in result.splitlines()))


if __name__ == "__main__":
    remote = manifest()
    if not remote:
        raise SystemExit("empty remote package")
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
        for file in (root / 'mosaic18').rglob('*'):
            if file.is_file():
                name = file.relative_to(root).as_posix()
                if remote.get(name) != hashlib.sha256(file.read_bytes()).hexdigest():
                    raise SystemExit(f'mismatch {name}')
    for name, h in remote.items():
        print(h, name, sep='  ')
