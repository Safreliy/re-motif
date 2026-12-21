"""Verify a deployment against its approved ZIP and per-file transport seal."""
import argparse
import base64
import json
from pathlib import Path
import re

from build_smoke import sha
from inventory import ssh_ps
from smoke_transport import HEADER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{1,60}", args.deployment):
        raise ValueError("Invalid transport deployment ID")
    local = args.build.read_bytes()
    build = json.loads(local)
    for path, entry in build.items():
        if (not re.fullmatch(r"[A-Za-z0-9_./-]+", path) or ".." in path.split("/")
                or not re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]) or type(entry["bytes"]) is not int):
            raise ValueError("Unsafe transport build entry")
    encoded = base64.b64encode(local).decode("ascii")
    archive_sha = sha(args.archive.read_bytes())
    script = HEADER + f'''
$dest=Join-Path $root '{args.deployment}'
$upload=Join-Path $root 'upload/{args.deployment}.zip'
$required=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{encoded}'))|ConvertFrom-Json
if((Get-Item -LiteralPath $dest).Attributes -band [IO.FileAttributes]::ReparsePoint){{throw 'Transport root is reparse'}}
if((Get-Item -LiteralPath $upload).Attributes -band [IO.FileAttributes]::ReparsePoint){{throw 'Transport ZIP is reparse'}}
$archive= (Get-FileHash -LiteralPath $upload -Algorithm SHA256).Hash.ToLowerInvariant()
if($archive -ne '{archive_sha}'){{throw 'Transport ZIP digest mismatch'}}
$entries=@($required.PSObject.Properties)
$children=@(Get-ChildItem -LiteralPath $dest -Recurse -Force)
if(@($children|Where-Object {{ $_.Attributes -band [IO.FileAttributes]::ReparsePoint }}).Count){{throw 'Transport includes a reparse descendant'}}
$leaf=@($children|Where-Object {{ -not $_.PSIsContainer }})
if($leaf.Count -ne $entries.Count){{throw 'Transport unpacked different file census'}}
foreach($entry in $entries){{
 $item=Get-Item -LiteralPath (Join-Path $dest $entry.Name) -Force
 if($item.PSIsContainer -or $item.Length -ne $entry.Value.bytes){{throw 'Transport file shape differs'}}
 if((Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value.sha256){{throw 'Transport unpacked different file content'}}
}}
[pscustomobject]@{{deploy='{args.deployment}';files=$leaf.Count;archive_sha256=$archive;build_sha256='{sha(local)}';utc=[DateTime]::UtcNow.ToString('o')}} |
 ConvertTo-Json -Compress
'''
    report = json.loads(ssh_ps(script, 60))
    if report["files"] != len(build) or report["archive_sha256"] != archive_sha:
        raise RuntimeError("Wrong remote transport receipt")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
