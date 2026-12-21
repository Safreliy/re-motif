"""Read one owned XXII chain, its receipt checksums, process tree and GPU lock."""
import argparse
import json
from pathlib import Path
import re

from inventory import ssh_ps
from smoke_transport import HEADER


def snapshot(base):
    script = HEADER + f"""
$chainDir=Join-Path $root '{base}'
$manifest=Join-Path $chainDir 'manifest-chain.json'
$chainState=Join-Path $chainDir 'chain-state.json'
$launcherState=Join-Path $chainDir 'launch-wmi.json'
$seal=Get-Content -Raw -LiteralPath $manifest|ConvertFrom-Json
$state=$null
$launcher=$null
if(Test-Path -LiteralPath $chainState){{$state=Get-Content -Raw -LiteralPath $chainState|ConvertFrom-Json}}
if(Test-Path -LiteralPath $launcherState){{$launcher=Get-Content -Raw -LiteralPath $launcherState|ConvertFrom-Json}}
$owners=[Collections.Generic.HashSet[int]]::new()
if($state){{[void]$owners.Add([int]$state.pid)}}
if($launcher){{[void]$owners.Add([int]$launcher.pid)}}
$packages=@(foreach($run in $seal.runs){{
 $package=$run.package_id
 if($package -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]{{0,80}}$'){{throw 'Invalid package ID'}}
 $parent=Join-Path $root ('queue/'+$package)
 $meta=@{{}}
 foreach($name in @('owner','worker','pending','terminal')){{
  $path=Join-Path $parent ($name+'.json')
  if(Test-Path -LiteralPath $path){{
   $meta[$name]=Get-Content -Raw -LiteralPath $path|ConvertFrom-Json
   if($meta[$name].pid){{[void]$owners.Add([int]$meta[$name].pid)}}
  }}
 }}
 $cases=@(Get-ChildItem -LiteralPath $parent -File -Filter 'case-*.json' -ErrorAction SilentlyContinue|
  Sort-Object Name | ForEach-Object {{
   $row=(Get-Content -Raw -LiteralPath $_.FullName|ConvertFrom-Json).row
   [pscustomobject]@{{name=$_.Name;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant();
     case_id=$row.case_id;stop=$row.stop;tokens=$row.tokens}}
 }})
 [pscustomobject]@{{package_id=$package;manifest_sha256=$run.manifest_sha256;metadata=$meta;cases=$cases}}
}})
$all=@(Get-CimInstance Win32_Process)
foreach($p in $all){{
 if($p.CommandLine -and ($p.CommandLine -match '^[^\\r\\n]*[Ee]:[\\\\/]MosaicXXII[\\\\/]' -or
                         $p.CommandLine -match '{base}[\\\\/]')){{
  [void]$owners.Add([int]$p.ProcessId)
 }}
}}
do {{
 $size=$owners.Count
 foreach($p in $all){{
  if($owners.Contains([int]$p.ParentProcessId)){{[void]$owners.Add([int]$p.ProcessId)}}
 }}
}} while($owners.Count -gt $size)
$live=@($all|Where-Object {{$owners.Contains([int]$_.ProcessId)}}|
  Select ProcessId,ParentProcessId,Name,@{{n='created_utc';e={{$_.CreationDate.ToUniversalTime().ToString('o')}}}},
  @{{n='xxii_path_seen';e={{[bool]($_.CommandLine -match '[Ee]:[\\\\/]MosaicXXII[\\\\/]')}}}})
$lock='absent'
$lf=Join-Path $root 'gpu.lock'
if(Test-Path -LiteralPath $lf){{
 try {{
  $s=[IO.File]::Open($lf,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::None)
  try{{$lock='readable_exclusive_at_probe'}}finally{{$s.Dispose()}}
 }} catch [IO.IOException]{{$lock='open_handle_or_io_denial'}}
}}
$gpu=& nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,power.draw --format=csv,noheader,nounits
[pscustomobject]@{{utc=[DateTime]::UtcNow.ToString('o');
 manifest_sha256=(Get-FileHash -LiteralPath $manifest).Hash.ToLowerInvariant();
 chain=$state; launcher=$launcher; lock=$lock; live=$live; packages=$packages; gpu_sample=$gpu}} |
 ConvertTo-Json -Compress -Depth 10
"""
    return json.loads(ssh_ps(script, 30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain")
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    if not re.fullmatch(r"Open-CHAIN-[0-9]{2}", opt.chain):
        raise ValueError("Invalid snapshot ID")
    report = snapshot(opt.chain)
    raw = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if opt.out is not None:
        opt.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = opt.out.with_suffix(".tmp")
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(opt.out)
    print(json.dumps({"utc": report["utc"], "lock": report["lock"], "live": report["live"],
                      "current": report["chain"]["current"] if report["chain"] else None,
                      "status": report["chain"]["status"] if report["chain"] else None,
                      "packages": [(x["package_id"], len(x["cases"]), x["metadata"].get("terminal", {}).get("status"))
                                   for x in report["packages"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
