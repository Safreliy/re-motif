"""Deploy, launch, or collect a sealed GPU package over the GPU SSH alias."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

from inventory import ssh_ps

ROOT = "E:/MosaicXXII"
ARMS = ("shared2001", "dp6")
HEADER = """
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$root='E:/MosaicXXII'
$item=Get-Item -LiteralPath $root
if(!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)){
  throw 'Bad XXII root'
}
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deploy(base, archive, arms):
    expected = digest(archive)
    check = HEADER + f"""
$upload=Join-Path $root 'upload'
$dest=Join-Path $root '{base}'
if(Test-Path -LiteralPath $dest){{throw 'Deployment already exists'}}
if((Get-Item -LiteralPath $upload).Attributes -band [IO.FileAttributes]::ReparsePoint){{
 throw 'Bad upload directory'
}}
if((Get-Volume -DriveLetter E).SizeRemaining -lt (12GB + {archive.stat().st_size} * 10)){{
 throw 'Disk reserve'
}}
if(Test-Path -LiteralPath (Join-Path $upload '{base}.zip')){{throw 'Upload already exists'}}
'ready'
"""
    if ssh_ps(check, 30) != "ready":
        raise RuntimeError("Upload not admitted")
    target = f"gpu-5070-ti:{ROOT}/upload/{base}.zip"
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(archive), target],
                   timeout=45, check=True)
    unpack = HEADER + f"""
$file=Join-Path $root 'upload/{base}.zip'
if((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne '{expected}'){{
 throw 'Upload SHA mismatch'
}}
$dest=Join-Path $root '{base}'
if(Test-Path -LiteralPath $dest){{throw 'Deployment already exists'}}
Expand-Archive -LiteralPath $file -DestinationPath $dest
foreach($arm in @({','.join(repr(arm) for arm in arms)})){{
 $path=Join-Path $dest ('manifest-'+$arm+'.json')
 [pscustomobject]@{{path=$path;sha256=(Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()}} |
   ConvertTo-Json -Compress
}}
"""
    print(ssh_ps(unpack, 45))


def foreground(base, receipt, arms):
    records = json.loads(receipt.read_bytes())
    checks = []
    for arm in arms:
        manifest = f"manifest-{arm}.json"
        digest_ = records[manifest]["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest_):
            raise ValueError("Invalid manifest hash")
        checks.append((arm, digest_))
    commands = "\n".join(
        f"& cmd.exe /d /c 'D:/MosaicXI/env/Scripts/python.exe -B -u "
        f"{ROOT}/{base}/mosaic22/ops/queue_runner.py --root {ROOT} "
        f"--manifest {base}/manifest-{arm}.json --sha256 {sha} "
        f"1>>{ROOT}/{base}/worker.stdout 2>>{ROOT}/{base}/worker.stderr'\n"
        "if($LASTEXITCODE -ne 0){$failed=$true}" for arm, sha in checks
    )
    body = HEADER + f"""
$failed=$false
$env:TMP='{ROOT}/tmp'
$env:TEMP='{ROOT}/tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
{commands}
if($failed){{exit 1}}
"""
    print(ssh_ps(body, 3100))

def launch(base, receipt, retry, arms, ticket=None, chain=False):
    stem = "wmi" if ticket is None else "wmi-" + ticket
    records = json.loads(receipt.read_bytes())
    checks = []
    for arm in arms:
        manifest = f"manifest-{arm}.json"
        digest_ = records[manifest]["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest_):
            raise ValueError("Invalid manifest hash")
        checks.append((arm, digest_))
    commands = "\n".join(
        f"& cmd.exe /d /c 'D:/MosaicXI/env/Scripts/python.exe -B -u "
        f"{ROOT}/{base}/mosaic22/ops/queue_runner.py --root {ROOT} "
        f"--manifest {base}/manifest-{arm}.json --sha256 {sha} "
        f"1>>{ROOT}/{base}/worker.stdout 2>>{ROOT}/{base}/worker.stderr'\n"
        "if($LASTEXITCODE -ne 0){$failed=$true}" for arm, sha in checks
    )
    if chain:
        [(arm, chain_sha)] = checks
        if arm != "chain":
            raise ValueError("Chain launcher requires manifest-chain.json")
        commands = (
            f"& cmd.exe /d /c 'D:/MosaicXI/env/Scripts/python.exe -B -u "
            f"{ROOT}/{base}/mosaic22/ops/run_chain.py --root {ROOT} "
            f"--chain {base}/manifest-chain.json --sha256 {chain_sha} "
            f"1>>{ROOT}/{base}/worker.stdout 2>>{ROOT}/{base}/worker.stderr'\n"
            "if($LASTEXITCODE -ne 0){$failed=$true}"
        )
    body = HEADER + f"""
$failed=$false
$env:TMP='{ROOT}/tmp'
$env:TEMP='{ROOT}/tmp'
$env:PYTHONDONTWRITEBYTECODE='1'
{commands}
if($failed){{exit 1}}
"""
    stored = base64.b64encode(body.encode()).decode("ascii")
    bootstrap = f"& ([ScriptBlock]::Create([IO.File]::ReadAllText('{ROOT}/{base}/launcher-{stem}.ps1')))"
    encoded = base64.b64encode(bootstrap.encode("utf-16le")).decode("ascii")
    prepare = HEADER + f"""
$path=Join-Path $root '{base}/launcher-{stem}.ps1'
$sha='{hashlib.sha256(body.encode()).hexdigest()}'
if(!(Test-Path -LiteralPath $path)){{
 [IO.File]::WriteAllBytes(($path+'.tmp'),[Convert]::FromBase64String('{stored}'))
 Move-Item -LiteralPath ($path+'.tmp') -Destination $path
}}
if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $sha){{
 throw 'Launcher script SHA mismatch'
}}
"""
    ssh_ps(prepare, 30)
    launch_ps = HEADER + f"""
if([DateTime]::UtcNow -ge [DateTime]'2026-12-22T09:44:19Z'){{throw 'Queue cutoff'}}
$dest=Join-Path $root '{base}'
$ledger=Join-Path $dest 'launch-{stem}.json'
if(Test-Path -LiteralPath $ledger){{throw 'WMI launch ledger already exists'}}
if('{ticket is not None}' -eq 'True'){{
 foreach($arm in @({','.join(repr(arm) for arm in arms)})){{
  if(Test-Path -LiteralPath (Join-Path $root ('queue/{base}-'+$arm))){{throw 'Arm already dispatched'}}
 }}
}}
$previous=Join-Path $dest 'launch.json'
if(Test-Path -LiteralPath $previous){{
 if('{retry}' -ne 'True'){{throw 'Explicit detached-launch recovery needed'}}
 $old=Get-Content -Raw -LiteralPath $previous|ConvertFrom-Json
 if(Get-Process -Id $old.pid -ErrorAction SilentlyContinue){{throw 'Previous launcher PID still present'}}
 foreach($arm in @({','.join(repr(arm) for arm in arms)})){{
  if(Test-Path -LiteralPath (Join-Path $root ('queue/{base}-'+$arm))){{throw 'Job dispatched; inspect receipt before restart'}}
 }}
}}
$machine=@(Get-CimInstance Win32_Process|Where-Object {{ $_.Name -match '^python(w)?\\.exe$' }}).Count
if($machine -gt 0){{throw 'Inspect running Python PIDs before launching smoke'}}
$command='powershell.exe -NoProfile -NonInteractive -EncodedCommand {encoded}'
$proc=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{CommandLine=$command;CurrentDirectory=$dest}}
if($proc.ReturnValue -ne 0){{throw ('Win32_Process.Create return '+$proc.ReturnValue)}}
$live=Get-Process -Id $proc.ProcessId
$obj=[pscustomobject]@{{pid=$live.Id;created_utc=$live.StartTime.ToUniversalTime().ToString('o');
 deployment='{base}';review_sha256='{digest(receipt)}'}}
[IO.File]::WriteAllText(($ledger+'.tmp'),($obj|ConvertTo-Json -Compress))
Move-Item -LiteralPath ($ledger+'.tmp') -Destination $ledger
$obj|ConvertTo-Json -Compress
"""
    print(ssh_ps(launch_ps, 45))


def collect(base, directory, arms):
    script = HEADER + f"""
$items=@(
foreach($arm in @({','.join(repr(arm) for arm in arms)})){{
 $plan=Get-Content -Raw -LiteralPath (Join-Path $root ('{base}/manifest-'+$arm+'.json'))|ConvertFrom-Json
 $package=$plan.package_id
 if($package -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]{{0,80}}$'){{throw 'Invalid staged package ID'}}
 $parent=Join-Path $root ('queue/'+$package)
 $terminal=Join-Path $parent 'terminal.json'
 if(Test-Path -LiteralPath $terminal){{
  $files=@(Get-ChildItem -LiteralPath $parent -File |
    Where-Object {{ $_.Name -match '^(case-[0-9]{{5}}|terminal|worker|owner)\\.json$' }})
  if(($files|Measure-Object -Property Length -Sum).Sum -gt 5MB){{throw 'Mirror exceeded budget'}}
  if('{directory is not None}' -eq 'True'){{
   $mirror=Join-Path $parent 'mirror.zip'
   if(!(Test-Path -LiteralPath $mirror)){{
    $tmp=Join-Path $parent 'mirror.pending.zip'
    Compress-Archive -LiteralPath @($files.FullName) -DestinationPath $tmp
    Move-Item -LiteralPath $tmp -Destination $mirror
   }}
  }}
  [pscustomobject]@{{arm=$arm;package=$package;terminal=$true;receipts=@($files|Where-Object Name -Like 'case-*').Count}}
 }}else{{
  $n=@(Get-ChildItem -LiteralPath $parent -Filter 'case-*.json' -ErrorAction SilentlyContinue).Count
  $owner=$null
  $ownerPath=Join-Path $parent 'owner.json'
  if(Test-Path -LiteralPath $ownerPath){{
   $o=Get-Content -Raw -LiteralPath $ownerPath|ConvertFrom-Json
   $p=Get-Process -Id $o.pid -ErrorAction SilentlyContinue
   if($p -and $p.ProcessName -match '^python(w)?$'){{$owner=$p.Id}}
  }}
  [pscustomobject]@{{arm=$arm;package=$package;terminal=$false;receipts=$n;owner=$owner}}
 }}
}})
$ledger=Join-Path $root '{base}/launch-wmi.json'
$launcher=$null
if(Test-Path -LiteralPath $ledger){{
 $launch=Get-Content -Raw -LiteralPath $ledger|ConvertFrom-Json
 $p=Get-Process -Id $launch.pid -ErrorAction SilentlyContinue
 if($p -and $p.StartTime.ToUniversalTime().ToString('o') -eq $launch.created_utc){{$launcher=$p.Id}}
}}
[pscustomobject]@{{items=$items;launcher=$launcher;utc=[DateTime]::UtcNow.ToString('o')}} |
 ConvertTo-Json -Compress -Depth 4
"""
    status = json.loads(ssh_ps(script, 30))
    print(json.dumps(status, ensure_ascii=False))
    for arm in status["items"]:
        if arm["terminal"] and directory is not None:
            out = directory / arm["arm"]
            out.mkdir(parents=True, exist_ok=True)
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", arm["package"]):
                raise ValueError("Invalid mirror package ID")
            remote = f"gpu-5070-ti:{ROOT}/queue/{arm['package']}/mirror.zip"
            archive_path = out / "mirror.zip"
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", remote, str(archive_path)],
                           timeout=45, check=True)
            with zipfile.ZipFile(archive_path) as archive:
                if sum(member.file_size for member in archive.infolist()) > 5 * 2**20:
                    raise ValueError("Mirror exceeded budget")
                for name in archive.namelist():
                    if not re.fullmatch(r"(?:case-\d{5}|terminal|worker|owner)\.json", name):
                        raise ValueError("Unexpected mirror file")
                    (out / name).write_bytes(archive.read(name))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("deploy", "launch", "launch-chain", "chain-status", "foreground", "status", "collect"))
    parser.add_argument("deployment")
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--recover-before-dispatch", action="store_true")
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--ticket")
    args = parser.parse_args()
    base = args.deployment
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{1,60}", base) or any(
        not re.fullmatch(r"[A-Za-z0-9-]{1,40}", arm) for arm in args.arms
    ):
        raise ValueError("Invalid package ID or arm")
    if args.ticket is not None and (args.command != "launch" or len(args.arms) != 1
            or args.ticket != args.arms[0]):
        raise ValueError("An additional launch ticket must bind exactly one dispatch arm")
    if args.command == "deploy":
        deploy(base, args.path, args.arms)
    elif args.command == "foreground":
        foreground(base, args.path, args.arms)
    elif args.command in ("launch", "launch-chain"):
        launch(base, args.path, args.recover_before_dispatch, args.arms, args.ticket,
               chain=args.command == "launch-chain")
    elif args.command == "chain-status":
        print(ssh_ps(HEADER + f"Get-Content -Raw -LiteralPath '{ROOT}/{base}/chain-state.json'", 30))
    else:
        collect(base, args.path if args.command == "collect" else None, args.arms)


if __name__ == "__main__":
    main()
