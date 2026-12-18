"""Signal only this session's idle worker after the final verified holdout run."""
import json
from archive import remote


def main():
    result = remote(r"""
    Set-Location C:\MosaicXVIII
    $ownerId = [int](Get-Content owner.pid)
    if ($ownerId -ne 14584) { throw 'owner mismatch' }
    $tail = Get-Content worker.log -Tail 1 | ConvertFrom-Json
    if (!$tail.idle -or $tail.owner -ne $ownerId) { throw 'worker not idle' }
    if (!(Test-Path runs\sealed-result.json)) { throw 'no final result' }
    if ([IO.DriveInfo]::new('C').AvailableFreeSpace -lt 10GB + 1MB) { throw 'reserve' }
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$ownerId"
    if ($owner.CommandLine -notlike '*mosaic18\ops\worker.py*') {throw 'worker command'}
    New-Item -ItemType File -Path STOP -ErrorAction Stop | Out-Null
    Start-Sleep -Seconds 3
    $live = @(Get-CimInstance Win32_Process -Filter "ProcessId=$ownerId OR ParentProcessId=$ownerId")
    $remaining = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
       Where-Object { $_.CommandLine -match 'mosaic18|MosaicXVIII|return18.py' })
    [PSCustomObject]@{
      owner=$ownerId; utc=[datetime]::UtcNow.ToString('o'); stop=(Test-Path STOP);
      owner_or_children=$live.Count; project_python=$remaining.Count;
      free_c_bytes=[IO.DriveInfo]::new('C').AvailableFreeSpace;
      worker_sha256=(Get-FileHash worker.log).Hash.ToLower();
      sealed_sha256=(Get-FileHash runs\sealed-result.json).Hash.ToLower()
    } | ConvertTo-Json -Compress
    """)
    print(json.dumps(json.loads(result), indent=2))


if __name__ == '__main__':
    main()
