$ErrorActionPreference = "Stop"
Set-Location -LiteralPath 'C:\MosaicXVII'
$owner = [int](Get-Content -LiteralPath owner.pid)
if ($owner -ne 27100) { throw "Unexpected session" }
$stopUtc = [DateTimeOffset]::Parse("2026-12-18T03:07:10Z").UtcDateTime
if ([DateTime]::UtcNow -gt $stopUtc.AddSeconds(30)) { throw "Expired session" }
while ([DateTime]::UtcNow -lt $stopUtc) { Start-Sleep -Milliseconds 250 }
$latest = Get-Content -LiteralPath worker.log -Tail 1 | ConvertFrom-Json
[IO.File]::WriteAllText("C:\MosaicXVII\STOP", [DateTime]::UtcNow.ToString('o'))
Start-Sleep -Seconds 3
$live = @(Get-CimInstance -ClassName Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.ProcessId -eq $owner -or $_.ParentProcessId -eq $owner -or
        $_.CommandLine -match 'MosaicXVII|mosaic17[\\/]' } |
    Select-Object -ExpandProperty ProcessId)
[pscustomobject]@{
    observedUtc = [DateTime]::UtcNow.ToString("o")
    stopUtc = [string](Get-Content -LiteralPath STOP)
    worker = $owner
    latest = $latest
    liveExperimentPids = $live
    freeBytes = [IO.DriveInfo]::new("C").AvailableFreeSpace
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath runs\stop.json -Encoding ASCII
Get-Content -LiteralPath runs\stop.json
if ($live.Count) { throw "Live experiment PID" }
