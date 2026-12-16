param([switch]$Inspect)
$ErrorActionPreference='Stop'
Set-Location 'D:\MosaicXIII'
$stop=[datetime]::Parse('2026-12-16T10:27:00Z').ToUniversalTime()
$previous=Get-CimInstance Win32_Process -Filter "Name='powershell.exe' AND ProcessId=20100"
if ($previous.CommandLine -notmatch 'MosaicXIII\\reserve13\.ps1' -or $previous.CreationDate.ToUniversalTime().ToString('o') -ne '2026-12-16T09:09:37.5434500Z') {throw 'Unexpected prior stage'}
$ms=[int]($stop - [datetime]::UtcNow).TotalMilliseconds
if ($ms -le 0) {throw 'Deadline'}
Write-Output ([datetime]::UtcNow.ToString("o")+" monitoring PID 20100 until "+$stop.ToString("o"))
if ($Inspect) {exit 0}
if (!(Get-Process -Id 20100).WaitForExit($ms)) {throw 'Deadline waiting for reserve13'}
$extra=Get-Content -Raw -LiteralPath 'timed_decision.json' | ConvertFrom-Json
if ($extra.go) {
    $names=@(Get-Content -LiteralPath timed_queue.jsonl | ForEach-Object { ConvertFrom-Json $_ } | Where-Object {$_.ok} | ForEach-Object {$_.name})
    foreach($name in $extra.order) {if ($name -notin $names) {throw 'Incomplete timed extra'}}
}
$active=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'watch13' -and $_.CommandLine -match 'MosaicXIII' })
if ($active.Count -ne 0) {throw 'Worker conflict'}
$now=[datetime]::UtcNow
$remaining=($stop - $now).TotalSeconds
$record=[pscustomobject]@{utc=$now.ToString("o");remaining=$remaining;required=210;go=($remaining -ge 210)}
$msg=$record | ConvertTo-Json -Compress
Write-Output $msg
$msg | Set-Content -LiteralPath 'batch_decision.json' -Encoding ASCII
if (!$record.go) {exit 0}
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -NonInteractive -File D:\MosaicXIII\launch.ps1 watch13 v6 batch_inference
if ($LASTEXITCODE -ne 0) {throw 'Batched inference failed'}
Write-Output ([datetime]::UtcNow.ToString("o")+" batched inference complete")
