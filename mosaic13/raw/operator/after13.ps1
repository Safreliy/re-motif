param([switch]$Inspect)
$ErrorActionPreference = 'Stop'
Set-Location D:\MosaicXIII
$stop = [datetime]::Parse("2026-12-16T10:27:00Z").ToUniversalTime()
function Get-MosaicWorker {
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match 'watch13' -and $_.CommandLine -match 'MosaicXIII' }
}
function Assert-Idle {
    if (@(Get-MosaicWorker).Count -ne 0) { throw "Worker conflict" }
    if ([datetime]::UtcNow.AddSeconds(65) -ge $stop) { throw 'Time reserve' }
}
function Assert-Complete($name) {
    $plan=Get-Content -Raw $name | ConvertFrom-Json
    if ([datetime]::Parse($plan.stop).ToUniversalTime() -ne $stop) {throw "Stale cutoff $name"}
    $ok = @(Get-Content queue.jsonl | ForEach-Object { ConvertFrom-Json $_ } | Where-Object { $_.ok } | ForEach-Object { $_.name })
    foreach ($id in $plan.jobs.psobject.Properties.Name) {
        if ($id -notin $ok) {throw "Missing job $id"}
    }
}
$active=@(Get-MosaicWorker)
if ($active.Count -ne 1 -or $active[0].ProcessId -ne 800 -or $active[0].CommandLine -notmatch 'followup') {
    throw 'Expected a single active followup stage'
}
$remaining = [int]($stop - [datetime]::UtcNow).TotalMilliseconds
if ($remaining -le 0) { throw 'Deadline' }
Write-Output ([datetime]::UtcNow.ToString("o")+" monitoring PID 800. Limit "+$stop.ToString("o"))
if ($Inspect) { exit 0 }
if (!(Get-Process -Id 800).WaitForExit($remaining)) { throw 'Deadline hit in followup' }
foreach($name in 'runs/adaptive_plan.json','repeats.json','longer.json','scale.json') { Assert-Complete $name }
Assert-Idle
$exe = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
Write-Output ([datetime]::UtcNow.ToString("o")+" starting timed comparisons")
& $exe -NoProfile -NonInteractive -File D:\MosaicXIII\timed13.ps1
if ($LASTEXITCODE -ne 0) { throw 'Timed series interrupted' }
foreach ($plan in 'skip_confirmation.json','widths.json','balanced.json') {
    Assert-Idle
    Write-Output ([datetime]::UtcNow.ToString("o")+" starting "+$plan)
    & $exe -NoProfile -NonInteractive -File D:\MosaicXIII\launch.ps1 watch13 v6 runner $plan
    if ($LASTEXITCODE -ne 0) { throw "Problem in $plan" }
    Assert-Complete $plan
}
Write-Output ([datetime]::UtcNow.ToString("o")+" after13 complete")
