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
function Get-LongReserve {
    $wall=@(Get-Content queue.jsonl | ForEach-Object {ConvertFrom-Json $_} |
        Where-Object {$_.ok -and $_.name -match '^(evo(_random|_matched)?|alt)_[0-9]+$'} |
        ForEach-Object {[double]$_.end - [double]$_.start})
    if (!$Inspect -and $wall.Count -ne 21) {throw 'Missing matched or alt durations'}
    if ($wall.Count -lt 12) {throw 'Missing B durations'}
    $max=($wall | Measure-Object -Maximum).Maximum
    # Allow one second between launches and ten seconds for a cold process start.
    $threshold=[Math]::Max([double]760, [Math]::Ceiling([Math]::Max(5*(2*$max + 1) + 10 + 204 + 1, 6*(2*$max + 1) + 10 + 40)))
    Write-Output $threshold
}
$parent=Get-CimInstance Win32_Process -Filter "Name='powershell.exe' AND ProcessId=17992"
if ($parent.CommandLine -notmatch 'MosaicXIII\\after13\.ps1' -or $parent.CreationDate.ToUniversalTime().ToString('o') -ne '2026-12-16T07:56:59.8467010Z') {throw 'Unexpected prior stage'}
$remaining=[int]($stop-[datetime]::UtcNow).TotalMilliseconds
if ($remaining -le 0) { throw 'Deadline' }
Write-Output ([datetime]::UtcNow.ToString("o")+" monitoring PID 17992 until "+$stop.ToString('o'))
if ($Inspect) {Get-LongReserve; exit 0}
if (!(Get-Process -Id 17992).WaitForExit($remaining)) {throw 'Deadline hit'}
foreach ($plan in 'skip_confirmation.json','widths.json','balanced.json') { Assert-Complete $plan }
$exe='C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
foreach ($plan in 'both.json','matched.json','lowlr.json','alt.json','long_b.json') {
    if ($plan -eq 'long_b.json') {
        $required=Get-LongReserve
        $remaining=($stop - [datetime]::UtcNow).TotalSeconds
        Write-Output ([datetime]::UtcNow.ToString('o')+" long_b required=$required remaining=$remaining")
        if ($remaining -lt $required) {break}
    }
    if ($plan -eq 'alt.json' -and [datetime]::UtcNow.AddSeconds(220) -ge $stop) {
        Write-Output 'Skipping alt for time reserve'
        break
    }
    $loader='v6'
    if ($plan -eq 'matched.json') { $loader='v7' }
    Assert-Idle
    Write-Output ([datetime]::UtcNow.ToString("o")+" starting "+$plan)
    & $exe -NoProfile -NonInteractive -File D:\MosaicXIII\launch.ps1 watch13 $loader runner $plan
    if ($LASTEXITCODE -ne 0) { throw "Problem in $plan" }
    Assert-Complete $plan
}
& $exe -NoProfile -NonInteractive -File D:\MosaicXIII\extra13.ps1
if ($LASTEXITCODE -ne 0) { throw 'Problem in extra13' }
Write-Output ([datetime]::UtcNow.ToString("o")+" reserve13 complete")
