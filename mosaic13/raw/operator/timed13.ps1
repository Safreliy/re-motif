$ErrorActionPreference='Stop'
Set-Location D:\MosaicXIII
$jobs = 'shared_17','tied_17','dense_17','narrow_17','narrow_29','dense_29','tied_29','shared_29','dense_43','shared_43','narrow_43','tied_43'
$stop=[datetime]::Parse('2026-12-16T10:27:00Z').ToUniversalTime()
foreach ($job in $jobs) {
    if ([DateTime]::UtcNow.AddSeconds(65) -ge $stop) {throw 'Time reserve reached'}
    if (Test-Path -LiteralPath ("timed\"+$job+".jsonl")) {
        $row=Get-Content -Raw ("timed\"+$job+".jsonl") | ConvertFrom-Json
        if ($row.job -ne $job -or $row.train_s -lt 48) {throw "partial run $job"}
        continue
    }
    $active=@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match 'watch13' -and $_.CommandLine -match 'MosaicXIII' })
    if ($active.Count -ne 0) { throw 'Another worker in this study' }
    & 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -NonInteractive -File D:\MosaicXIII\launch.ps1 watch13 v6 timed_job $job
    if ($LASTEXITCODE -ne 0) { throw "Failed: $job" }
}
if ([DateTime]::UtcNow.AddSeconds(20) -lt $stop) {
    $active=@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match 'watch13' -and $_.CommandLine -match 'MosaicXIII' })
    if ($active.Count -ne 0) { throw 'Another worker in this study' }
    & 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -NonInteractive -File D:\MosaicXIII\launch.ps1 watch13 v6 grad_series
}
