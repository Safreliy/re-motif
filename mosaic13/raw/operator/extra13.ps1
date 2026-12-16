param([switch]$Inspect)
$ErrorActionPreference='Stop'
Set-Location D:\MosaicXIII
$stop=[datetime]::Parse('2026-12-16T10:27:00Z').ToUniversalTime()
$ids='dense_61','shared_61','shared_73','dense_73','shared_89','dense_89'
if($Inspect) { $ids; exit 0 }
$jobs=@(Get-Content -LiteralPath 'timed_queue.jsonl' | ForEach-Object {ConvertFrom-Json $_})
if ($jobs.Count -ne 12) {throw 'Expected 12 initial runs'}
$p=0.0
for($i=0; $i -lt 12; $i++) {
    $r=$jobs[$i]
    if (!$r.ok -or $r.end -le $r.start) { throw 'Initial timing failed' }
    $p=[Math]::Max($p,($r.end-$r.start))
    if ($i -gt 0) {
        $prev=$jobs[$i-1]
        if($r.start -lt $prev.end) {throw 'Overlapping intervals'}
        $p=[Math]::Max($p,($r.end-$prev.end))
        $p=[Math]::Max($p,($r.start-$prev.start))
    }
}
$required=[Math]::Max([double]370,[Math]::Ceiling(6*$p+40))
$now=[datetime]::UtcNow
$remaining=($stop-$now).TotalSeconds
$decision=[pscustomobject]@{utc=$now.ToString("o");p=$p;required=$required;remaining=$remaining;go=($remaining -ge $required);order=$ids}
$msg=$decision | ConvertTo-Json -Compress
Write-Output $msg
$msg | Set-Content -LiteralPath 'timed_decision.json' -Encoding ASCII
if (!$decision.go) {exit 0}
foreach ($job in $ids) {
    if ([DateTime]::UtcNow.AddSeconds(65) -ge $stop) {throw 'Timed series safety reserve'}
    $active=@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match 'watch13' -and $_.CommandLine -match 'MosaicXIII' })
    if ($active.Count -ne 0) {throw 'Another MosaicXIII job'}
    & 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -NonInteractive -File D:\MosaicXIII\launch.ps1 watch13 v6 timed_extra $job
    if ($LASTEXITCODE -ne 0) {throw "Failed: $job"}
}
