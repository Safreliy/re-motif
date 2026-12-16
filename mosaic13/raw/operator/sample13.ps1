$ErrorActionPreference='Stop'
Set-Location 'D:\MosaicXIII'
$env:TEMP=$env:TMP='D:\MosaicXIII\temp'
$env:PATH='C:\Windows\System32;C:\Windows'
$end = [datetime]::Parse('2026-12-16T10:27:00Z').ToUniversalTime()
'utc,util_percent,used_MiB,temperature_C,power_W'
while ([datetime]::UtcNow -lt $end) {
    $line = & 'C:\Windows\System32\nvidia-smi.exe' --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'GPU sampling failed' }
    [datetime]::UtcNow.ToString('o') + ',' + $line
    Start-Sleep -Seconds 15
}
