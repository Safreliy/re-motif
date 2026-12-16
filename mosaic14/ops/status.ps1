# Run from a PowerShell host after setting up XIV.
. D:\MosaicXIV\ops\env.ps1
$stop14=[datetimeoffset]::Parse('2026-12-16T14:50:00Z')
$now14=[datetimeoffset]::UtcNow
$processes14=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'")
$workers14=@($processes14 | Where-Object {$_.CommandLine -match 'ops[\\/]queue14\.py'})
$watch14=@($processes14 | Where-Object {$_.CommandLine -match 'ops[\\/]watch14\.py'})
$last14=Get-Content raw\events.jsonl -Tail 1 | ConvertFrom-Json
$dependents14=@($processes14 | Where-Object {
    ($workers14.ProcessId -contains $_.ParentProcessId) -or
    (($last14[1] -eq 'start') -and ($last14[3] -eq $_.ProcessId))
})
$summary14=[ordered]@{
    utc=$now14.ToString('o')
    deadline=$stop14.ToUniversalTime().ToString('o')
    workers=@($workers14 | ForEach-Object {$_.ProcessId})
    watchers=@($watch14 | ForEach-Object {$_.ProcessId})
    children=@($dependents14 | ForEach-Object {$_.ProcessId})
    last=@($last14[0], $last14[1], $last14[2])
    watchdog=@(Get-Content raw\watch.jsonl -Tail 3 | ForEach-Object { [string]$_ })
    gpu=[string](& 'C:\Windows\System32\nvidia-smi.exe' --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader)
    free_D=[IO.DriveInfo]::new('D:\').AvailableFreeSpace
    free_C=[IO.DriveInfo]::new('C:\').AvailableFreeSpace
    expected_count=[int]($now14 -lt $stop14)
}
$summary14 | ConvertTo-Json -Depth 6
