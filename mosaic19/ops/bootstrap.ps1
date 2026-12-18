# Run from an operator session. The control script itself can be piped over SSH.
param([ValidateSet('prepare','start','status','stop')] [string]$Action='status')
$ErrorActionPreference='Stop'
$root='E:\MosaicXIX'
$disk=Get-Partition -DriveLetter E | Get-Disk
$volume=Get-Volume -DriveLetter E
if ($disk.Number -ne 1 -or $disk.FriendlyName -ne 'XPG GAMMIX S11 Pro' -or
    $volume.FileSystem -ne 'NTFS' -or $volume.FileSystemLabel) { throw 'Wrong target disk' }
function Test-XIXDirectory([string]$Path) {
    $item=Get-Item -LiteralPath $Path -Force
    if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Unsafe directory $Path"
    }
}
Test-XIXDirectory 'E:\'
if ($Action -eq 'prepare') {
    if (Test-Path -LiteralPath $root) { throw 'Already prepared or occupied' }
    if ($volume.SizeRemaining -lt (60165780266 + 15GB)) { throw 'Insufficient space' }
    New-Item -ItemType Directory -Path $root | Out-Null
}
Test-XIXDirectory $root
Set-Location -LiteralPath $root
foreach ($dir in 'model','data','runs','summaries','mosaic19','tmp','queue') {
    if ($Action -eq 'prepare') { New-Item -ItemType Directory -Path $dir | Out-Null }
    Test-XIXDirectory $dir
}
$env:TEMP=$env:TMP="$root\tmp"
$env:PYTHONDONTWRITEBYTECODE='1'
if ($Action -eq 'prepare') {
    $rev='96ea0a8503cae69ab63ba4710bce595e50d2998e'
    curl.exe -fsS "https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B-FP8/revision/${rev}?blobs=true" -o meta.tmp
    if ($LASTEXITCODE -or (Get-Content meta.tmp -Raw|ConvertFrom-Json).sha -ne $rev) {throw 'Metadata check failed'}
    Move-Item -LiteralPath meta.tmp -Destination meta.json
    return
}
function Get-XIXProcesses {
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='cmd.exe'" |
        Where-Object { $_.CommandLine -match '(?i)mosaic19[\\/]ops[\\/](host\.py|start\.cmd)' } |
        Select-Object ProcessId,ParentProcessId,Name
}
$active=@(Get-XIXProcesses)
if ($Action -eq 'start') {
    if ($active.Count -or (Test-Path STOP)) { throw 'Already running or STOP present' }
    if ([datetime]::UtcNow -ge [datetime]'2026-12-19T12:23:00Z' -or $volume.SizeRemaining -lt 15GB) { throw 'Run window closed or low free space' }
    Test-XIXDirectory "$root\mosaic19\ops"
    $result=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd.exe /c $root\mosaic19\ops\start.cmd"}
    if ($result.ReturnValue) { throw 'Could not launch' }
    Start-Sleep -Seconds 4
}
if ($Action -eq 'stop') {
    if (!(Test-Path STOP)) { New-Item -ItemType File -Path STOP | Out-Null }
    Start-Sleep -Seconds 5
}
$active=@(Get-XIXProcesses)
$active
if (Test-Path heartbeat) { Get-Content -LiteralPath heartbeat -Raw }
(Get-Volume -DriveLetter E).SizeRemaining
if ($Action -eq 'stop' -and $active.Count) { throw 'Controller still present' }
if ($Action -eq 'start' -and !$active.Count) { throw 'Check host.log' }
