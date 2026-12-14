param([Parameter(Mandatory=$true)][string]$Python,
      [Parameter(Mandatory=$true)][ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Run)
$ErrorActionPreference='Stop'
$py=(Resolve-Path $Python).Path
$cwd=(Get-Location).Path
if ((Test-Path "$Run.log") -or (Test-Path "$Run.pid")) {throw "Run already exists"}
if (!(Test-Path "$Run.plan.json")) {throw "Missing plan"}
foreach ($file in Get-ChildItem -Filter *.pid) {
    $jobId = [int](Get-Content $file.FullName)
    if (Get-Process -Id $jobId -ErrorAction SilentlyContinue) {
        throw "Check previous PID $jobId before starting"
    }
}
$cmd = "cmd.exe /d /c """"$py"" -u dispatch_gpu.py $Run > $Run.log 2>&1"""
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd;CurrentDirectory=$cwd}
if ($r.ReturnValue -ne 0) {throw "Process creation failed $($r.ReturnValue)"}
$r.ProcessId | Set-Content "$Run.pid" -Encoding ASCII
Write-Output "Wrapper PID $($r.ProcessId), Python PID in $Run.log"
