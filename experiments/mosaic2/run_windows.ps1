param([Parameter(Mandatory=$true)][string]$Python,
      [Parameter(Mandatory=$true)][ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Run,
      [ValidatePattern('^[a-f0-9]{7,40}$')][string]$Commit,
      [ValidateSet("run_final","bench")][string]$Module="run_final")
$ErrorActionPreference='Stop'
$py=(Resolve-Path $Python).Path
$cwd=(Get-Location).Path
if ((Test-Path "docs/mosaic2/raw/$Run") -or (Test-Path "$Run.log") -or (Test-Path "$Run.pid")) {
    throw "Run $Run already exists"
}
foreach ($file in Get-ChildItem -Filter *.pid) {
    $jobId = [int](Get-Content $file.FullName)
    if (Get-Process -Id $jobId -ErrorAction SilentlyContinue) {
        throw "Check previous PID $jobId before starting"
    }
}
$cmd = "cmd.exe /d /c """"$py"" -u -m experiments.mosaic2.$Module $Run $Commit > $Run.log 2>&1"""
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd;CurrentDirectory=$cwd}
if ($r.ReturnValue -ne 0) {throw "Process creation failed $($r.ReturnValue)"}
$r.ProcessId | Set-Content "$Run.pid" -Encoding ASCII
Write-Output "Wrapper PID $($r.ProcessId), Python PID in $Run.log"
