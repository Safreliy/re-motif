param([Parameter(Mandatory=$true)][long]$Deadline)
$ErrorActionPreference='Stop'
$py=(Resolve-Path '..\remotif-time-bec9ea79\.venv\Scripts\python.exe').Path
$cmd = "cmd.exe /d /c """"$py"" -u watch_collect.py $Deadline >> verify.log 2>&1"""
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd;CurrentDirectory=(Get-Location).Path}
if ($r.ReturnValue -ne 0) {throw "Launch failed $($r.ReturnValue)"}
Write-Output "Wrapper PID $($r.ProcessId)"
