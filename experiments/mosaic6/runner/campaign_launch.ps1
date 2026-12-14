param([Parameter(Mandatory=$true)][long]$Deadline,[Parameter(Mandatory=$true)][string]$Hash)
$ErrorActionPreference='Stop'
if($Hash -notmatch '^[a-f0-9]{64}$'){throw 'Invalid lock digest'}
$py=(Resolve-Path '..\remotif-time-bec9ea79\.venv\Scripts\python.exe').Path
$cmd = "cmd.exe /d /c """"$py"" -u campaign.py start $Hash $Deadline >> campaign.log 2>&1"""
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd;CurrentDirectory=(Get-Location).Path}
if ($r.ReturnValue -ne 0) {throw "Launch failed $($r.ReturnValue)"}
Write-Output "Wrapper PID $($r.ProcessId)"
