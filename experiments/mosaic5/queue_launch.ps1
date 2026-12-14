param([Parameter(Mandatory=$true)][long]$Deadline)
$ErrorActionPreference='Stop'
$py=(Resolve-Path '..\remotif-time-bec9ea79\.venv\Scripts\python.exe').Path
if(Test-Path runner.json) {
  $old=(Get-Content runner.json | ConvertFrom-Json).pid
  if(Get-Process -Id $old -ErrorAction SilentlyContinue){throw "Active PID $old"}
}
$cmd = "cmd.exe /d /c """"$py"" -u queue_runner.py $Deadline >> runner.log 2>&1"""
$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd;CurrentDirectory=(Get-Location).Path}
if ($r.ReturnValue -ne 0) {throw "Launch failed $($r.ReturnValue)"}
Write-Output "Wrapper PID $($r.ProcessId)"
