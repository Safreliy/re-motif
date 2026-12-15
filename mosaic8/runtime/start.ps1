# Run from a dedicated experiment directory containing mosaic8/, with ../deps.
param(
  [Parameter(Mandatory=$true)] [string]$Python,
  [Parameter(Mandatory=$true)] [DateTimeOffset]$Deadline
)
$ErrorActionPreference = 'Stop'
$Root = (Get-Location).Path
$Exe = (Resolve-Path $Python).Path
$Worker = (Resolve-Path .\mosaic8\runtime\worker.py).Path
if ((Test-Path STOP) -or $Deadline -le [DateTimeOffset]::UtcNow) {
    throw 'Existing STOP marker or deadline in the past'
}
if (Test-Path worker.pid) {
    $WorkerID = [int](Get-Content worker.pid -Raw)
    if (Get-Process -Id $WorkerID -ErrorAction SilentlyContinue) {
        throw "Check worker.pid first, PID $WorkerID is active"
    }
}
$Cmd = '"{0}" -u "{1}" {2}' -f $Exe,$Worker,$Deadline.ToUnixTimeSeconds()
$Reply = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine=$Cmd
    CurrentDirectory=$Root
}
if ($Reply.ReturnValue -ne 0) { throw "Win32_Process.Create returned $($Reply.ReturnValue)" }
$Reply
