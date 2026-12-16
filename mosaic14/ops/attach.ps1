. D:\MosaicXIV\ops\env.ps1
$q=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {$_.CommandLine -match 'ops[\\/]queue14\.py'})
if($q.Count -ne 1){throw 'Expected one queue'}
$id14=$q[0].ProcessId
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=('powershell -NoProfile -ExecutionPolicy Bypass -Command ". D:\MosaicXIV\ops\env.ps1; & $py -u ops\watch14.py '+$id14+' *> watch.log"');CurrentDirectory=$r}
