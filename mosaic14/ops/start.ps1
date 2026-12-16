. D:\MosaicXIV\ops\env.ps1
if([datetime]::UtcNow -ge [datetime]'2026-12-16T14:50:00Z'){throw 'expired'}
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='powershell -NoProfile -ExecutionPolicy Bypass -Command ". D:\MosaicXIV\ops\env.ps1; & $py -u ops\queue14.py *> queue.log"';CurrentDirectory=$r}
