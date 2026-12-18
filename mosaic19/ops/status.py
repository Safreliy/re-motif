"""Operator-only readout. Never copy raw process command lines, model files or job logs."""
import base64,json,subprocess,sys
from pathlib import Path
PS=r"""
$ErrorActionPreference='Stop'
Set-Location E:\MosaicXIX
$jobs=@(Get-ChildItem queue -Filter '*.done' | ForEach-Object {
  $j=Get-Content $_.FullName -Raw | ConvertFrom-Json
  [pscustomobject]@{id=$_.BaseName;code=$j.code;seconds=$j.seconds;pid=$j.pid}
})
$pending=@(Get-ChildItem queue -Filter '*.pid'|Where-Object {!(Test-Path ('queue\'+$_.BaseName+'.done'))} | ForEach-Object {$_.BaseName})
$progress=@(foreach ($id in $pending) {
  $path='queue\'+$id+'.log'
  if ((Test-Path $path) -and ($id -match '^\d{3}$')) {
    $lines=Get-Content $path -Tail 12
    $layer=$null
    foreach ($line in $lines) {
      if ($line -match '^(?:loaded|layer|verified) (\d+)\b') { $layer=[int]$Matches[1] }
      if ($line -match '"layer":\s*(\d+)') { $layer=[int]$Matches[1] }
    }
    $file=Get-Item $path
    [pscustomobject]@{id=$id; layer=$layer; log_bytes=$file.Length; idle_s=[int]([DateTime]::UtcNow-$file.LastWriteTimeUtc).TotalSeconds}
  }
})
$f=Get-ChildItem model -Filter '*.safetensors*' | Where-Object {$_.Name.StartsWith('model-')}
$o=[pscustomobject]@{
  health=(Get-Content heartbeat -Raw | ConvertFrom-Json)
  bytes=($f|Measure-Object Length -Sum).Sum
  complete=@($f|Where-Object {$_.Extension -eq '.safetensors'}|ForEach-Object {[int]$_.Name.Substring(6,5)})
  partial=@($f|Where-Object {$_.Extension -eq '.partial'}|ForEach-Object {@{id=[int]$_.Name.Substring(6,5);bytes=$_.Length}})
  pending=$pending
  progress=$progress
  jobs=$jobs
}
$o|ConvertTo-Json -Depth 5 -Compress
"""
def main():
    command='powershell -NoProfile -EncodedCommand '+base64.b64encode(PS.encode('utf-16le')).decode()
    obj=json.loads(subprocess.check_output(['ssh','gpu-5070-ti',command],stderr=subprocess.DEVNULL,timeout=45))
    print(obj['health'],'actual shard bytes',obj['bytes'],'complete',obj['complete'])
    print('partials',obj['partial'],'active',obj['pending'])
    print('progress',obj['progress'])
    print('failed',[(x['id'],x['code']) for x in obj['jobs'] if x['code']])
    if len(sys.argv)>1:
        print('requested',[x for x in obj['jobs'] if x['id'] in sys.argv])
    Path('scratch/status.json').write_text(json.dumps(obj))
if __name__=='__main__': main()
