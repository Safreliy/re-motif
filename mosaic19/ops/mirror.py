"""Local incremental summaries mirror. Run from repository root."""
import base64,subprocess,time,sys,hashlib,re
from pathlib import Path
root=Path('scratch/mirror')
root.mkdir(exist_ok=True,parents=True)
def update():
    hashes=[p.name+"="+hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()]
    ps=r"""
    cd E:\MosaicXIX
    $known=([Console]::ReadLine()).Split(',')
    $total=0
    foreach($dir in 'summaries','prose\summaries'){
      foreach($f in (Get-ChildItem $dir -File -ErrorAction SilentlyContinue)){
        if (($f.Attributes -band 1024) -or $f.Length -gt 8MB -or $f.Name -notmatch '^[a-z0-9_.-]+\.(jsonl?|csv|tsv)$'){continue}
        $total+=$f.Length
        if($total -gt 275MB){throw 'summary cap'}
        try {
          $h=[IO.File]::Open($f.FullName,'Open','Read','ReadWrite, Delete')
          try {
            if ($h.Length -gt 8MB) {continue}
            $b=[byte[]]::new($h.Length)
            if ($h.Read($b,0,$b.Length) -ne $b.Length) {continue}
          } finally { $h.Dispose() }
        } catch { continue }
        $sha=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($b)).Replace('-','')
        if($known -notcontains ($f.Name+"="+$sha)){Write-Output ($f.Name+' '+[Convert]::ToBase64String($b))}
      }
    }
    """
    cmd='powershell -NoProfile -EncodedCommand '+base64.b64encode(ps.encode('utf-16le')).decode()
    out=subprocess.check_output(['ssh','gpu-5070-ti',cmd],input=(',' .join(hashes)+'\n').encode(),timeout=120,stderr=subprocess.DEVNULL)
    for line in out.splitlines():
        name,encoded=line.split(b' ',1)
        if not re.fullmatch(rb'[\w.-]+\.(jsonl?|csv|tsv)',name): continue
        data=base64.b64decode(encoded,validate=True)
        if b'x-amz-' in data.lower() or sum(p.stat().st_size for p in root.iterdir())+len(data)>290000000: continue
        p=root/name.decode()
        tmp=p.with_suffix('.incoming')
        tmp.write_bytes(data)
        tmp.replace(p)
        print(p,len(data),flush=True)
if __name__=='__main__':
    while time.time()<1797682980 and not Path('scratch/STOP').exists():
        try: update()
        except subprocess.SubprocessError as e: print(type(e).__name__,flush=True)
        if '--loop' not in sys.argv: break
        time.sleep(600)
