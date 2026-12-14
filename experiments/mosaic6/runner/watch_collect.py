"""Detached CPU-only verifier. Consume finished jobs, never feed model selection."""
from pathlib import Path
import os,sys,time,traceback
from collect import read,capture,digest
from queue_runner import save

def run(deadline):
    import msvcrt
    guard=open('verify.lock','a+b')
    guard.seek(0)
    msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
    save('verify.json',dict(pid=os.getpid(),start=time.time(),deadline=deadline))
    spec=read('lock.json')
    pending=set(Path(name).stem for name in spec['plans'])
    errors=[]
    while pending and time.time()<deadline and not any(Path(k).exists() for k in ('STOP','STOP_AUDIT')):
        done=[n for n in pending if Path(n+'.done').exists()]
        if not done:
            if Path('campaign_end.json').exists():break
            time.sleep(3)
            continue
        for name in sorted(done):
            if time.time()>=deadline or any(Path(k).exists() for k in ('STOP','STOP_AUDIT')):break
            meta=Path('publication')/(name+'.receipt')
            try:
                if not meta.exists() or digest(meta.with_suffix('.zip'))!=read(meta)['zip']:
                    capture(name,spec)
            except Exception:
                traceback.print_exc()
                errors.append(name)
            pending.remove(name)
            save('verify_progress.json',dict(last=name,time=time.time(),pending=len(pending),errors=errors))
    save('verify_end.json',dict(pid=os.getpid(),end=time.time(),pending=sorted(pending),errors=errors))

if __name__=='__main__':
    run(int(sys.argv[1]))
