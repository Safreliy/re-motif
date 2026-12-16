import subprocess as sp, datetime, time, json, sys, msvcrt, shutil
from pathlib import Path
stop=datetime.datetime.fromisoformat('2026-12-16T14:50:00+00:00').timestamp()
lock=open('queue.lock','a')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
raw=Path('raw')
raw.mkdir(exist_ok=True)
def emit(*a):
    with open(raw/'events.jsonl','a') as f: print(json.dumps([time.time(),*a]),file=f)
emit('boot',stop)
jobs={k+'_rep17':['ops/replica/train.py','--config','ops/replica/'+k+'.json','--data','D:/MosaicXIII/data','--out','raw/'+k+'_rep17'] for k in ['hier','flat']}
while time.time()<stop:
    if Path('jobs.json').exists():
        try: jobs.update(json.loads(Path('jobs.json').read_text()))
        except ValueError: pass
    for name,args in jobs.items():
        done=raw/(name+'.rc')
        if done.exists(): continue
        if shutil.disk_usage('D:/').free<6e9 or shutil.disk_usage('C:/').free<11e9: sys.exit(2)
        with open(raw/(name+'.log'),'ab') as f:
            p=sp.Popen([sys.executable,'-u',*args],stdout=f,stderr=f)
            emit('start',name,p.pid,args)
            while p.poll() is None:
                if time.time()>=stop or Path(name+'.cancel').exists():
                    p.kill()
                    p.wait()
                    break
                time.sleep(.1)
            emit('end',name,p.returncode)
            done.write_text(str(p.returncode))
        break
    else: time.sleep(1)
emit('stop')
