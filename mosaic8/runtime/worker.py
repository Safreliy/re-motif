"""Run from the experiment root. Atomic submission: rename a JSON argv list to jobs/<priority>-<id>.job."""
import os,sys,time,subprocess,json,threading
from pathlib import Path
root=Path.cwd()
os.environ.update(PYTHONPATH=str(root.parent/'deps')+os.pathsep+str(root),PYTHONUTF8='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='6')
jobs=Path('jobs')
jobs.mkdir(exist_ok=True)
deadline=float(sys.argv[1])
def monitor():
    with open('power.csv','a') as f:
        while True:
            subprocess.run(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'],stdout=f)
            time.sleep(4)
def event(**kw):
    with open('events.jsonl','a') as f:
        print(json.dumps(dict(time=time.time(),**kw)),file=f)
threading.Thread(target=monitor,daemon=True).start()
event(worker=os.getpid(),deadline=deadline)
Path('worker.pid').write_text(str(os.getpid()))
def live():
    return time.time()<deadline and not Path('STOP').exists()
while live():
    for j in sorted(jobs.glob('*.job')):
        if j.with_suffix('.done').exists() or j.with_suffix('.fail').exists(): continue
        try:
            args=json.loads(j.read_text(encoding='utf-8'))
            with j.with_suffix('.log').open('ab') as f:
                p=subprocess.Popen([sys.executable,'-u',*args],stdout=f,stderr=f)
                event(job=j.stem,args=args,pid=p.pid)
                while p.poll() is None:
                    if not live() or j.with_suffix('.cancel').exists():
                        p.kill()
                        p.wait()
                        break
                    time.sleep(.5)
                result=p.returncode
        except Exception as e:
            event(job=j.stem,error=str(e))
            result=-1
        event(job=j.stem,result=result)
        j.with_suffix('.fail' if result else '.done').write_text(str(result))
        break
    else: time.sleep(1)
event(stopped=True)
