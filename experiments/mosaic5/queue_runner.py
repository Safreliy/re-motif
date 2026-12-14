"""One detached dispatcher. Upload plan under temporary name, then rename *.plan."""
import json, os, subprocess, sys, time, threading, hashlib
from pathlib import Path


def save(path, obj):
    tmp = Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
    for i in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(.05)
    tmp.replace(path)


def telemetry():
    fields = 'utilization.gpu,memory.used,power.draw,temperature.gpu'
    while not stop.is_set():
        start = time.time()
        try:
            row = subprocess.check_output(['nvidia-smi','--query-gpu='+fields,
                                           '--format=csv,noheader,nounits'],timeout=3)
            samples.append([time.time(), *map(float,row.decode().splitlines()[0].split(','))])
            save(f'monitor_{os.getpid()}.json', samples)
        except Exception as e:
            print(e)
        stop.wait(max(.1, start+4-time.time()))


def dispatch(deadline):
    while time.time()<deadline and not Path('STOP').exists():
        plans = [p for p in sorted(Path().glob('*.plan'))
                 if not p.with_suffix('.done').exists() and not p.with_suffix('.failed').exists()]
        if not plans:
            time.sleep(1)
            continue
        plan = plans[0]
        # Each invocation is isolated. Completed per-job records survive interruption.
        info = dict(plan=plan.name,start=time.time(),sha256=hashlib.sha256(plan.read_bytes()).hexdigest())
        with open(plan.with_suffix('.log'),'ab') as log:
            proc = subprocess.Popen([sys.executable,'-u',json.loads(plan.read_bytes()).get('entry','trainer.py'),str(plan)],
                                    stdout=log,stderr=subprocess.STDOUT)
            info['pid'] = proc.pid
            save(plan.with_suffix('.pid.json'),info)
            while proc.poll() is None:
                if time.time()>=deadline or Path('STOP').exists() or plan.with_suffix('.cancel').exists():
                    proc.kill()
                    proc.wait()
                    break
                time.sleep(.5)
        info.update(end=time.time(),code=proc.returncode)
        save(plan.with_suffix('.done' if proc.returncode==0 else '.failed'),info)
        print(info)


if __name__ == '__main__':
    import msvcrt
    lock = open('runner.lock','a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    stop = threading.Event()
    samples = []
    deadline = float(sys.argv[1])
    save('runner.json',dict(pid=os.getpid(),start=time.time(),deadline=deadline))
    thread = threading.Thread(target=telemetry)
    thread.start()
    try:
        dispatch(deadline)
    finally:
        stop.set()
        thread.join()
        save('stopped.json',dict(pid=os.getpid(),end=time.time()))
