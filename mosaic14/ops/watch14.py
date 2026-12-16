"""Keep one XIV worker alive with an independent absolute UTC stop."""
import ctypes as c
import datetime
import json
import msvcrt
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

STOP = datetime.datetime.fromisoformat("2026-12-16T14:50:00+00:00").timestamp()
guard = open("watch.lock", "a")
msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
k = c.WinDLL("kernel32", use_last_error=True)
k.OpenProcess.restype = k.CreateJobObjectW.restype = c.c_void_p
handle = c.c_void_p
def record(*event):
    with open("raw/watch.jsonl","a") as f:
        print(json.dumps([time.time(),*event]),file=f)
def watch(pid):
    process = handle(k.OpenProcess(0x100101,0,pid))
    if not process: raise c.WinError(c.get_last_error())
    job = handle(k.CreateJobObjectW(None,None))
    if not job or not k.AssignProcessToJobObject(job,process):
        raise c.WinError(c.get_last_error())
    record("attached",pid,STOP)
    try:
        while time.time() < STOP:
            delay = int(min(STOP-time.time(),2)*1000)
            if k.WaitForSingleObject(process,max(delay,0)) == 0:
                record("exited",pid)
                return
            if time.time() >= STOP: break
            try:
                reading = sp.check_output([r"C:\Windows\System32\nvidia-smi.exe",
                    "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits"],timeout=min(2,max(.01,STOP-time.time()))).decode().strip()
                with open("raw/gpu.csv","a") as f: print(time.time(),reading,sep=",",file=f)
            except Exception as error: record("sample_error",str(error))
    finally:
        record("terminate_job",pid,k.TerminateJobObject(job,42))
        k.CloseHandle(job)
        k.CloseHandle(process)

if time.time()<STOP:
    watch(int(sys.argv[1]))
while time.time()+15 < STOP:
    time.sleep(5)
    if shutil.disk_usage("D:/").free<6e9 or shutil.disk_usage("C:/").free<11e9: break
    with open("queue-recovery.log","ab") as f:
        worker=sp.Popen([sys.executable,"-u","ops/queue14.py"],stdout=f,stderr=f)
        watch(worker.pid)
        worker.wait()
record("stopped")
