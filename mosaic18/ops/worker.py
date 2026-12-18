"""Windows operator. queue.json is a replaceable list of {id,args,gib}."""
import ctypes as c
import datetime as dt
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

deadline = dt.datetime.fromisoformat("2026-12-18T12:02:30+00:00").timestamp()
assert Path.cwd() == Path(r"C:\MosaicXVIII") and time.time() < deadline
lock = open("owner.lock", "a+b")
lock.seek(0)
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
Path("owner.pid").write_text(str(os.getpid()))
k = c.WinDLL("kernel32", use_last_error=True)
k.CreateJobObjectW.restype = c.c_void_p
job = c.c_void_p(k.CreateJobObjectW(None, None))
# JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64, KILL_ON_JOB_CLOSE.
limits = c.create_string_buffer(144)
c.c_uint32.from_buffer(limits, 16).value = 0x2000
if not job or not k.SetInformationJobObject(job, 9, limits, 144) or not k.AssignProcessToJobObject(job, c.c_void_p(-1)):
    raise c.WinError(c.get_last_error())


def free():
    return shutil.disk_usage(".").free / 2**30


def guard():
    while True:
        try:
            if time.time() >= deadline or free() < 10.12 or Path("STOP").exists():
                os._exit(75)
        except Exception:
            os._exit(76)
        time.sleep(.5)


threading.Thread(target=guard, daemon=True).start()
logs = Path("logs")
logs.mkdir(exist_ok=True)


def event(**kw):
    print(json.dumps(dict(t=time.time(), owner=os.getpid(), free=free(), **kw)), flush=True)


while True:
    try:
        queue = json.loads(Path("queue.json").read_text("utf-8-sig"))
        for task in queue:
            name = task["id"]
            assert re.fullmatch("[a-zA-Z0-9_-]+", name)
            path = logs / (name + ".log")
            if path.exists() or free() < 10.20 + task.get("gib", 1.65):
                continue
            with path.open("xb") as out:
                event(start=task)
                proc = subprocess.Popen([sys.executable, "-u", *task["args"]], stdout=out, stderr=subprocess.STDOUT)
                while True:
                    event(active=name, pid=proc.pid)
                    try:
                        proc.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                event(end=name, code=proc.returncode)
            break
        else:
            event(idle=True)
            time.sleep(5)
    except Exception as exc:
        event(error=str(exc))
        time.sleep(5)
