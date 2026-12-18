"""Read-only NVML monitoring. Device totals include the desktop and unrelated processes."""
import ctypes as c
import json,time,os,sys
from pathlib import Path

class Memory(c.Structure):
    _fields_=[(k,c.c_uint64) for k in ('total','free','used')]

def ok(code):
    if code: raise RuntimeError(f'nvml status {code}')

def main(numbers):
    assert all(n.isdigit() and len(n)==3 for n in numbers)
    assert Path.cwd()==Path('E:/MosaicXIX')
    active=[Path('queue')/n for n in numbers]
    hard_stop=min(time.time()+3600,1797682980)
    if time.time()>=hard_stop or Path('STOP').exists(): return
    log=Path('summaries')/f'ops_nvml_{numbers[0]}_{os.getpid()}.csv'
    api=c.WinDLL('C:/Windows/System32/nvml.dll')
    ok(api.nvmlInit_v2())
    device=c.c_void_p()
    try:
        ok(api.nvmlDeviceGetHandleByIndex_v2(0,c.byref(device)))
        memory=Memory()
        with log.open('x') as out:
            print('unix_s,job,total_B,free_B,used_B',file=out,flush=True)
            while time.time()<hard_stop and not Path('STOP').exists():
                if time.time()-Path('heartbeat').stat().st_mtime>15: break
                pending=[p for p in active if not p.with_suffix('.done').exists()]
                if not pending: break
                for job in pending:
                    if not job.with_suffix('.pid').exists(): continue
                    ok(api.nvmlDeviceGetMemoryInfo(device,c.byref(memory)))
                    print(f'{time.time():.3f},{job.name},{memory.total},{memory.free},{memory.used}',file=out,flush=True)
                    break
                else:
                    ok(api.nvmlDeviceGetMemoryInfo(device,c.byref(memory)))
                    print(f"{time.time():.3f},pre{pending[0].name},{memory.total},{memory.free},{memory.used}",file=out,flush=True)
                time.sleep(.5)
    finally:
        api.nvmlShutdown()

if __name__=='__main__': main(sys.argv[1:])
