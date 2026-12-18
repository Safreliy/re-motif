import subprocess,sys,time,json,re
from pathlib import Path
# Wake on job writes or completed shard renames. A bounded wait permits live upgrades.
import ctypes
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.FindFirstChangeNotificationW.restype=ctypes.c_void_p
events=(ctypes.c_void_p*2)(
    kernel.FindFirstChangeNotificationW('queue',False,0x11),
    kernel.FindFirstChangeNotificationW('model',False,1))
priority={i:n for n,i in enumerate(['114','115','163','204','117','177','178','189','190','290','123','166','179','180','216','296','284','167','141','217','172','273','185','186','257','258','265','268','274','275','218','219','220','221','276','277','278'])}
def order(p):
    return (priority.get(p.stem,len(priority)),p.name)
for p in sorted(Path('queue').glob('*.job'),key=order):
    done=p.with_suffix('.done')
    if done.exists(): continue
    try:
        args=json.loads(p.read_bytes())
        if isinstance(args,dict):
            if args.get("requires"):
                needs=args["requires"]
                needs=needs if isinstance(needs,list) else [needs]
                deps=[p.with_name(str(n)+".done") for n in needs]
                if any(not d.exists() or json.loads(d.read_bytes())["code"] for d in deps): continue
            ready=True
            for i,n in args.get("limits",{}).items():
                file=Path(f"model/model-{int(i):05}-of-00033.safetensors")
                if not file.exists():
                    partial=Path(str(file)+".partial")
                    if not partial.exists() or partial.stat().st_size<n: ready=False
            if not ready: continue
            args=args["argv"]
    except (ValueError, OSError): continue
    timeout=int(args.pop(0))
    assert re.fullmatch(r'mosaic19[.\w]+',args[0])
    with p.with_suffix('.log').open('ab') as h:
        start=time.time()
        proc=subprocess.Popen([sys.executable,'-u','-m',*args],stdout=h,stderr=h)
        p.with_suffix('.pid').write_text(str(proc.pid))
        try: code=proc.wait(timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'])
            code=124
        record=dict(args=args,pid=proc.pid,code=code,seconds=time.time()-start,utc_start=start)
        pending=p.with_suffix('.pending')
        pending.write_text(json.dumps(record))
        pending.replace(done)
        with Path('summaries/jobs.jsonl').open('a') as journal:
            print(json.dumps(dict(job=p.stem,**record)),file=journal)
# Events created by our own jobs also wake this wait (a dependent may now be ready).
kernel.WaitForMultipleObjects(2,events,False,60000)
for event in events:
    kernel.FindCloseChangeNotification(ctypes.c_void_p(event))
