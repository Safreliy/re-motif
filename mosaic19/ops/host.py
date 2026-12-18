import os, sys, time, shutil, json, hashlib, subprocess, threading, ctypes, msvcrt
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

lock=open('operator.lock','a+b')
lock.seek(0)
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.CreateJobObjectW.restype=ctypes.c_void_p
job=ctypes.c_void_p(k.CreateJobObjectW(None,None))
info=ctypes.create_string_buffer(144)
info[16]=0x00
info[17]=0x20
if not (k.SetInformationJobObject(job,9,info,144) and k.AssignProcessToJobObject(job,ctypes.c_void_p(-1))):
    raise ctypes.WinError(ctypes.get_last_error())
end=datetime.fromisoformat('2026-12-19T12:23:00+00:00').timestamp()
start=time.time()
base=sum(p.stat().st_size for p in P('model').rglob('*') if p.is_file())
def watch():
    while True:
        try:
            free=shutil.disk_usage('.').free
            if time.time()>=end or free<14*2**30 or P('STOP').exists():
                os._exit(2)
            n=sum(p.stat().st_size for p in P('model').rglob('*') if p.is_file())
            P('heartbeat').write_text(json.dumps(dict(pid=os.getpid(),utc=time.time(),free=free,bytes=n,Bps=int((n-base)/max(1,time.time()-start)))))
        except FileNotFoundError: pass
        except Exception: os._exit(3)
        time.sleep(2)
threading.Thread(target=watch,daemon=True).start()
rev='96ea0a8503cae69ab63ba4710bce595e50d2998e'
meta=json.loads(P('meta.json').read_bytes())
assert meta['sha']==rev
files={x['rfilename']:x for x in meta['siblings']}
def fetch(name):
    f=P('model')/name
    f.parent.mkdir(exist_ok=True)
    t=f.with_suffix(f.suffix+'.partial')
    m=files[name]
    size=m['size']
    big='lfs' in m
    url='https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/'+rev+'/'+name
    if f.exists(): return
    for attempt in range(15):
        try:
            a=t.stat().st_size if t.exists() else 0
            while a<size:
                b=min(size,a+64*1024**2)-1
                opts=['--range',f'{a}-{b}'] if big else []
                r=subprocess.run(['curl.exe','-fsL','--max-time','180','-w','%{http_code}|%header{content-range}',*opts,url],stdout=subprocess.PIPE)
                suffix=(f'206|bytes {a}-{b}/{size}' if big else '200|').encode()
                if r.returncode or len(r.stdout)!=b-a+1+len(suffix) or not r.stdout.endswith(suffix):
                    raise ValueError((r.returncode,len(r.stdout),a))
                with t.open('ab') as h: h.write(memoryview(r.stdout)[:-len(suffix)])
                a=b+1
            sha=hashlib.sha256()
            git=hashlib.sha1(f'blob {size}\0'.encode())
            with t.open('rb') as h:
                for block in iter(lambda:h.read(2**20),b''):
                    sha.update(block)
                    if not big: git.update(block)
            if (sha.hexdigest()!=m['lfs']['sha256'] if big else git.hexdigest()!=m['blobId']):
                t.unlink()
                raise ValueError('digest')
            t.rename(f)
            print('verified',name,size,sha.hexdigest())
            return
        except Exception as e:
            print(name,type(e).__name__,str(e)[:80])
            time.sleep(min(30,attempt+1))
names=['config.json','model.safetensors.index.json','tokenizer-compat/tokenizer.json','tokenizer-compat/tokenizer_config.json','tokenizer_config.json','tiktoken.model','generation_config.json']
pool=ThreadPoolExecutor(6)
for name in names+[f'model-{i:05}-of-00033.safetensors' for i in [11,12,32,33,31,*range(1,11),*range(13,31)]]:
    pool.submit(fetch,name)
while True:
    if P('queue/worker.py').exists():
        subprocess.run([sys.executable,'-u','queue/worker.py'])
    time.sleep(3)
