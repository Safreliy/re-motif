"""Feed the detached V dispatcher in dependency order. All paths relative to W."""
import json,os,sys,time,shutil,hashlib
from pathlib import Path
from zipfile import ZipFile
from queue_runner import save

def read(path):
    return json.loads(Path(path).read_bytes())

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def verify(lock_sha,official=False):
    assert digest(Path('lock.json').read_bytes())==lock_sha
    spec=read('lock.json')
    for key,h in spec['sources'].items():
        assert digest(Path(key).read_bytes())==h,key
    if official:
        assert digest(Path('test.json').read_bytes())==spec['test_sha']
    with ZipFile('schedule.zip') as z:
        assert set(z.namelist())==set(spec['plans'])
        for key,h in spec['plans'].items():
            assert key==Path(key).name and key.endswith('.plan')
            assert digest(z.read(key))==h,key
    return spec

def check_previous(name,sha):
    p=Path(name)
    done=p.with_suffix('.done')
    if p.with_suffix('.failed').exists():
        raise RuntimeError(name+' failed')
    if done.exists():
        rec=read(done)
        assert rec['code']==0 and rec['sha256']==sha and rec['plan']==name
        return True
    return False

def active(deadline):
    return time.time()<deadline and not any(Path(p).exists() for p in ('STOP','PAUSE'))

def feed(lock_sha,deadline):
    import msvcrt
    fp=open('campaign.lock','a+b')
    fp.seek(0)
    msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
    info=dict(pid=os.getpid(),start=time.time(),lock_sha=lock_sha,deadline=deadline)
    save('campaign.json',info)
    spec=verify(lock_sha,True)
    for name in spec['source_prereqs']:
        assert check_previous(name,spec['plans'][name]),name
    with ZipFile('schedule.zip') as z:
        for i,stage in enumerate(spec['stages']):
            if not active(deadline): break
            if all(check_previous(n,spec['plans'][n]) for n in stage): continue
            guard=spec['guards'][i]
            free=shutil.disk_usage('.').free
            print(time.time(),i,guard,free)
            if free<guard['min_bytes'] or time.time()+guard['min_seconds']>deadline:
                print('insufficient stage budget',i)
                break
            for name in stage:
                if not active(deadline): break
                h=spec['plans'][name]
                if check_previous(name,h): continue
                path=Path(name)
                print(time.time(),i,name)
                save('progress.json',dict(stage=i,plan=name,free=shutil.disk_usage('.').free,time=time.time()))
                if path.exists():
                    assert digest(path.read_bytes())==h,name
                else:
                    tmp=path.with_suffix('.ready')
                    tmp.write_bytes(z.read(name))
                    tmp.replace(path)
                while active(deadline) and not check_previous(name,h):
                    time.sleep(.2)
    save('campaign_end.json',dict(info,end=time.time()))

if __name__=='__main__':
    if sys.argv[1]=='check':
        print('verified',len(verify(sys.argv[2])['plans']))
    elif sys.argv[1]=='start':
        feed(sys.argv[2],int(sys.argv[3]))
