"""CPU audit and compact delivery. Run independently of the detached GPU queue."""
import argparse
from pathlib import Path
import gzip, hashlib, json, os, shutil, subprocess, sys
from zipfile import ZipFile,ZIP_DEFLATED

def read(p):
    return json.loads(Path(p).read_bytes())

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def raw(name):
    output=f'{name}scores.jsonl'
    pred=f'{name}classes.jsonl.gz'
    cmd=[sys.executable,'-m','protocol.raw','.',output,name,'--phase','test',
         '--split','splits.json','--pt','--c100','c100.u8','--c10','c10.u8','--classes',pred]
    subprocess.run(cmd,check=True)
    subprocess.run(cmd+['--compare'],check=True)
    return Path(output),Path(pred)

def compressed(blob):
    return gzip.compress(blob,compresslevel=6,mtime=0)

def write_entry(z,p):
    z.write(p,str(p).replace(os.sep,'/'))

def row_files(name,jobs,z,proof,source=False):
    rows=sorted(Path(name).glob('*.json'))
    if not source:
        assert {str(r.with_suffix('').as_posix()) for r in rows}=={j['name'] for j in jobs}
        assert len(rows)==len(list(Path(name).glob('*.npz')))==len(jobs)
        output,pred=raw(name)
        assert len(output.read_bytes().splitlines())==len(jobs)
        z.writestr(output.name+'.gz',compressed(output.read_bytes()))
        write_entry(z,pred)
    headers=[]
    edits=[]
    for path in rows:
        r=read(path)
        assert path.as_posix()==r['name']+'.json'
        pt=path.with_suffix('.pt')
        assert digest(pt)==r['pt_sha'] and pt.stat().st_size==r['bytes']
        if source or (name=='m20s00' and r['order'] in (-1,0)):
            write_entry(z,pt)
        if source:
            write_entry(z,path)
        else:
            headers.append(path.read_bytes())
            if r.get('proposals'):
                from model.audit import verify_pair
                edits.append(verify_pair(Path('.'),r))
        for ext in (['json','pt'] if source else ['json','pt','npz']):
            q=path.with_suffix('.'+ext)
            h=digest(q)
            if ext!='json': assert h==r[ext+'_sha']
            proof[q.as_posix()]=[q.stat().st_size,h]
    if edits:
        from model.audit import summarize
        z.writestr(name+'.audit.json.gz',compressed(json.dumps(summarize(edits),separators=(',',':')).encode()))
    if headers:
        z.writestr(name+'.rows.jsonl.gz',compressed(b'\n'.join(headers)+b'\n'))

def capture(name,lock):
    from queue_runner import save
    assert Path(name).name==name
    plan=Path(name+'.plan')
    h=lock['plans'][plan.name]
    assert digest(plan)==h
    done=read(name+'.done')
    assert done['code']==0 and done['sha256']==h
    obj=read(plan)
    dst=Path('publication')/(name+'.zip')
    dst.parent.mkdir(exist_ok=True)
    tmp=dst.with_suffix('.partial')
    proof={}
    assert shutil.disk_usage('.').free>2**30
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for ext in ('.done','.pid.json','.env.json','.log'):
            path=Path(name+ext)
            if path.exists():write_entry(z,path)
        entry=obj['entry']
        if entry=='trainer.py':
            assert all(j['phase']=='test' for j in obj['jobs'])
            row_files(name,obj['jobs'],z,proof)
        elif entry in ('source.py','more_source.py'):
            njobs=len(obj['jobs'])*(8 if entry=='more_source.py' else 1)
            assert len(list(Path(name).glob('*.json')))==njobs
            row_files(name,obj['jobs'],z,proof,source=True)
        else:
            path=Path(name+'.json')
            if entry=='official_probe.py':
                assert len(read(path))==obj['expected']
                z.writestr(path.name+'.gz',compressed(path.read_bytes()))
            else:
                write_entry(z,path)
                for p in Path('.').glob(name+'-*.mv6'):write_entry(z,p)
            proof[path.name]=[path.stat().st_size,digest(path)]
        z.writestr(name+'.artifacts.json.gz',compressed(json.dumps(proof,separators=(',',':')).encode()))
    tmp.replace(dst)
    meta=dict(name=name,zip=digest(dst),volume=dst.stat().st_size,
              artifacts=len(proof),bytes=sum(size for size,h in proof.values()),
              free=shutil.disk_usage('.').free)
    save(dst.with_suffix('.receipt'),meta)
    print(meta,flush=True)

def unpack(src,target):
    p=Path(src)
    zips=sorted(p.glob('*.zip'))
    for path in zips:
        r=read(path.with_suffix('.receipt'))
        assert path.stem==r['name'] and digest(path)==r['zip'] and r['volume']==path.stat().st_size
        with ZipFile(path) as z:
            assert z.testzip() is None
            for entry in z.namelist():
                assert not Path(entry).is_absolute() and '..' not in Path(entry).parts
                q=target/entry
                q.parent.mkdir(parents=True,exist_ok=True)
                blob=z.read(entry)
                if q.exists():assert q.read_bytes()==blob,entry
                else:q.write_bytes(blob)
        print(r['name'],r['artifacts'],r['bytes'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['capture','unpack'])
    parser.add_argument('names',nargs='+')
    opts=parser.parse_args()
    if opts.action=='capture':
        lock=read('lock.json')
        for name in opts.names:capture(name,lock)
    else:
        unpack(opts.names[0],Path(opts.names[1]))
