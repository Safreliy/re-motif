import hashlib,json,glob,os
for path in sorted(glob.glob('model/model-*.safetensors*')):
    with open(path,'rb') as f:
        head=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        for name,x in sorted(((n,x) for n,x in head.items() if n!='__metadata__'),key=lambda p:p[1]['data_offsets'][0]):
            a,b=x['data_offsets']
            if not x['dtype'].startswith('F8') or b+f.tell()>os.stat(path).st_size or b-a>64000000: continue
            f.seek(a,1)
            data=f.read(b-a)
            assert len(data)==b-a
            print(path,name,x,hashlib.sha256(data).hexdigest())
            break
