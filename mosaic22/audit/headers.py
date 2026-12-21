"""Reproduce E metadata with stdlib. Reads only bounded prefixes on HF."""
from pathlib import Path
import struct, json, hashlib, subprocess, sys
from io import BytesIO
from collections import Counter

root = Path(sys.argv[1])
fp = '96ea0a8503cae69ab63ba4710bce595e50d2998e'
hub = 'https://huggingface.co/'
repos = {'gguf': ('ggml-org/Qwen4-35B-A3B-GGUF', '3491e7cd686ae33d406931faf76db98fc6cb9c06'),
         'awq': ('MyBrainz/Qwen4-35B-A3B-AWQ-W4A16', 'b535083465a125b5a2d736a27a035a0f9f84672e'),
         'fp8': ('Qwen/Qwen4-35B-A3B-FP8', fp),
         'bf': ('Qwen/Qwen4-35B-A3B', 'c93e56b88723044caa5fb44d752795e41f7a0cc8')}
def sha(b):
    return hashlib.sha256(b).hexdigest()

def get(name, url, n=None):
    f = root / ('e22_' + name)
    if not f.exists():
        r = subprocess.run(['curl','-fsSL','--max-time','60','--max-filesize',str(n or 24000000),
                            *(['--range',f'0-{n-1}'] if n else []),url], check=True, stdout=subprocess.PIPE)
        f.write_bytes(r.stdout)
    b = f.read_bytes()
    if n and len(b) != n:
        raise ValueError(f)
    return b

# enums from b13565 gguf-py/gguf/constants.py
types = {0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',
         13:'Q5_K',14:'Q6_K',20:'IQ4_NL',30:'BF16'}
def inspect(b, part):
    f = BytesIO(b)
    def read(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
    def val(t):
        if t == 8:
            n = read('Q')
            s = f.read(n)
            if len(s)!=n:
                raise EOFError
            return s
        if t == 9:
            kind = read('I')
            return [val(kind) for _ in range(read('Q'))]
        return read('BbHhIif?xxQqd'[t])
    if f.read(4)!=b'GGUF' or read('I')!=3:
        raise ValueError('GGUF')
    nt = read('Q')
    out = {'prefix_bytes':len(b), 'prefix_sha256':sha(b)}
    for _ in range(read('Q')):
        k = val(8).decode()
        pos = f.tell()
        v = val(read('I'))
        if isinstance(v,list):
            if k.startswith('tokenizer'):
                out[k] = [len(v),sha(b[pos:f.tell()])]
        elif isinstance(v,bytes) and 'chat_template' in k:
            out[k] = sha(v)
        elif k.startswith(('split.', 'tokenizer.', 'general.architecture','general.file_type')):
            out[k] = v.decode() if isinstance(v,bytes) else v
    if out['split.no']!=part-1 or out['split.count']!=3:
        raise ValueError('split')
    cnt = Counter()
    for _ in range(nt):
        name = val(8).decode()
        dims = [read('Q') for _ in range(read('I'))]
        typ = types[read('I')]
        offset = read('Q')
        cnt[typ]+=1
        if name.startswith('blk.0.') and 'exps' in name or max(dims)>1000000:
            out[name] = [dims,typ,offset]
    out['types']=dict(cnt)
    out['directory_end']=f.tell()
    return out

result = {}
for k,(repo,rev) in repos.items():
    d=json.loads(get('meta_'+k, hub+'api/models/'+repo+'/revision/'+rev+'?blobs=true'))
    if d['sha']!=rev:
        raise ValueError(repo)
    rec=result[k]={'repo':repo,'rev':rev,'base':d.get('cardData',{}).get('base_model')}
    for x in d['siblings']:
        fn=x['rfilename']
        if 'tokenizer' in fn or 'chat_template' in fn:
            rec[fn]=x.get('lfs',{}).get('sha256',x.get('blobId'))
        if k=='awq' and fn.endswith('.safetensors') or k=='gguf' and fn.endswith('.gguf'):
            rec[fn]=x['lfs']
    if k=='gguf':
        for q in ['Q2_K','Q4_K_M']:
            total=0
            for i in [1,2,3]:
                fn=f'Qwen4-35B-A3B-{q}-{i:05d}-of-00003.gguf'
                r=rec[fn]
                total+=r['size']
                b=get(q+'_'+str(i), hub+repo+'/resolve/'+rev+'/'+fn,min(r['size'],11000000 if i==1 else 1048576))
                if i==1 and sha(b)!=r['sha256']:
                    raise ValueError(fn)
                r['header']=inspect(b,i)
            rec[q+'_bytes']=total
    if k=='fp8':
        for fn in ['config.json','model.safetensors.index.json','generation_config.json','tokenizer-compat/chat_template.jinja']:
            b=get(fn.split('/')[-1],hub+repo+'/resolve/'+rev+'/'+fn)
            rec[fn+'_sha256']=sha(b)
            if fn.startswith('model'):
                rec['mtp_keys']=sum(s.startswith('mtp.') for s in json.loads(b)['weight_map'])
            if fn.startswith('generation'):
                rec['generation']=json.loads(b)
tag='b13565'
d=json.loads(get(tag,'https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/'+tag))
result[tag]={'commit':d['target_commitish'],'release':d['html_url'],
             'assets':[{k:x[k] for k in ['browser_download_url','digest','size']} for x in d['assets']
                       if 'win-cuda' in x['name'] and 'x64' in x['name']]}
print(json.dumps(result,sort_keys=True,indent=2))
