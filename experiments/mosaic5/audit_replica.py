"""Verify train-only replica plans and records. No test query images or labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np

from audit_splits import require, MANIFEST_SHA
from audit_payload import bits, unpack, source


ORDER = ('r03','r04','r10','r11','r12','r13','r14','r00','r01','r02')


def read(path):
    return json.loads(path.read_bytes())


def digest(raw):
    return sha256(raw).hexdigest()


def plans(root, driver):
    spec = read(root/'replica-build.json')
    lock = read(root/'b50.lock.json')
    files = {k:v for k,v in lock.items() if k.endswith('.py') or
             (k.startswith('b50/') and k.endswith(('_0.pt','_1.pt','_2.pt')))}
    require(len(files)==28,'frozen file count')
    files['splits.json'] = MANIFEST_SHA
    require({k:v['sha256'] for k,v in spec['inputs'].items()}==files,'build files')
    files['queue_replica.py'] = digest(driver.read_bytes())
    require(files['queue_replica.py']==spec['driver'],'runner hash')
    for fn in files:
        if fn.endswith('.pt'):
            require(digest((root/fn).read_bytes())==files[fn],fn)
    output = {}
    for name in ORDER:
        p = read(root/(name+'.plan'))
        require(p['files']==files and p['splits']==MANIFEST_SHA and p['deterministic'], name)
        require(p['entry']=='replica/queue_replica.py' and not p['jobs'],'runner')
        b = int(name[-1])
        src = name.startswith('r0')
        original = 'b50' if src else 't100m'+str(b)
        jobs = [j for j in read(root/(original+'.plan'))['jobs'] if j['bank']==b]
        require(len(jobs)==(4 if src else 108),'coverage')
        for job in jobs:
            if not src:
                job.pop('split')
                if b>=3:
                    job['source']=job['source'].replace('b50/',f'r0{b}/')
        require(jobs==p['replicate'],'job mismatch '+name)
        output[name] = original,jobs
    return output,files


def heads(path):
    with zipfile.ZipFile(path) as z:
        for item in json.loads(z.read('index.json')):
            task=z.read(item['task']+'.task')
            bank=z.read(item['bank']+'.bank')
            require(digest(task)==item['task'] and digest(bank)==item['bank'],'codec')
            depth=(unpack(bank)[2]-1).bit_length()
            ids=bytes(bits(task,168+i*depth,depth) for i in range(1536))
            head=task[21+192*depth:]
            require(len(head)==4*257*task[4],'FP32 head layout')
            yield item['meta']['id'],dict(final_head_sha=digest(head),hard_id_sha=digest(ids))


def source_fields(path):
    model=source(path)
    state=model['state']
    head=b''.join(state[f'head.{k}'].numpy().astype('<f4').tobytes() for k in ['weight','bias'])
    return dict(final_head_sha=digest(head),
                hard_id_sha=digest(np.asarray(model['hard']['ids'],dtype=np.uint8).tobytes()),
                routes_sha=digest(state['routes'].numpy().astype('<f4').tobytes()))


def audit(root, codec, driver, preview=False):
    schedule,files=plans(root,driver)
    result = {}
    clocks = dict(history=0,lineage=0)
    baseline=read(root/"b50.env.json")
    signatures = read(root/"reference-signatures.json")
    require(len(signatures)==560, "reference size")
    for name,(original,jobs) in schedule.items():
        src = original=='b50'
        folder=root/name
        if not src:
            deployed=dict(heads(codec/(original+'.zip')))
            require(len(deployed)==108, original)
        fit_s=0.0
        matches=0
        errors=[]
        if not preview and folder.is_dir():
            env=read(folder/'environment.json')
            for key in ('torch','cuda','cudnn','cublas','deterministic'):
                require(env[key]==baseline[key],name+' '+key)
            require(env['files']==files and env['deterministic'] and env['cublas']==':4096:8',name)
            require(set(env['inputs'])==({'c100'} if src else {'c100','c10'}),name)
            allowed={'environment'} | {j['id'] for j in jobs}
            require({p.stem for p in folder.glob('*.json')}<=allowed,'unknown record')
        for job in jobs:
            uid=job['id']
            orig=root/original/uid
            row=read(orig.with_suffix('.json'))
            expected={**job,**{k:row[k] for k in ('sampled_sha','aug_sha','head_sha','map_sha','images','pt_sha')}}
            if src:
                expected.update(source_fields(orig.with_suffix('.pt')))
                expected.update({k:row[k] for k in ('final_sha','lineage','history')})
            else:
                expected.update(deployed[uid])
                expected['source_sha']=digest((root/row['source']).read_bytes())
                with np.load(orig.with_suffix('.npz')) as z:
                    expected['route_history_sha']=digest(z['route_history'].astype('u1').tobytes())
                    expected['support_sha']=digest(z['support_id'].astype('<i8').tobytes())
            for key,value in signatures[uid].items():
                if key in expected:
                    require(expected[key]==value, 'original mismatch '+uid+' '+key)
                expected[key]=value
            path=folder/(uid+'.json')
            if preview or not path.exists():
                continue
            repeat=read(path)
            require(0 < repeat['fit_s'] <= repeat['seconds'] + .01, 'fit time '+uid)
            fit_s+=repeat['fit_s']
            for field in ('train_loss','changed','level_change','window','train_probe_counts',
                          'train_acc','first_step','new_images'):
                if field in row:
                    expected[field]=row[field]
            if src:
                for field,key in [('history','time'),('lineage','seconds')]:
                    for earlier,later in zip(expected[field],repeat[field],strict=True):
                        before=earlier.pop(key)
                        after=later.pop(key)
                        require(before>=0 and after>=0, 'invalid clock')
                        clocks[field]+=int(before!=after)
            diff=[k for k,v in expected.items() if repeat.get(k)!=v]
            if any(k in repeat for k in ('acc','ce','correct','logits_sha','inference_s')):
                diff.append('unexpected_query')
            if diff:
                errors.append(dict(id=uid,fields=diff))
            else:
                matches+=1
        result[name]=dict(expected=len(jobs),matched=matches,fit_s=fit_s,missing=len(jobs)-matches-len(errors),errors=errors)
    return dict(preview=preview,plans=result,order=list(ORDER),clock_differences=clocks,
                total_matched=sum(v['matched'] for v in result.values()),
                total_missing=sum(v['missing'] for v in result.values()),
                mismatches=sum(len(v['errors']) for v in result.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path)
    p.add_argument('codec',type=Path)
    p.add_argument('driver',type=Path)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    print(json.dumps(audit(args.runs,args.codec,args.driver,args.preview),indent=2))
