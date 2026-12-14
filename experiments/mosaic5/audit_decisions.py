"""Check the union of CPU and GPU decoder records against the original raw decisions."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from audit_splits import require


def check_counts(stage, backend, plan, entries, methods):
    # Check plan totals and method subtotals independently of the renderer.
    expected=plan[backend]
    require(set(expected['methods'])=={methods[key] for key in entries},(stage,backend,'methods'))
    for name,counts in [(None,expected['summary']),*expected['methods'].items()]:
        n=sum(len(item['mismatch']) for key,item in entries.items()
              if name is None or methods[key]==name)
        require(n==counts['changed'],(stage,backend,name,'mismatch count'))


def audit(root):
    runs=root/'experiments/mosaic5/runs'
    doc=root/'docs/mosaic5'
    raw_manifest=(doc/'codec'/'manifest.json').read_bytes()
    plans=json.loads(raw_manifest)['plans']
    stages=json.loads((runs/'stages.json').read_bytes())
    require(len(stages)==60 and set(plans)==set(stages)|{'q01'},'manifest plans')
    jobs={stage:json.loads((runs/(stage+'.plan')).read_bytes())['jobs'] for stage in stages}
    methods={(stage,j['id']):j['method'] for stage in stages for j in jobs[stage]}
    logs={}
    worst={}
    for backend in ('cpu','gpu'):
        entries={}
        declared={x['log']:x['sha256'] for stage in stages for x in plans[stage][backend]['logs']}
        for path in sorted((doc/('codec-'+backend)).glob('t*.json')):
            stage=path.stem.split('-')[0]
            raw=path.read_bytes()
            require(declared.pop(path.name,None)==sha256(raw).hexdigest(),path.name)
            data=json.loads(raw)
            actual=sha256((doc/'codec'/(stage+'.zip')).read_bytes()).hexdigest()
            require(data['archive']==actual==plans[stage]['sha256'],path)
            require(data['changed']==sum(len(item['mismatch']) for item in data['models']),path.name)
            for item in data['models']:
                key=stage,Path(item['raw']).stem
                require(key not in entries and item['changed']==len(item['mismatch']),key)
                if backend=='gpu':
                    require(item['exact'] and item['max_abs']==0 and not item['changed'],key)
                entries[key]=item
        require(not declared,'missing replay log')
        for stage in stages:
            subset={key:item for key,item in entries.items() if key[0]==stage}
            check_counts(stage,backend,plans[stage],subset,methods)
        logs[backend]=entries
        worst[backend]=max(item['max_abs'] for item in entries.values())
    seen={}
    differences=[]
    deltas={}
    for stage in stages:
        for job in jobs[stage]:
            key=stage,job['id']
            require(key not in seen, key)
            path=runs/stage/(job['id']+'.npz')
            with np.load(path) as z:
                logits=z['logits']
                p=logits.argmax(1)
                require(np.array_equal(p,z['pred']),key)
                y=z['y']
                correct=int((p==y).sum())
                for backend,records in logs.items():
                    if key not in records:
                        continue
                    record=records[key]
                    delta=0
                    used=set()
                    for m in record['mismatch']:
                        require(m['id'] not in used,key)
                        used.add(m['id'])
                        indices=np.flatnonzero(z['example_id']==m['id'])
                        require(len(indices)==1,key)
                        i=int(indices[0])
                        a,b=m['gpu'],m['cpu']
                        require(a==p[i] and a!=b and 0<=b<logits.shape[1] and m['truth']==y[i],key)
                        gap=float(logits[i,a]-logits[i,b])
                        require(m['gap']==gap and 0<=gap<=2*record['max_abs'],key)
                        delta+=int(b==m['truth'])-int(a==m['truth'])
                        differences.append(dict(stage=stage,job=job['id'],backend=backend,**m))
                    require(record['n']==len(p) and record['correct']==correct+delta,key)
                    deltas[backend,key]=delta
            seen[key]=len(p)
    cpu,gpu=set(logs['cpu']),set(logs['gpu'])
    require(cpu|gpu==set(seen),'coverage')
    sets=dict(cpu=cpu,gpu=gpu,both=cpu&gpu,only_cpu=cpu-gpu,only_gpu=gpu-cpu,union=cpu|gpu)
    for stage in stages:
        plan=plans[stage]
        keys={k for k in seen if k[0]==stage}
        for group,part in [('union',plan),('both',plan['coverage']['both']),
                           ('only_cpu',plan['coverage']['cpu_only']),('only_gpu',plan['coverage']['gpu_only']),
                           ('cpu',plan['cpu']['summary']),('gpu',plan['gpu']['summary'])]:
            subset=sets[group]&keys
            require(len(subset)==part['models'] and sum(seen[k] for k in subset)==part['inputs'],(stage,group))
            if group in logs:
                require(part['changed']==sum(logs[group][k]['changed'] for k in subset)
                        and part.get('correct_delta',0)==sum(deltas[group,k] for k in subset)
                        and part.get('max_abs',0)==max(
                    (logs[group][k]['max_abs'] for k in subset),default=0),(stage,group,'deviations'))
        require(plan['coverage']['neither']==dict(inputs=0,models=0),stage)
    return dict(manifest_sha256=sha256(raw_manifest).hexdigest(),changed=len(differences),
                mismatch=differences,correct_delta=sum(deltas.values()),max_abs_logits=worst,
                coverage={k:dict(models=len(v),decisions=sum(seen[i] for i in v)) for k,v in sets.items()})


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
