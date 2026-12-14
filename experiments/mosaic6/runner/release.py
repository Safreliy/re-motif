"""Build a closed evaluation schedule. No images or labels needed."""
from pathlib import Path
import json, sys, argparse, hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from bank_plans import banks,digest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import protocol

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/'experiments/mosaic6/results'
TEST_SHA='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086'
EXCLUDE={'name','parent','history','task','phase','recipe','order','pos','mode','inner','seed','k'}

def recipe(code):
    name,num=code.split('.')
    jobs=json.loads((RESULTS/(name+'.plan')).read_bytes())['jobs']
    selected=[j for j in jobs if j['recipe']==int(num)]
    assert sorted({j['inner'] for j in selected})==['identity','silu']
    unique={json.dumps({k:v for k,v in j.items() if k not in EXCLUDE},sort_keys=True) for j in selected}
    assert len(unique)==1
    return dict(json.loads(unique.pop()),graph=True)

def build(name,s,k,config,group='main',phase='test'):
    dev=phase=='confirm'
    orders=protocol.orders(dev)
    jobs=[]
    def branch(inner,rule,source='ms',assignments=None):
        assigned=assignments if assignments is not None else ([-1,0,1] if dev else [-1,0,1,2])
        for order in assigned:
            chain=orders[max(order,0)]+([] if dev else ['c10all'])
            parent=f'{source}{s:02}/{inner}{s}' if source else ''
            for i,t in enumerate(chain):
                label=f'{name}/{len(jobs):05}'
                jobs.append(dict(rule,name=label,seed=s,k=k,task=t,inner=inner,phase=phase,
                            parent=parent,recipe=0,order=order,mode='reset' if order<0 else 'cum',
                            pos=1 if order<0 else i+1,history=[] if order<0 else chain[:i]))
                if order>=0: parent=label
    if group=='controls':
        for inner in ('identity','silu'):
            branch(inner,dict(config,method='frozen',count=0),assignments=[-1])
            branch(inner,dict(config,method='nogrowth',rollback=False))
        plain=dict(config,method='plain',count=0,rule='train',update='full',rollback=False)
        branch('plain',plain,'es')
        branch('cnn',dict(method='cnn',probe=0,batch=64,steps=[0,30,60,90,120,200,300,400]),'',
               assignments=[-1])
    elif group=='depth':
        for inner in ('silu','untied','deep'):
            rule=dict(config,method='fixed',count=0,rule='train',update='full',rollback=False)
            branch(inner,rule,'ms' if inner=='silu' else 'es')
    else:
        assert group in ('main','x')
        for inner in ('identity','silu'):
            branch(inner,config,assignments=[3] if group=='x' else None)
    return dict(entry='trainer.py',jobs=jobs)

def compact(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()

def create(out,primary,secondary=None):
    out.mkdir(exist_ok=True,parents=True)
    config=recipe(primary)
    extra=recipe(secondary) if secondary else None
    spec=json.loads((RESULTS/'banks.lock.json').read_bytes())
    plans,stages,resets={},[],{}
    def put(name,raw):
        if name not in plans:
            plans[name]=digest(raw)
            (out/name).write_bytes(raw)
        else:
            assert plans[name]==digest(raw)
        return name
    def source(s,control=False):
        return put(*banks(s,control))
    def run(tag,s,k):
        label=f'{tag}{k}s{s:02}'
        group={'c':'controls','x':'x','u':'depth'}.get(tag,'main')
        job=build(label,s,k,extra if tag=='g' else config,group)
        if tag=='x':
            origin=f'm20s{s:02}'
            original=json.loads((out/(origin+'.plan')).read_bytes())['jobs']
            links={r['inner']+'/'+r['task']:r['name'] for r in original if r['mode']=='reset'}
            assert len(links)==18
            resets[label]=links
        return put(label+'.plan',compact(job))
    for s in range(20):
        assert source(s) in spec['plans']
    stages.append([run('m',s,20) for s in range(20)])
    stages.append([run('m',s,100) for s in range(5)])
    if secondary:
        stages.append([run('g',s,k) for k,n in [(20,5),(100,3)] for s in range(n)])
    stages.append([name for s in range(3) for name in [source(s,True),run('c',s,20),run('c',s,100)]])
    def counter(s):
        pre=f'ws{s:02}'
        post=f'w20s{s:02}'
        longer=[]
        jobs=[]
        for inner in ('identity','silu'):
            prefix=f'{pre}/{inner}{s}'
            longer.append(dict(name=prefix,parent=f'ms{s:02}/{inner}{s}',inner=inner,
                               seed=s,lr=config['lr'],strength=config['strength']))
            for o,seq in enumerate(protocol.orders()[:3]):
                for i,t in enumerate(seq[1:]+['c10all'],start=2):
                    jobs.append(dict(config,name=f'{post}/{len(jobs):05}',counter_order=o,
                                counter_pos=i,pos=1,order=-1,history=[],task=t,seed=s,k=20,
                                method='longer',inner=inner,phase='test',mode='reset',
                                recipe=0,parent=f'{prefix}_{i-1}'))
        return [put(pre+'.plan',compact(dict(entry='more_source.py',jobs=longer))),
                put(post+'.plan',compact(dict(entry='trainer.py',jobs=jobs)))]
    def pathof(rel):
        path=ROOT/'experiments/mosaic6'/rel
        return path if path.exists() else out/rel
    import runpy
    select=runpy.run_path(str(pathof('diagnostics/plan.py')))['select']
    latency=runpy.run_path(str(pathof('diagnostics/latency.py')))['plan_from']
    def jobs(name):
        return json.loads((out/name).read_bytes())['jobs']
    trace=json.dumps(select(jobs('m20s00.plan')),indent=1).encode()
    stages.append([put('trace.plan',trace)])
    stages.append([put(f't20s{s:02}.plan',compact(dict(entry='official_probe.py',
                  plans=[f'm20s{s:02}'],seeds=[s],orders=[0,1,2],expected=42))) for s in range(20)])
    stages.append([name for s in range(3) for name in counter(s)])
    stages.append([put('p07.plan',compact(latency(jobs('m20s00.plan')+jobs('c20s00.plan'))))])
    first_extension=len(stages)
    for s in range(20,32):
        stages.append([source(s),run('m',s,20)])
    stages.append([run('x',s,20) for s in range(32)])
    for s in range(5,32):
        stages.append([run('m',s,100)])
    for s in range(3,10):
        stages.append([source(s,True),run('c',s,20),run('c',s,100)])
    stages.append([run('u',s,k) for s in range(3) for k in (20,100)])
    sources=dict(spec['sources'])
    stages[-1].append(put('p08.plan',compact(latency(jobs('u20s00.plan')))))
    mapping={}
    for folder,names in [('runner',['cnn','plain','trainer','bank_plans','campaign','more_source']),
                         ('model',['loo','untied','audit']),
                         ('protocol',['raw','rgb']),
                         ('diagnostics',['__init__','capture','codec','diagnose','metrics','plan','probe'])]:
        for stem in names:
            rel=f'{folder}/{stem}.py'
            mapping[stem+'.py' if folder=='runner' else rel]=rel
    mapping.update({'official_probe.py':'model/official_probe.py','diagnose.py':'diagnostics/diagnose.py',
                    'latency.py':'diagnostics/latency.py'})
    for key,rel in mapping.items():
        sources[key]=digest(pathof(rel).read_bytes())
    sources['splits.json']=digest((ROOT/'docs/mosaic5/splits.json').read_bytes())
    for key,h in spec['plans'].items(): assert h==plans[key]
    guards=[]
    for i,stage in enumerate(stages):
        if i<first_extension:
            sec=0
        elif stage[0].startswith('ms'):
            sec=155
        elif stage[0].startswith('x'):
            sec=790
        elif stage[0].startswith('m100'):
            sec=105
        elif stage[0].startswith('es'):
            sec=335
        else:
            sec=580
        guards.append(dict(min_seconds=sec,min_bytes=(2700 if len(stage)>8 else 2100)*2**20))
    keys=list(spec['plans'])+sum(stages,[])
    assert sorted(keys)==sorted(plans)
    lock=dict(primary=primary,secondary=secondary,plans=plans,stages=stages,guards=guards,
              first_extension=first_extension,reset_links=resets,sources=sources,
              source_prereqs=list(spec['plans']),test_sha=TEST_SHA)
    with ZipFile(out/'schedule.zip','w',compression=ZIP_DEFLATED) as bundle:
        for key in sorted(plans):
            bundle.writestr(key,(out/key).read_bytes())
    (out/'lock.json').write_bytes(compact(lock))
    return lock

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('primary')
    ap.add_argument('--secondary')
    args=ap.parse_args()
    lock=create(args.out,args.primary,args.secondary)
    print(len(lock['plans']),len(lock['stages']),digest(compact(lock)))
