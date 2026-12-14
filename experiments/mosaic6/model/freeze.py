"""Bind the interpreter, audit scripts and diagnostics to the operator's lock."""
from pathlib import Path
import json
import argparse
import hashlib


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(lock):
    here = Path(__file__).resolve().parent
    files = {p.name:sha(p) for p in sorted(here.glob('*.py'))}
    recorded = {k.split('/')[-1]:v for k,v in lock['sources'].items() if k.startswith('model/')}
    check({'__init__.py','retention.py','loo.py','untied.py'}<=set(recorded),'runtime files')
    for name,digest in recorded.items():
        check(files[name]==digest,'mismatch '+name)
    check(lock['primary']=='a13.1','wrong primary')
    primary = [p for p in lock['stages'][0] if p.startswith('m20s')]
    check(primary,'no K20 plans')
    check(lock['sources'].get('official_probe.py')==files['official_probe.py'],'probe checksum')
    companions = {p.replace('m20s','t20s'):lock['plans'].get(p.replace('m20s','t20s'))
                  for p in primary}
    for filename,checksum in companions.items():
        seed = int(Path(filename).stem[-2:])
        spec = dict(entry='official_probe.py',plans=[f'm20s{seed:02}'],
                    orders=[0,1,2],seeds=[seed],expected=42)
        code = json.dumps(spec,sort_keys=True,separators=(',',':')).encode()
        check(hashlib.sha256(code).hexdigest()==checksum,'diagnostic '+filename)
    return dict(files=files, primary=lock['primary'], runtime=sorted(recorded),
                diagnostics=companions,
                plans={p:lock['plans'][p] for p in primary}, expected=len(primary)*42,
                k=20, positions=[2,3,4,5,6,7,8], orders=[0,1,2],
                interventions=['all_ancestor_fixed','all_ancestor_refit'])


def check_template(path,mapping):
    # Recreate the complete family in memory. The seed, file paths and source
    # checkpoint name are the only allowed differences between seeds.
    original = path.read_text(encoding='utf8')
    for fn,digest in mapping['plans'].items():
        plan = json.loads(original)
        stem = Path(fn).stem
        seed = int(stem[-2:])
        for job in plan['jobs']:
            job['seed']=seed
            job['name']=job['name'].replace(path.stem,stem)
            if job['parent'].startswith('ms'):
                job['parent']=f"ms{seed:02}/{job['inner']}{seed}"
            else:
                job['parent']=job['parent'].replace(path.stem,stem)
        code = json.dumps(plan,sort_keys=True,separators=(',',':')).encode()
        check(hashlib.sha256(code).hexdigest()==digest,'nonidentical budget or path '+fn)


def check_plan(path, mapping):
    check(sha(path)==mapping['plans'][path.name],'plan hash')
    jobs = json.loads(path.read_bytes())['jobs']
    check(len(jobs)==72,'number of jobs')
    chains = {}
    for r in jobs:
        t = r['task']
        key = r['inner'],r['order']
        check(r['inner'] in ('silu','identity') and r['order'] in (-1,0,1,2),'factorial cells')
        check(r['method']=='growth' and r['phase']=='test' and r['k']==20,'scope')
        check(r['count']==8 and r['probe']==40 and r['steps']==[0,30,60,90,120],'budget')
        check(r['rule']=='robust' and r['placement']=='late2' and r['z']==1 and
              r['lr']==.00015 and r['freeze_bn'] and r['strength']==.02,'a13.1 settings')
        check(r['mode']==('reset' if r['order']==-1 else 'cum'),'mode')
        source = f"ms{r['seed']:02}/{r['inner']}{r['seed']}"
        check(path.stem==f"m20s{r['seed']:02}",'seed')
        tasks = chains.setdefault(key,{})
        check(t not in tasks and r['name'].startswith(path.stem+'/'),'duplicate task or wrong stem')
        history = [] if r['mode']=='reset' else list(tasks)
        check(history==r['history'] and r['pos']==len(history)+1,'incorrect history')
        check(r['parent']==(tasks[history[-1]] if history else source),'broken lineage')
        tasks[t]=r['name']
    expected = {f'c{i:02}' for i in range(12,20)}|{'c10all'}
    check(len(chains)==8 and all(set(c)==expected for c in chains.values()),'incomplete panel')


if __name__=='__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('lock',type=Path)
    arg.add_argument('plans',nargs='*',type=Path)
    args = arg.parse_args()
    result = manifest(json.loads(args.lock.read_bytes()))
    for p in args.plans:
        check_plan(p,result)
    if args.plans:
        check_template(args.plans[0],result)
    print(json.dumps(result,sort_keys=True,indent=2))
