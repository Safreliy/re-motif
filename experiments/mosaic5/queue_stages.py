"""Fixed test sequence and jobs. Write templates without opening any target labels."""
import argparse,hashlib,json,re
from pathlib import Path
from queue_final import MATRIX,V_CONTROLS,BASELINES,build,validate_design
from queue_plan import plan

FAMILIES=dict(m=MATRIX,v=V_CONTROLS,b=BASELINES)
ORDER=('100m','100v','100b','020m','500m','000m','020v','020b','500v','500b','000v','000b')

def sequence():
    counts=validate_design()
    for stage in ORDER:
        k,family=int(stage[:3]),stage[3]
        for b in range(5):
            jobs=list(build('b50','test',k,FAMILIES[family],[b],finish='modal'))
            assert len(jobs)*5==counts[k,family]
            yield 't'+stage+str(b),jobs


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def describe():
    return {name:dict(rows=len(jobs),sha256=digest(jobs)) for name,jobs in sequence()}


def generate(commit,index_sha):
    assert re.fullmatch('[0-9a-f]{7,40}',commit)
    assert re.fullmatch('[0-9a-f]{64}',index_sha)
    lock=json.loads(Path('b50.lock.json').read_bytes())
    assert describe()==json.loads(Path('stages.json').read_bytes())
    for name,jobs in sequence():
        required={j['source'] for j in jobs if 'source' in j}
        hashes={s:lock[s] for s in sorted(required)}
        hashes.update({s:d for s,d in lock.items() if s.endswith('.py')})
        assert all(re.fullmatch('[0-9a-f]{64}',v) for v in hashes.values())
        assert not Path(name+'.plan').exists()
        plan(name,jobs,expected_sha=hashes,deterministic=True,freeze_commit=commit,test_sha256=index_sha)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze')
    p.add_argument('--index-sha')
    args=p.parse_args()
    if args.freeze or args.index_sha:
        generate(args.freeze,args.index_sha)
    else:
        print(json.dumps(describe(),indent=2))
