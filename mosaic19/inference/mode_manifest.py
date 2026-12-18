"""Content digests of both selected modes, using dev receipts only."""
import hashlib
import json
from pathlib import Path
import sys
from .frozen import arguments, plan_file, PLANS
from .network_audit import resolve


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(roots, ple, controls):
    here = Path(__file__).parent
    hashes = {p: digest((here/p).read_bytes()) for p in
              ('run.py','frozen.py','packed.py','scoring.py','attention.py','stream.py')}
    hashes.update({p: digest((ple/p).read_bytes()) for p in ('compact.py','compact_hot.py')})
    hot = json.loads(resolve(roots,'ple_compact_hot.json').read_bytes())
    banks = json.loads(resolve(roots,'banks_all_K176_q4x131_0_40.json').read_bytes())
    assert len(banks)==40
    plan_file('m8',resolve(roots,'dp_plan_m8.json').parent)
    for name in ('k176','m8'):
        payload = dict(variant=name,files=hashes.copy(),args=arguments(name,True,'dev'),
                       hot={k:hot[k] for k in ('ids_sha256','rows_sha256','train_sha256')},
                       revision='96ea0a8503cae69ab63ba4710bce595e50d2998e')
        if name=='k176':
            payload['files']['bank.py']=digest((here/'bank.py').read_bytes())
            payload['banks']={v['path']:v['sha256'] for v in banks.values()}
        else:
            payload['plan_sha256']=PLANS[name]
            for p in ('packed.py','packed_dp.py'):
                payload['files']['controls/'+p]=digest((controls/p).read_bytes())
            payload['files']['selected_dp.py']=digest((here/'selected_dp.py').read_bytes())
        raw = json.dumps(payload,sort_keys=True,indent=2).encode()+b'\n'
        path = here/f'mode_{name}.json'
        path.write_bytes(raw)
        print(path.name,digest(raw))


if __name__=='__main__':
    manifest(tuple(map(Path,sys.argv[3:])),Path(sys.argv[1]),Path(sys.argv[2]))
