"""Match hybrid checkpoint evaluations to calibration logs and full-budget DP."""
import argparse
import hashlib
import json
from pathlib import Path


def identity(bits):
    assert len(bits)==256 and all(type(b)==int and b in (0,2,3,4,5,6) for b in bits)
    return hashlib.sha256(bytes(bits)).hexdigest()


def size(bits):
    return sum(393216*b+49153 for b in bits if b)


def read(path):
    return json.loads(Path(path).read_bytes())


def verify(control,pairs):
    train,dev = control['train_sha'],control['dev_sha']
    budget = control['budget']
    dp = {}
    for tag in ('dp4','dp6','gain23'):
        r = control['rows'][tag]
        assert size(r['bits'])==r['bytes']<=budget
        dp[tag] = dict(bits_sha=identity(r['bits']),payload=r['bytes'],packed_nmse=r['packed_moe_nmse'])
    out = dict(train_sha=train,dev_sha=dev,budget=budget,controls=dp,hybrids={})
    for tag,log,check in pairs:
        assert tag not in out['hybrids']
        assert log['train_sha']==train and log['dev_sha']==check['dev_sha']==dev
        assert log['sha256']==check['checkpoint_sha']
        bits = log['hybrid']['bits']
        sha = identity(bits)
        assert check.get('bits_sha',sha)==sha==out.setdefault('bits_sha',sha)
        assert size(bits)==check['base_bytes']==log['hybrid']['base_bytes']
        assert check['packed_total']==log['total_bytes']<=budget
        assert abs(check['deployed_storage']-budget)<=.005*budget
        rows = check['rows']
        assert rows['no_bank']['docs']==out.setdefault('baseline_docs',rows['no_bank']['docs'])
        assert set(rows['deployed']['docs'])==set(control['rows']['dp6']['docs'])
        out['hybrids'][tag] = dict(checkpoint_sha=check['checkpoint_sha'],
            packed=check['packed_total'],deployed=check['deployed_storage'],
            nmse={k:r['moe_nmse'] for k,r in rows.items()})
    out.pop('baseline_docs')
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('control')
    parser.add_argument('--pair',nargs=3,action='append',required=True,metavar=('TAG','TRAIN_LOG','HCHECK'))
    args = parser.parse_args()
    print(json.dumps(verify(read(args.control),[(k,read(log),read(check)) for k,log,check in args.pair]),
                     indent=2,allow_nan=False))
