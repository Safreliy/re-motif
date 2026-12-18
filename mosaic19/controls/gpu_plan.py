"""Bind the GPU DP6 log to the network comparison and 40-layer tensor budget."""
from pathlib import Path
import json
import hashlib
import sys


def check(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    def events(name):
        return list(map(json.loads,(root/name).read_text(encoding='utf8').splitlines()))
    job, = [r for r in events('jobs.jsonl') if r['job']=='274']
    assert job['code']==0
    rows = events('infer_dp6ple1.jsonl')
    assert len({r['pid'] for r in rows})==1
    assert all(job['utc_start']<=r['utc_ns']/1e9<=job['utc_start']+job['seconds'] for r in rows)
    assert sum(r['event']=='bench' for r in rows)==9
    args = rows[0]['args']
    assert args['dp'] and (args['depth'],args['dense'],args['ple'])==(40,4,1)
    table = read('network_dp176.json')
    sha = hashlib.sha256((root/'dp_plan.json').read_bytes()).hexdigest()
    plan, = [r for r in rows if r['event']=='dp_plan']
    assert sha==plan['sha256']==table['dp_sha256']
    gpu, = [r for r in rows if r['event']=='loaded']
    assert gpu['registered_bytes']==gpu['registered_cuda'] and not gpu['registered_cpu']
    layers = [r for r in rows if r['event']=='layer']
    ref = [r for r in events('infer_chosenple1.jsonl') if r['event']=='layer']
    assert len(layers)==len(ref)==40
    bits = read('dp_plan.json')
    total = 0
    for i,(layer,bank) in enumerate(zip(layers,ref)):
        assert i==layer['layer']==bank['layer']
        widths = bits[str(i)]
        payload = sum(393216*q+49153 for q in widths if q)
        assert layer['bytes_no_ple_table']-payload==bank['bytes_no_ple_table']-268146688
        total += payload
    assert total==gpu['experts_bytes']
    return dict(job=job['job'],job_pid=job['pid'],inference_pid=gpu['pid'],plan_sha256=sha,
                verified_layers=40,expert_bytes=total,other_cuda_bytes=gpu['registered_cuda']-total,
                registered_cuda=gpu['registered_cuda'],ratio=805502976*40/total)


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
