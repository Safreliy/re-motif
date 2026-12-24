"""Check E's two CUDA probe processes against the cal-only control."""
import json
from hashlib import sha256
from pathlib import Path
import sys

def verify(folder, initial):
    receipt=json.loads((folder/'gpu.receipt.json').read_bytes())
    assert receipt['status']=='passed' and receipt['returncode']==0
    digest=lambda name: sha256((folder/name).read_bytes()).hexdigest()
    assert digest('job.json')==receipt['manifest_sha256']
    runs=json.loads((folder/'probe.json').read_bytes())
    for name in ('probe.json','probe.default.json','probe.deterministic.json'):
        assert digest(name)==receipt['outputs_sha256'][name]
    ref=runs['default']
    assert ref['initial']['state']==initial and ref['seed']==25
    result={}
    for mode,d in runs.items():
        assert d==json.loads((folder/f'probe.{mode}.json').read_bytes())
        assert d['deterministic']==(mode=='deterministic')
        for key in ('input_sha','train_sha','initial','config','seed','params_checked'):
            assert d[key]==ref[key]
        assert d['sdpa_forward_rebuild']['changed']==0
        counts=[len(d['changed_parameters'])]
        for name in ('fresh_spec','fresh_control'):
            fresh=d[name]
            assert not fresh['logits']['changed'] and not any(fresh['changed_top2_ordered'])
            counts.append(len(fresh['changed_grad']))
        layer=d['last_layer']
        assert not any(x['changed'] for x in layer['gather'])
        sdpa=[x['changed'] for x in layer['sdpa']]
        if d['deterministic']:
            assert not any(counts+sdpa)
        result[mode]=dict(gradient_tensors=counts,checked=d['params_checked'],
                          sdpa=sdpa,max_abs=max(x['max_abs'] for x in layer['sdpa']),
                          n=layer['sdpa'][0]['n'],graph=d['backend']['graph'])
    return dict(probe_sha=digest('probe.json'),initial_sha=initial,input_sha=ref['input_sha'],runs=result)

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),json.loads(Path(__file__).with_name('closed25.json').read_text())['initial_sha']),indent=2))
