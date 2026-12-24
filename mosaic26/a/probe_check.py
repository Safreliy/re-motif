"""Bind the isolated E execution to the matched Spec control and CPU window order."""
import hashlib
import json
from pathlib import Path
import sys
import torch
from .ledger import sha


def verify(root,control,train):
    receipt = json.loads((root/'gpu.receipt.json').read_text())
    inputs = json.loads((root/'job.json').read_text())['inputs_sha256']
    assert receipt['status']=='passed' and receipt['returncode']==0
    for f in ('control','backward_probe','halves','policy'):
        assert sha(Path(__file__).with_name(f+'.py'))==inputs[f'mosaic26/a/{f}.py']
    for f,v in receipt['outputs_sha256'].items():
        assert sha(root/f)==v
    pair = json.loads((root/'probe.json').read_text())
    normal = pair['default']
    train_hash = sha(train)
    windows = (train.stat().st_size-1)//256
    starts = torch.randperm(windows,generator=torch.Generator().manual_seed(2500))[:32].tolist()
    with train.open('rb') as stream:
        raw = bytearray()
        for i in starts:
            stream.seek(256*i)
            raw.extend(stream.read(257))
    assert len(raw)==32*257
    input_hash = hashlib.sha256(raw).hexdigest()
    result = dict(probe_sha=sha(root/'probe.json'),initial=normal['initial'],input_sha=input_hash)
    for label,row in pair.items():
        assert row==json.loads((root/f'probe.{label}.json').read_text())
        assert row['initial']==normal['initial']
        assert row['initial']['state']==control['initial_sha']
        assert row['config']==normal['config'] and row['config']['kind']=='spec'
        assert row['train_sha']==train_hash and row['input_sha']==input_hash
        assert row['deterministic']==(label=='deterministic')
        assert row['sdpa_forward_rebuild']['changed']==0
        for key in ('fresh_spec','fresh_control'):
            assert not any(row[key]['changed_top2_ordered']) and row[key]['logits']['changed']==0
        stats = row['changed_parameters']
        info = dict(backend=row['backend'],total=row['params_checked'],different=len(stats),
                    fresh_spec=len(row['fresh_spec']['changed_grad']),
                    fresh_control=len(row['fresh_control']['changed_grad']),
                    max_abs=max((s['max_abs'] for s in stats.values()),default=0),
                    recipe={k:s for k,s in stats.items() if k.endswith('recipe')},
                    isolated=row['last_layer'])
        result[label] = info
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    root,control,train = map(Path,sys.argv[1:])
    print(json.dumps(verify(root,json.loads(control.read_text()),train),indent=2))
