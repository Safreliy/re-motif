"""Document bootstrap for bank summaries and calibration allocation controls."""
import argparse
import json
from pathlib import Path
from .compare import compare


def paired(bank,control,variant):
    data = bank['inputs']['dev']
    assert control['calibration_sha256']==bank['inputs']['calibration']['sha256']
    args = bank['args']
    docs = bank[variant]['docs']
    if set(docs)==set(map(str,range(len(data['docs'])))):
        docs = {str(key):docs[str(i)] for i,key in enumerate(data['docs'])}
    other = dict(layer=args['layer'],split='dev',n=data['tokens'],sha256=data['sha256'],
                 method=f"K{args['k']}_{variant}",docs=docs)
    return dict(bank_sha256=bank['sha256'],dev_sha256=data['sha256'],
                bank_checkpoint_bytes=bank['bytes'],control_payload_bytes=control['bytes'],
                bank_moe=bank[variant]['moe_nmse'],control_moe=control['moe_nmse'],
                **compare(other,control))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--tag',default='')
    parser.add_argument('--banks',nargs='+',default=['K192_S2_R0_full_q4x80','K176_S2_R0_fullab_q4x131'])
    args = parser.parse_args()
    tag = f'L{args.layer:02}'
    controls = (args.directory/f'controls_{tag}_allocate{args.tag}_dev.jsonl').read_text(encoding='utf8')
    for name in args.banks:
        path = args.directory/f'bank_{tag}_{name}.json'
        bank = json.loads(path.read_text(encoding='utf8'))
        for variant in ('trained','trained_no_sharing'):
            if variant not in bank:
                continue
            for control in map(json.loads,controls.splitlines()):
                print(json.dumps(paired(bank,control,variant),allow_nan=False))
