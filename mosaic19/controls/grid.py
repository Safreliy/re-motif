"""Compare matching B S2 R0 grid outputs with rowwise mixed precision."""
import json
import argparse
from pathlib import Path
from .compare import compare


def paired(bank,row):
    data = bank['inputs']['dev']
    args = bank['args']
    if (args['s'],args['rank']) != (2,0) or row['method']!='mixed'+str(args['k']):
        raise ValueError('wrong bank or budget')
    payload = sum(bank['payload'].values())
    if payload!=row['budget']:
        raise ValueError('payload')
    name = 'B'+str(args['k'])
    docs = bank['trained']['docs']
    if set(docs)==set(map(str,range(len(data['docs'])))):
        docs = {str(key):docs[str(i)] for i,key in enumerate(data['docs'])}
    other = dict(layer=args['layer'],split='dev',n=data['tokens'],sha256=data['sha256'],
                 method=name,docs=docs)
    return dict(bank_sha256=bank['sha256'],dev_sha256=data['sha256'],
                bank_bytes=payload,mixed_bytes=row['bytes'],
                bank_moe=bank['trained']['moe_nmse'],mixed_moe=row['moe_nmse'],
                **compare(other,row))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--suffix',default='_n64_s1901')
    args = parser.parse_args()
    root = args.directory
    tag = f'L{args.layer:02}'
    rows = (root/f'controls_{tag}_all_dev.jsonl').read_text(encoding='utf8').splitlines()
    table = {r['method']:r for r in map(json.loads,rows)}
    for k in [32,64,80,128]:
        path = root/f'bank_{tag}_K{k:03}_S2_R0{args.suffix}.json'
        bank = json.loads(path.read_text(encoding='utf8'))
        print(json.dumps(paired(bank,table['mixed'+str(k)]),allow_nan=False))
