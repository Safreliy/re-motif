"""B3 explanatory control. Keep changed slots and candidate-rank counts fixed."""
import torch

from .bench import dump, evaluate, load_map, parser
from .domain import control
from .packed import load,sha
from .switch import SEEDS, NAME, encode_map, evaluation_data, install, read_json


def main():
    p = parser()
    p.set_defaults(bundle='switch')
    args = p.parse_args()
    torch.manual_seed(808)
    torch.set_float32_matmul_precision('highest')
    root = args.out/args.bundle
    lock = read_json(root/'selection.json')
    if lock['domains']!=args.domains or args.bs!=lock['bs']:
        raise ValueError('different domains or batching')
    if lock['bank_sha256']!=sha(root/'deploy'/'bank.pt'):
        raise ValueError('different bank')
    for d in args.domains:
        if (sha(args.cache/d/'docs.npy')!=lock['indices'][d]['index'] or
                sha(args.data/d/'docs.jsonl')!=lock['indices'][d]['docs']):
            raise ValueError('different retrieval corpus')
    model,tok = load(root/'deploy')
    data = evaluation_data(args,tok)
    out = root/args.split
    fixed = load_map(args.out,NAME)
    records = {}
    for seed in SEEDS:
        mixed = load_map(args.out/f'discrete{seed}_0',NAME)
        expected = encode_map(control(fixed,mixed,'shuffle',seed),fixed['routes'])
        name = f'shuffle_{seed}'
        file = args.out/'domain'/'maps'/f'{name}.u16'
        payload = file.read_bytes()
        if payload!=expected:
            raise ValueError('does not match preselected permutation')
        install(model,payload)
        metrics = evaluate(model,data,out,name)
        if args.split=='dev':
            original = read_json(args.out/'domain'/'results.json')[name]['metrics']
            if original!=metrics:
                raise RuntimeError('differs from original dev replay')
        records[name] = dict(sha256=sha(file),metrics=metrics)
    dump(out/'shuffle.json',records)


if __name__=='__main__':
    main()
