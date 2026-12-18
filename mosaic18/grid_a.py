"""Verify the matched 2048-step LR grids and isolate the FFN contrast."""
import csv
import json
from pathlib import Path
import sys
if __package__:
    from .check_lr_a import inspect
else:
    from check_lr_a import inspect


def grid(root):
    common = []
    for arch in 'nm':
        rows = []
        for suffix in ('p0125','p025','p05','p075','f05','f025','r05f025'):
            run = arch+suffix
            p = root/run
            (a, files, docs), means = inspect(p)
            r = json.loads((p/'result.json').read_text(encoding='utf8'))
            cfg = json.loads((p/'args.json').read_text(encoding='utf8'))
            assert a.pop('probe_a') == (suffix == 'f05')
            assert a.pop('variant') == ('narrow' if arch == 'n' else 'bank:matrix')
            common.append((a,files,docs,r['stream_sha256'],r['init_rest_sha256']))
            assert common[-1] == common[0]
            assert r['step'] == 2048 and r['tokens'] == 16777216
            base = cfg['lr']
            ffn = cfg['ffn_lr'] or base
            key = 'private' if arch == 'n' else 'shared'
            assert r['groups'] == {'rest':dict(lr_scale=1.,params=54551552),
                                   key:dict(lr_scale=ffn/base,params=18874368)}
            rows.append(dict(run=run, rest_lr=base, ffn_lr=ffn, dev_ppl=r['dev']['ppl']))
        control = {x['rest_lr']:x['dev_ppl'] for x in rows if x['rest_lr']==x['ffn_lr']}
        assert set(control) == {.000125,.00025,.0005,.00075}
        if arch == 'n':
            rates = [(x['rest_lr'],x['ffn_lr']) for x in rows]
        else:
            assert rates == [(x['rest_lr'],x['ffn_lr']) for x in rows]
        for x in rows:
            yield dict(**x, pct_vs_same_rest=100*(x['dev_ppl']/control[x['rest_lr']]-1),
                       pct_vs_best_global=100*(x['dev_ppl']/min(control.values())-1))


if __name__ == '__main__':
    table = list(grid(Path(sys.argv[1])))
    with Path(sys.argv[2]).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
