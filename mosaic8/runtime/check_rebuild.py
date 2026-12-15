"""Verify a second encoding agrees with the frozen-index query run."""
import argparse
import json
from pathlib import Path
from .archive import digest


def check(swap_path, rebuild_dir, variants):
    swap=json.loads(swap_path.read_text(encoding='utf8'))
    requested={(v['source'],v['domains'][0],seed):v for v in variants for seed in v['seeds']}
    rows=[]
    for path in sorted(rebuild_dir.glob('*/*.indexes.*.json')):
        info=json.loads(path.read_text(encoding='utf8'))
        key=(path.parent.name, info['domain'], info['seed'])
        variant=requested.pop(key)
        if info['split']!=swap['split'] or info['batch']!=swap['args']['batch']:
            raise ValueError(f'inconsistent split or batching at {key}')
        if info['baseline']['config']!=info['rebuilt']['config']:
            raise ValueError(f'different document input at {key}')
        sha=info['map_sha256']
        if sha not in variant['sha256'].values():
            raise ValueError(f'unexpected map at {key}')
        observed=[r['results'][info['domain']] for r in swap['runs'].values()
                  if r.get('map_sha256',r.get('sha256'))==sha]
        if not observed:
            raise ValueError(f'no matched fixed-index run at {key}')
        for record in observed:
            if digest(swap_path.parent/record['ranks'])!=record['ranks_sha256']:
                raise ValueError(f'corrupt original ranks at {key}')
            if info['fixed_sha256']!=record['ranks_sha256']:
                raise ValueError(f'different fixed-index ranks at {key}')
        for mode in ('fixed','reindex'):
            file=path.with_name(path.name.replace('.indexes.',f'.{mode}.')+'l')
            if digest(file)!=info[mode+'_sha256']:
                raise ValueError(f'corrupt rebuilt run at {key}')
        rows.append(dict(source=key[0],domain=key[1],seed=key[2],
                         fixed_rank_sha256=info['fixed_sha256'],
                         reindex_rank_sha256=info['reindex_sha256'],
                         seconds=info['rebuilt']['elapsed'],bytes=info['rebuilt']['size'],
                         fixed=info['fixed_metrics'],reindex=info['reindex_metrics']))
    if requested or not rows:
        raise ValueError(f'missing comparisons: {list(requested)}')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--swap',type=Path,default=Path('ce/official/swap.json'))
    parser.add_argument('--directory',type=Path,default=Path('rebuild'))
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=check(args.swap,args.directory,json.loads(args.plan.read_text(encoding='utf8'))['variants'])
    args.out.write_text(json.dumps(rows,indent=2),encoding='utf8')
    print('Matched rank SHA256:',len(rows))
