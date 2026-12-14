"""Matched long-run grid, two resolutions and a narrower compute control."""
import json
from pathlib import Path
import sys
from audit_grid import load_grid, KEYS, paired, pair_summary, require, BRANCHES


def run(root):
    methods = [b+'_'+m for b in BRANCHES for m in ('st','fixed')]
    grids = {p:load_grid(root,p,methods) for p in ('a19','a21','a22')}
    results = {}
    for p,g in grids.items():
        for k in KEYS:
            paired(*(g[m][k] for m in methods))
            for m in methods:
                row = g[m][k]["job"]
                require(row["steps"] == 160 and row["aug"] and row["contiguous"], p)
                require(row["fixed"] == m.endswith('_fixed'), p)
                paired(g[m][k], grids['a19'][m][k], head=p!='a21')
                source = json.loads((root/row['source']).with_suffix('.json').read_bytes())
                require(source['steps']==3000 and source['grow']==[200,400], 'source budget')
                require(source.get('pyramid',False)==(p!='a19') and
                        source.get('width',64)==(48 if p=='a21' else 64),'source width')
                ref = json.loads((root/grids['a19'][m][k]['job']['source']).with_suffix('.json').read_bytes())
                for field in ('sampled_sha','aug_sha'):
                    require(source[field] == ref[field],field)
        results[p] = {}
        for mode in ('st','fixed'):
            pair = ['static_'+mode,'frequency_'+mode]
            row = pair_summary(g,*pair)
            row['by_task'] = {t:pair_summary(g,*pair,[k for k in KEYS if k[0]==t])['mean']
                              for t in ('c10','c11')}
            results[p][mode] = row
        results[p]['st_minus_fixed'] = results[p]['st']['mean'] - results[p]['fixed']['mean']
        results[p]['st_minus_a19'] = results[p]['st']['mean'] - results['a19']['st']['mean']
    return results


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
