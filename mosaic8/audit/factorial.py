"""Separate the influence of route choice and coefficient fitting on dev."""
import argparse
import json
from pathlib import Path

from .paired import unique, rows, digest, slices
from .domains import check
from .bank import read


def compare(path, data):
    info = read(path)
    if info['split'] != 'dev' or info['seeds'] != [81,82,83]:
        raise ValueError('unexpected factorial design')
    out = {}
    for run, group in info['domains'].items():
        domain = group['domain']
        labels = unique(rows(data / domain / 'dev.jsonl'))
        scores = {}
        for entry in group['runs'].values():
            ranks = path.parent / entry['ranks']
            if digest(ranks) != entry['sha256']:
                raise ValueError('factorial rank mismatch')
            key = (entry['coeff'],entry['route'],entry['seed'])
            if key in scores:
                raise ValueError('repeated cell')
            scores[key] = check(labels,ranks,entry['metrics'])
        def value(left,right):
            return [scores[left,right,i] for i in info['seeds']]
        tests = {}
        for c,r in (('learned','none'),('learned','random'),('learned','foreign'),('random','random')):
            if (c,r,81) not in scores:
                continue
            result = slices(domain,labels,value(c,r),value('learned','learned'))
            tests[c+'_'+r] = {k:v['ndcg10'] for k,v in result.items()}
        ablated = slices(domain,labels,value('random','none'),value('learned','none'))
        tests['coefficients_only'] = {k:v['ndcg10'] for k,v in ablated.items()}
        out[run] = dict(count=len(scores), contrasts=tests)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('path','data'):
        parser.add_argument(key, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))


def early_lock(root, data, swap):
    """Check complete trajectories up to freezing, then compare held-out dev outcomes."""
    labels = unique(rows(data / 'fiqa' / 'dev.jsonl'))
    summary = read(root / 'summary.json')
    runs = summary['runs']
    references = {r['path'].replace(chr(92), '/'): r['results']['fiqa']['ranks_sha256']
                  for r in read(swap)['runs'].values() if r.get('path')}
    seeds, cuts = (81, 82, 83), (0, 1, 84, 168, 336)
    matrices, counts = {}, {}
    for cut in cuts:
        matrices[cut], counts[cut] = [], []
        for seed in seeds:
            key = f'lock{cut}.{seed}'
            entry = runs[key]
            steps = entry['changed_per_step']
            full = runs[f'lock336.{seed}']['changed_per_step']
            if (len(steps) != 336 or entry['lock_step'] != cut or any(steps[cut:])
                    or steps[:cut] != full[:cut] or entry['seed'] != seed or entry['train_steps'] != 336):
                raise ValueError('different address trajectory ' + key)
            if digest(root / (key + '.pt')) != entry['map_sha256']:
                raise ValueError('inconsistent map ' + key)
            rank = root / (key + '.dev.jsonl')
            if cut in (0, 336):
                method = 'axes' if cut else 'axes_random'
                if references[f'ce/fiqa11r/{method}.{seed}.pt'] != digest(rank):
                    raise ValueError('inconsistent reference ' + key)
            matrices[cut].append(check(labels,rank,entry['dev']))
            counts[cut].append(sum(steps))
    return {str(cut):dict(changes=counts[cut],
                          scores=slices('fiqa',labels,matrices[336],matrices[cut])['all']) for cut in cuts}
