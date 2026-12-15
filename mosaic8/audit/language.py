"""Independent matched-language audit from both sides of the swap."""
import argparse
import json
from pathlib import Path
import numpy as np

from .bank import read
from .crossover import load_experiment
from .interaction import compare_maps
from .paired import bootstrap, digest, rows, unique


def audit(swap, data, summary):
    info = read(summary)
    if digest(swap) != info['swap_sha256']:
        raise ValueError('wrong experiment')
    labels = {d: unique(rows(data / d / 'dev.jsonl')) for d in ('pg', 'fiqa')}
    cards, returns = load_experiment(swap, labels)
    raw = {}
    result = {'restored': returns, 'sha256': digest(swap), 'tests': {}}
    pg = labels['pg']
    masks = {lang: [i for i, q in enumerate(sorted(pg)) if pg[q]['lang'] == lang] for lang in ('en', 'ru')}
    paired = [[sorted(pg)[i] for i in m] for m in masks.values()]
    if any(e[:-2] != r[:-2] or pg[e]['family'] != pg[r]['family'] for e,r in zip(*paired, strict=True)):
        raise ValueError('translation pairs out of order')
    for stem in info['contrasts']['domain_interaction_en']:
        if '_minus_random_' in stem:
            suffix = stem.split('_')[-1]
            matrix = {t: {s: raw['both_' + suffix][t][s] - raw['random_gain_' + suffix][t][s]
                          for s in info['train_order']} for t in labels}
        else:
            matrix = {t: {s: np.stack([cards[('lang/' + s, stem, s.split('_')[0], i)][t] for i in info['seeds']])
                          for s in info['train_order']} for t in labels}
            raw[stem] = matrix
        scores = {t: {s: matrix[t][s + '_en'] for s in labels} for t in labels}
        domain = compare_maps(labels, scores)
        delta = (matrix['pg']['pg_en'] - matrix['pg']['pg_ru']).mean(0)
        language = delta[masks['en']] - delta[masks['ru']]
        boots = bootstrap(language, [pg[q]['family'] for q in paired[0]])
        stats = {}
        for i, metric in enumerate(('ndcg10','recall50')):
            for key, mean, interval in (
                    ('domain_interaction_en',domain[metric]['interaction'],domain[metric]['ci95']),
                    ('language_interaction_pg',language[:,i].mean(),np.quantile(boots[:,i],[.025,.975]).tolist())):
                target = info['contrasts'][key][stem][metric]
                np.testing.assert_allclose([mean,*interval], [target['mean'],*target['ci95']], atol=1e-10)
                stats.setdefault(key,{})[metric] = dict(mean=mean, ci95=interval)
        result['tests'][stem] = stats
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('swap','data','summary'):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
