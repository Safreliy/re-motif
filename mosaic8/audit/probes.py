"""Post-dev stress tests. None of these results enters the finalist selection."""
import argparse
import json
from pathlib import Path
from statistics import median

from .bank import read
from .crossover import load_experiment, matched
from .paired import rows, replay, slices, unique, digest
from .real_a import dev
from .speed import timing


def shuffled(directory, labels, expected=None):
    metadata = read(directory / 'shuffle.json')
    result = {}
    for domain, queries in labels.items():
        candidate, control = [], []
        for seed in ('808', '809', '810'):
            key = 'shuffle_' + seed
            path = directory / f'{key}.{domain}.jsonl'
            if digest(path) != metadata[key]['metrics'][domain]['rank_sha256']:
                raise ValueError('shuffle rank digest mismatch')
            if expected and expected[f'ab/b/domain/maps/{key}.u16'] != metadata[key]['sha256']:
                raise ValueError('shuffle card digest mismatch')
            control.append(replay(queries, unique(rows(path))))
            candidate.append(replay(queries, unique(rows(directory / f'{seed}.{domain}.jsonl'))))
        result[domain] = slices(domain, queries, control, candidate)['all']
    return result


def challenge(root, path, archive):
    if digest(path) != '3569f9676bf7f75d9ea50ee917f9ff363378de0cd68e8c4f5e2549d6932a96aa':
        raise ValueError('challenge cohort has changed')
    pg = unique(rows(path))
    labels = {'pg': pg, 'fiqa': dev(archive)}
    cards, returned = load_experiment(root / 'ce/challenge/swap.json', labels)
    out = {'returns': returned}
    for name in ('both_contrast', 'random_gain_contrast'):
        result = matched(cards, labels, name)
        out[name] = dict(interaction=result['interaction'], **{
            k: v['all'] for k, v in result['domains']['pg'].items()})
    b3 = root / 'ab/b/challenge'
    def scores(pattern):
        return [replay(pg, unique(rows(b3 / f'{key}.pg.jsonl')))
                for key in ([pattern] if pattern == 'base' else
                            [f'{pattern}_{s}' for s in (808, 809, 810)])]
    out['B3CE'] = {key: slices('pg', pg, scores(key), scores('own'))['all']
                   for key in ('base', 'foreign')}
    return out


def by_length(root):
    out = {}
    for length in (16, 48, 96):
        folder = root / f's17.L{length}'
        variants = read(folder / 'config.json')['args']['variants']
        out[str(length)] = summaries = {}
        checks = set()
        for name in variants:
            samples = []
            for i in range(4):
                record = read(folder / (name + (f'.r{i}' if i else '') + '.json'))
                if not record['graph'] or record['round'] != i:
                    raise ValueError('incorrect repeat or graph')
                checks.add(tuple(record[key]['tokens_sha256'] for key in ('single','large')))
                one, batch = timing(record['single']), timing(record['large'])
                samples.append(dict(p50=one['p50_ms'], p95=one['p95_ms'],
                                    qps=batch['queries_per_s'], peak=batch['peak_alloc_bytes'],
                                    state=batch['state_bytes'], energy=batch['board_J_1k']))
            summaries[name] = {k: median(r[k] for r in samples) for k in samples[0]}
            summaries[name]['qps_runs'] = [r['qps'] for r in samples]
        if len(checks) != 1:
            raise ValueError('token mismatch')
    return out


def stress(root, labels):
    out = {}
    for domain, queries in labels.items():
        for position in ('first', 'last'):
            for length in (96, 256):
                key = f'{domain}.dev.{position}.{length}'
                values = [replay(queries, unique(rows(root / f'{variant}.{key}.ranks.jsonl')))
                          for variant in ('fp16','bias')]
                out[key] = slices(domain, queries, [values[0]], [values[1]])['all']
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pg', 'archive', 'cohort', 'challenges', 'switchdev', 'd8L', 'd10'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    labels = {'pg': unique(rows(args.pg)), 'fiqa': dev(args.archive)}
    result = dict(shuffle=shuffled(args.switchdev / 'ab/b/switch/dev', labels),
                  challenge=challenge(args.challenges, args.cohort, args.archive),
                  bench=by_length(args.d8L), long=stress(args.d10, labels))
    print(json.dumps(result, indent=2))


def final_stress(root, swap, data):
    """Audit all 100 final dev stress rankings against the unmodified short calls."""
    from .domains import check
    metadata = read(swap)
    output = {}
    for domain in ('pg','fiqa'):
        queries = data / domain / 'dev.jsonl'
        labels = unique(rows(queries))
        scores = {}
        stats = {}
        for run in metadata['runs'].values():
            if run['return_step']:
                continue
            if run['role']=='base':
                label, folder = 'base','base'
            elif run['map_domain']==domain and run['role'] in ('primary','control'):
                label = 'primary' if run['role']=='primary' else ('lora' if 'lora' in run['roles'] else 'random')
                folder = label + str(run['seed'])
            else:
                continue
            source = root / folder
            record = read(source / (domain + '.long.json'))
            if (record['map_sha256'] != run.get('map_sha256') or digest(queries) != record['queries_sha256']
                    or record['index_sha256'] not in metadata['data'][domain].values()):
                raise ValueError('stress input mismatch: ' + folder)
            if record['runs']['short.96']['ranks_sha256'] != run['results'][domain]['ranks_sha256']:
                raise ValueError('other baseline')
            for key,m in record['runs'].items():
                f = source / f'{domain}.{key}.jsonl'
                if digest(f) != m['ranks_sha256']:
                    raise ValueError('rank file changed')
                params = [m[k] for k in ('mean_tokens','max_tokens','truncated','limit')]
                if params != stats.setdefault(key,params):
                    raise ValueError('inconsistent tokenization')
                yy = scores.setdefault(key,{}).setdefault(label,[])
                yy.append(check(labels,f,m))
        out = {}
        for key, val in scores.items():
            if {k:len(v) for k,v in val.items()} != {'base':1,'random':3,'primary':3,'lora':3}:
                raise ValueError('missing stress test methods')
            out[key] = dict(inputs=stats[key], **{
                k:slices(domain, labels, val['base'],v)['all'] for k,v in val.items() if k!='base'})
        output[domain]=out
    return output
