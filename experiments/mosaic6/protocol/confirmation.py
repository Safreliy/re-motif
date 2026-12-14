"""Compare the single confirmation run to previously selected development jobs."""
import argparse
import json
from pathlib import Path

from . import ids, load_tasks
from .raw import check, compact, sha
from .panel import validation, match, read_rows


def validate(confirmed, tuned, tasks):
    def key(r):
        return tuple(r[k] for k in ('seed', 'inner', 'mode', 'order', 'task'))
    reference = {key(r): r for r in tuned}
    check(len(reference) == len(confirmed) == 36, 'wrong confirmation size')
    check(set(reference) == {key(r) for r in confirmed}, 'unmatched confirmation jobs')
    for r in confirmed:
        check(r['phase'] == 'confirm' and r['k'] == 20 and r['task'] in ('c10', 'c11'),
              'wrong confirmation data')
        o = reference[key(r)]
        check(o['phase'] == 'hold', 'wrong development data')
        rows = ids(tasks, r['task'], 20, r['seed'])
        check(sha(compact(rows).encode()) == r['support_sha'], 'support changed')
        match(r, o, ('head_sha', 'batch_sha', 'aug_sha', 'support_sha', 'n_candidates',
                     'steps', 'probe', 'batch', 'method', 'choice', 'proposals_sha',
                     'rule', 'placement', 'strength', 'freeze_bn', 'lr', 'z'))
    result = next(iter(validation(confirmed).values()))
    profiles = [set(sum(tasks[t][phase], [])) for phase in ('hold', 'confirm')
                for t in ('c10', 'c11')]
    check(sum(map(len, profiles)) == len(set.union(*profiles)) == 2500, 'queries overlap')
    result['unique_queries'] = len(profiles[2])+len(profiles[3])
    result['hold_queries'] = len(profiles[0])+len(profiles[1])
    result['jobs_matched'] = len(reference)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation', type=Path)
    parser.add_argument('confirmation', type=Path, nargs='+')
    args = parser.parse_args()
    rows = list(read_rows(args.confirmation))
    prior = [r for r in read_rows([args.validation]) if r['recipe'] == 1]
    result = validate(rows, prior, load_tasks('docs/mosaic5/splits.json'))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
