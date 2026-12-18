"""Paired document bootstrap. Input JSONL rows: id,domain,targets,nll_t,nll_s[,acc_t,acc_s]."""
import json
import math
import random
import sys


def paired(rows, repeats=5000):
    groups = {}
    ids = set()
    for r in rows:
        if r['id'] in ids or type(r['targets']) is not int or r['targets'] <= 0:
            raise ValueError('duplicate ID or bad count')
        ids.add(r['id'])
        for k in ('nll_t','nll_s'):
            if not math.isfinite(r[k]) or r[k] < 0:
                raise ValueError(k)
        groups.setdefault(r['domain'], []).append(r)
    if not ids:
        raise ValueError('empty evaluation')
    accuracy = any('acc_t' in r or 'acc_s' in r for r in rows)
    if accuracy and not all(0 <= r[k] <= 1 for r in rows for k in ('acc_t','acc_s')):
        raise ValueError('expected document scores in [0,1]')

    top1 = any('correct_t' in r or 'correct_s' in r for r in rows)
    if top1 and not all(type(r[k]) is int and 0 <= r[k] <= r['targets']
                        for r in rows for k in ('correct_t','correct_s')):
        raise ValueError('expected count of correct tokens')

    kl = any('kl_sum_t' in r or 'kl_sum_s' in r for r in rows)
    if kl and not all(math.isfinite(r.get(k,math.nan)) for r in rows for k in ('kl_sum_t','kl_sum_s')):
        raise ValueError('expected paired sums of teacher KL')

    def score(sample):
        n = sum(r['targets'] for r in sample)
        t, s = (math.fsum(r[k] for r in sample)/n for k in ('nll_t','nll_s'))
        out = dict(ppl_t=math.exp(t), ppl_s=math.exp(s), growth_pct=100*math.expm1(s-t))
        if kl:
            out['delta_kl_vs_teacher'] = math.fsum(r['kl_sum_s']-r['kl_sum_t'] for r in sample)/n
        if top1:
            out['token_drop_pp'] = 100*sum(r['correct_t']-r['correct_s'] for r in sample)/n
        if accuracy:
            out['drop_pp'] = 100*math.fsum(r['acc_t']-r['acc_s'] for r in sample)/len(sample)
        return out

    rng = random.Random(1919)
    strata = [sorted(groups[k], key=lambda r:r['id']) for k in sorted(groups)]
    samples = [score([rng.choice(g) for g in strata for _ in g]) for _ in range(repeats)]
    result = score(rows)
    intervals = {}
    for key in result:
        values = sorted(s[key] for s in samples)
        intervals[key] = [values[round((repeats-1)*q)] for q in (.025,.975)]
    return dict(point=result, ci95=intervals, documents=len(ids), targets=sum(r['targets'] for r in rows),
                domains={k:len(g) for k,g in groups.items()}, seed=1919, repeats=repeats)


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf8') as f:
        print(json.dumps(paired([json.loads(line) for line in f]), indent=2))
