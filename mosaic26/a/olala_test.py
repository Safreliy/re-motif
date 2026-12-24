"""Check the six Olala A contrasts using only published CPU aggregates."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


def check(summary, audit):
    c, d = (json.loads(p.read_bytes()) for p in (summary, audit))
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    assert digest == d['source_sha256']['summary']
    assert c['split'] == 'test' and c['backend'] == 'cpu'
    for field in ('release', 'binding', 'plan', 'windows', 'panel_receipt'):
        assert c[field+'_sha256'] == d['cpu_'+field+'_sha256']
    assert all(d['tests'].values()) and d['independent_aggregate_max_difference'] == 0
    assert c['documents'] == d['tested_documents'] == 24
    assert c['targets_per_condition'] == d['targets_per_condition'] == 3048
    assert len(c['runs']) == d['conditions'] == 22
    assert sum(len(x['contrasts']) for x in c['families'].values()) == d['contrasts'] == 17
    family = c['families']['a']
    primary = family['primary_contrast']
    assert primary == 'adaptive-replay'
    pairs = family['contrasts']
    assert len(pairs) == 6

    def loss(arm, seed):
        key = 'native' if arm == 'native' else f'a-{arm}-{seed}'
        run = c['runs'][key]
        assert run['tokens'] == 3048
        value = run['nll_sum'] / run['tokens']
        assert abs(math.exp(value) - run['ppl']) < 1e-11
        return value

    results = {}
    for name, row in pairs.items():
        left, right = name.split('-')
        values = [loss(left, i)-loss(right, i) for i in (26, 27, 28)]
        for seed, delta in enumerate(values, 26):
            assert abs(delta-row['paired_seed_delta_nll'][str(seed)]) < 1e-12
        m, sd = mean(values), stdev(values)
        assert abs(m-row['delta_nll']) < 1e-12
        assert abs(sd-row['seed_stdev']) < 1e-12
        for nll, pct in zip([m, *row['ci95_documents']],
                            [row['delta_ppl_percent'], *row['ci95_ppl_percent']], strict=True):
            assert abs(100*math.expm1(nll)-pct) < 1e-10
        results[name] = dict(delta_nll=m, starts_26_27_28=values, seed_sd=sd,
                             article_ci95_from_c=row['ci95_documents'],
                             delta_ppl_percent=100*math.expm1(m),
                             article_ppl_ci95_from_c=row['ci95_ppl_percent'])
    adjusted = 0
    secondary = sorted((r['disagreement_p'], k) for k, r in pairs.items() if k != primary)
    for index, (p, name) in enumerate(secondary):
        adjusted = min(1, max(adjusted, (len(secondary)-index)*p))
        assert abs(adjusted-pairs[name]['holm_p']) < 1e-12
        results[name]['holm_p'] = adjusted
    return dict(summary_sha256=digest, audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
                primary=primary, documents=24, targets=3048, contrasts=results)


if __name__ == '__main__':
    print(json.dumps(check(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
