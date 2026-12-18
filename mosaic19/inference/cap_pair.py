"""Compare CPU PLE offload runs with matched inputs and different live-call caps."""
from pathlib import Path
import sys
from statistics import mean, median
from .network_audit import latest, resolve, validate
from ..protocol.bootstrap import paired


def read(roots, tag, cap):
    path = resolve(roots, 'infer_' + tag + '.jsonl')
    events = latest(path)
    args = events[0]['args'].copy()
    assert args.pop('cap') == cap and args.pop('tag') == tag
    assert args['dense'] == args['group'] == 4 and args['ple'] == 0
    assert not args['ordered_bank'] and args['sliced_attn']
    def select(kind):
        return [e for e in events if e['event'] == kind]
    banks = [(e['layer'], e['sha256']) for e in select('bank')]
    assert [i for i, _ in banks] == list(range(40))
    prompt, = select('prompt')
    docs = select('dev')
    inputs = [(e['id'], e['corpus'], e['token_sha256'], e['targets']) for e in docs]
    assert len(inputs) == 21 and all(e['targets'] == 255 for e in docs)
    summary = list(validate(path, roots))
    assert len(summary) == 3 and all(e['complete'] for e in summary)
    trials = {(e['context'], e['rep']): e for e in select('bench')}
    assert len(trials) == 9
    sql, = select('sql')
    questions = [(r['id'],r['db_sha256'],r['token_sha256'],r['gold']) for r in sql['rows']]
    assert len(questions) == 24
    return (args, banks, prompt['sha256'], inputs, events[0]['torch_version'], questions), docs, trials, sql['rows']


def compare(roots):
    a, base, x, u = read(roots, 'chosenple0', 0)
    b, capped, y, v = read(roots, 'chosenple0cap8', 8)
    assert a == b and x.keys() == y.keys()
    import json
    ref = json.loads(resolve(roots, 'network_full176.json').read_bytes())
    for corpus, source in [('pilot', ref), ('prose', ref['prose'])]:
        rows = []
        calls = []
        domains = {e['id']: e['domain'] for e in source['rows']}
        for t, s in zip(base, capped):
            if s['corpus'] != corpus:
                continue
            counts = s['calls_before_after']
            assert len(counts) == 40 and all(0 <= v <= min(u, 8*256) and u <= 16*256 for u,v in counts)
            calls.extend(counts)
            rows.append(dict(id=t['id'], domain=domains[t['id']], targets=t['targets'],
                             nll_t=t['nll'], nll_s=s['nll'], correct_t=t['correct'], correct_s=s['correct']))
        print(corpus, 'live per token-layer on cap8 routes', [sum(c)/(256*len(calls)) for c in zip(*calls)])
        result = paired(rows)
        print(result['point'], result['ci95']['growth_pct'])
    print('SQL correct, mean NLL',[(sum(r['correct'] for r in q), mean(r['nll'] for r in q)) for q in (u,v)])
    print('changed SQL predictions',sum(l['pred'] != r['pred'] for l,r in zip(u,v)))
    for ctx in (64,2048,8192):
        for metric in ('prefill','decode_ms'):
            samples = [[run[ctx,i][metric] for i in range(3)] for run in (x,y)]
            print(ctx,metric,[(median(s), min(s), max(s)) for s in samples],
                  'time saved %',100*(1-median(samples[1])/median(samples[0])))
    for key in sorted(x):
        print(key, 'same tokens', x[key]['generated'] == y[key]['generated'],
              'prefill s, decode ms', [(r['prefill'], r['decode_ms']) for r in (x[key], y[key])])


if __name__ == '__main__':
    compare(tuple(map(Path, sys.argv[1:])))
