"""Offline arithmetic and protocol checks. Standard library only."""
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))


def exact_maps():
    for shift in range(4):
        seen = [(i,j) for i,j in product(range(4), repeat=2) if (j-i)%4 != shift]
        for a in range(4):
            b = (a+shift)%4
            c = {e: Fraction(1,3) if a==e[0] or b==e[1] else Fraction(-1,6) for e in seen}
            for k in range(4):
                assert sum(v for (i,j),v in c.items() if k==i) == (k==a)
                assert sum(v for (i,j),v in c.items() if k==j) == (k==b)
            assert sum(v*v for v in c.values()) == Fraction(5,6)
            assert sum(map(abs,c.values())) == 3


def synthetic():
    r = read('live/reference.json')['records']
    assert len(r) == len({(x['share'],x['seed'],x['init'],x['arm']) for x in r}) == 72
    for scale in ('small','random'):
        def values(arm, n):
            rows = [x for x in r if x['arm']==arm and x['share']==1 and x['init']==scale]
            assert len(rows)==3 and all(x['bytes']==956 for x in rows)
            return mean(x['support_query_mse'][str(n)] for x in rows)
        print('Synthetic, share=1,',scale, 'relative MSE gain vs static (%)',
              [round(100*(1-values('evolving',n)/values('static',n)),3) for n in (0,16)])


def smol():
    obj = read('smollm/results.json')
    rows = obj['rows']
    assert len(rows)==144
    for shot in (0,4,16):
        sub = [x for x in rows if x['support']==shot]
        assert len(sub) == len({(x['layer'],*x['pair']) for x in sub}) == 48
        for k, target in obj[f'macro_{shot}'].items():
            assert math.isclose(mean(x['error'][k] for x in sub),target)
        k = 'factor_links' if shot else 'factor'
        print('SmolLM2',shot,'relative SSE',round(obj[f'macro_{shot}'][k],6),
              'wins',sum(x['error'][k]<1 for x in sub))


def qwen():
    obj = read('qwen/results.json')
    assert set(map(tuple,obj['unseen'])) == {(2,3),(3,4),(4,5),(5,2)}
    assert len(obj['seen'])==12 and len(set(map(tuple,obj['unseen']+obj['seen']))) == 16
    assert obj['bank_bytes'] == 196608 == obj['extra_gate_bits']//8
    assert obj['link_bytes']==24
    cases = obj['local']
    diag = read('qwen/interaction.json')
    projection = read('qwen/ceiling.json')
    assert set(projection) == set(diag) == set(cases) == {'2/3','3/4','4/5','5/2'}
    for p in cases:
        assert diag[p]['identity_max_abs']<1e-10
        assert cases[p]['uncorrected']==1
        assert 0 <= projection[p]['tokenwise_sse'] <= projection[p]['static_sse']
        assert projection[p]['static_sse'] <= min(v for k,v in cases[p].items()
                                                if k.startswith(('factor','donor','zero'))) + 1e-6
    print('Qwen3 best possible relative SSE in the frozen span', projection['3/4'])
    for mode in ('static_sse','tokenwise_sse'):
        print(mode,mean(row[mode] for row in projection.values()))
    for key in ('factor0','donor16','zero16','factor16','private16'):
        print('Qwen3',key,'relative SSE',round(mean(x[key] for x in cases.values()),6))
    print('Oracle SSE',round(mean(x['oracle_relative_sse'] for x in diag.values()),6))
    scores = obj['language']
    parity = read('qwen/parity.json')
    assert parity['native_window']==0 and 0<=parity['hidden_relative_l2']<1e-4
    assert parity['measured_nll']==scores['original']['mean_nll_by_article'][0]
    assert abs(parity['transformers_nll']-parity['measured_nll'])<1e-4
    for name, score in scores.items():
        assert len(score['mean_nll_by_article']) == 16
        ppl = math.exp(mean(score['mean_nll_by_article']))
        assert math.isclose(ppl,score['ppl'])
        print('Qwen3',name,'PPL',round(ppl,5))
    # Exploratory paired resampling of complete article windows, no multiplicity correction.
    d = [i-j for i,j in zip(scores['factor16']['mean_nll_by_article'],
                           scores['uncorrected']['mean_nll_by_article'], strict=True)]
    g = random.Random(903)
    bs = sorted(100*math.expm1(sum(g.choices(d,k=16))/16) for _ in range(20000))
    print('Relative PPL change and descriptive interval (%)',
          [round(x,4) for x in (100*math.expm1(mean(d)),bs[500],bs[19499])])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    exact_maps()
    synthetic()
    smol()
    qwen()
