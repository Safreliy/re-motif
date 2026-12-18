"""Independent paired resampling of diagonal controls and long prose windows."""
import itertools
import json
import math
import random
import sys
from pathlib import Path


def interval(keys,delta):
    rng = random.Random(1919)
    draws = (itertools.product(keys,repeat=4) if len(keys)==4 else
             (rng.choices(keys,k=len(keys)) for _ in range(5000)))
    values = sorted(delta(draw) for draw in draws)
    return [values[round((len(values)-1)*p)] for p in (.025,.975)]


def controls(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    checks = {}
    for f in sorted(root.glob('bank_L00_*_diag*_q4x*.json')):
        b = read(f.name)
        a = b['args']
        full = a['tag']=='_diagfull'
        teacher = read('teacher_full.json' if full else 'teacher_pilot.json')
        for r in teacher:
            if b['inputs'][r['split']]['sha256']!=r['sha256']:
                raise ValueError('capture SHA')
        if b['diag_trainable']!=a['k']*513 or b['diag_history'][-1][0]+1!=a['steps']:
            raise ValueError('diagonal budget')
        keys = sorted(b['trained']['docs'],key=int)
        def nmse(variant,draw):
            stats = b[variant]['docs']
            return sum(stats[j][2] for j in draw)/sum(stats[j][3] for j in draw)
        results = {}
        for v in ('trained','trained_diagonal','trained_no_sharing'):
            if sorted(b[v]['docs'],key=int)!=keys:
                raise ValueError('unpaired')
            results[v] = nmse(v,keys)
            if not math.isclose(results[v],b[v]['moe_nmse'],rel_tol=2e-5):
                raise ValueError(v)
        def delta(draw):
            return nmse('trained',draw)-nmse('trained_diagonal',draw)
        checks[f.stem] = dict(n=len(keys),**results,delta=delta(keys),ci95=interval(keys,delta))
    if not checks:
        raise ValueError('missing control')
    return checks


def windows(root):
    docs = json.loads((root/'ops_long_routes.json').read_bytes())['rows']
    if sorted(d['doc'] for d in docs)!=list(range(350000,350004)):
        raise ValueError('expected four dev books')
    for d in docs:
        if not 2048<d['tokens']<=8192:
            raise ValueError('length')
        bounds = [0,256,2048,d['tokens']]
        for w,lo,hi in zip(d['windows'],bounds[:-1],bounds[1:],strict=True):
            if (w['start'],w['stop'],w['slots'])!=(lo,hi,8*(hi-lo)):
                raise ValueError('window')
    result = {}
    for index in range(3):
        ws = {d['doc']:d['windows'][index] for d in docs}
        keys = sorted(ws)
        def nmse(name,draw):
            return sum(ws[i]['errors'][name] for i in draw)/sum(ws[i]['ref'] for i in draw)
        def delta(draw):
            return nmse('176',draw)-nmse('192',draw)
        result[ws[keys[0]]['start']] = dict(
            tokens=sum(w['stop']-w['start'] for w in ws.values()),
            nmse={k:nmse(k,keys) for k in ws[keys[0]]['errors']},
            delta=delta(keys),ci95=interval(keys,delta),
            wins192=sum(delta([i])>0 for i in keys))
    # Maintain book pairing between early and late positions.
    by_doc = {d['doc']:d['windows'] for d in docs}
    def gap(draw,index):
        windows = [by_doc[i][index] for i in draw]
        return (sum(w['errors']['176']-w['errors']['192'] for w in windows)
                /sum(w['ref'] for w in windows))
    def contrast(draw):
        return gap(draw,2)-gap(draw,0)
    result['late_minus_early'] = dict(delta=contrast(keys),ci95=interval(keys,contrast),
                                      by_book={i:contrast([i]) for i in keys})
    return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    print(json.dumps(dict(controls=controls(root),windows=windows(root)),indent=2))
