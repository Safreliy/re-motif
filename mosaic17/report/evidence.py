"""Read small, finished XVII records. Never open weights or raw corpora."""
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dev_ppl(dev):
    docs = dev['docs']
    if [d['doc_id'] for d in docs] != list(range(60)):
        raise ValueError('Unexpected dev document IDs')
    n = sum(d['tokens'] for d in docs)
    total = math.fsum(d['nll_sum'] for d in docs)
    if n != 321863 or n != dev['tokens'] or any(
            d['tokens'] <= 0 or not math.isfinite(d['nll_sum']) or d['nll_sum'] < 0 for d in docs):
        raise ValueError('Invalid dev documents')
    ppl = math.exp(total/n)
    if not math.isclose(total, dev['nll_sum'], rel_tol=1e-10) or not math.isclose(ppl, dev['ppl'], rel_tol=1e-10):
        raise ValueError('Inconsistent dev totals')
    return ppl


def completed(runs):
    files = None
    for path in sorted(runs.glob('*/result.json')):
        folder = path.parent
        args = read(folder/'args.json')
        result = read(path)
        if files is None:
            files = result['files']
        if files != result['files'] or any(args[k] != result[k] for k in ('seed','variant')):
            raise ValueError(f'Inconsistent metadata in {path}')
        if result['tokens'] != args['batch']*args['context']*result['step']:
            raise ValueError(f'Invalid training tokens in {path}')
        metrics = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
        last = metrics[-1]
        if last['step'] != result['step'] or not math.isclose(last['seconds'], result['seconds']):
            raise ValueError(f'Incomplete log in {folder}')
        if not math.isfinite(result['seconds']) or result['seconds'] <= 0:
            raise ValueError(f'Bad training time in {path}')
        if args.get('seconds') and result['budget_met'] != (result['seconds']>=args['seconds']):
            raise ValueError(f'Inconsistent time budget in {path}')
        yield dict(run=folder.name, variant=result['variant'], seed=result['seed'], lr=args['lr'],
                   steps=result['step'], requested=args['steps'], budget=args.get('seconds',0),
                   tokens=result['tokens'], params=result['params'], ppl=dev_ppl(result['dev']),
                   seconds=result['seconds'], wall=result.get('wall_seconds'), peak=last['peak_bytes']/2**30,
                   speed=result['tokens']/result['seconds'])


def frontier(rows):
    """Minimize time and PPL. Caller restricts to a single comparable cohort."""
    return sorted((a for a in rows if not any(
        b['seconds'] <= a['seconds'] and b['ppl'] <= a['ppl'] and
        (b['seconds'] < a['seconds'] or b['ppl'] < a['ppl']) for b in rows)),
        key=lambda a: a['seconds'])


def primary(runs, rows):
    """Recompute the original six runs independently of the ledger."""
    index = {r['run']:r for r in rows}
    if not all(k in index for i in range(1,4) for k in (f'n{i}a',f'm{i}')):
        return []
    pairs = []
    schedule = None
    for i in range(1,4):
        n,m = index[f'n{i}a'],index[f'm{i}']
        for r,v in [(n,'narrow'),(m,'bank:matrix_gate')]:
            folder = runs/r['run']
            args = read(folder/'args.json')
            if (r['variant'],r['seed'],r['steps'],r['requested'],r['lr'],bool(r['budget']),
                args['batch'],args['context']) != (v,170700+i,8192,8192,.00075,False,16,512):
                raise ValueError(f'Unexpected primary configuration in {folder}')
            log = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
            observed = [(x['step'],x['lr']) for x in log]
            if schedule is None:
                schedule = observed
            if schedule != observed or [x for x,_ in observed] != [1,*range(32,8193,32)]:
                raise ValueError(f'Unexpected logged schedule in {folder}')
        # Both matched budgets fall in this measured interval for all three seeds.
        left,right = 6144,7168
        times = {x['step']:x['seconds'] for x in log}
        lo,hi = (math.log(dev_ppl(read(folder/f'dev_{s}.json'))) for s in (left,right))
        def ratio(weight):
            if not 0 <= weight <= 1:
                raise ValueError('Refusing to extrapolate a dev curve')
            return math.exp(lo+weight*(hi-lo))/n['ppl']
        # XVII analysis.budget projection and attention counts per training target.
        pairs.append([n['seed'],n['ppl'],m['ppl'],m['ppl']/n['ppl'],
                      ratio((n['seconds']-times[left])/(times[right]-times[left])),
                      ratio((8192*478224384/591544320-left)/(right-left)),
                      m['seconds']/n['seconds']])
    return pairs


def interactions(rows, records):
    """Recompute each difference of log ratios from four comparable dev endpoints."""
    by_name = {r['run']:r for r in rows}
    for rec in records:
        names = rec['runs'].split('|')
        if len(set(names))!=4 or len(names)!=4 or not set(names)<=by_name.keys():
            raise ValueError(f'Invalid interaction quartet: {names}')
        quartet = [by_name[n] for n in names]
        if len({(r['seed'],r['lr'],r['steps'],r['requested'],r['tokens'],r['budget']) for r in quartet})!=1:
            raise ValueError(f'Mismatched budgets or seeds: {names}')
        a,b,c,d = [r['ppl'] for r in quartet]
        x,y = math.log(b/a),math.log(d/c)
        for key,v in [('base_delta',x),('bank_delta',y),('interaction',y-x),('ratio_of_ratios',math.exp(y-x))]:
            if not math.isclose(float(rec[key]),v,rel_tol=1e-10,abs_tol=1e-12):
                raise ValueError(f'Invalid {key} for {names}')
        mode = rec['mode']
        fixed = mode.startswith('clone_')
        if fixed != all(r['variant'].startswith('tying:') for r in quartet):
            raise ValueError(f'Invalid width classification: {names}')
        width = '576' if fixed else ('512 → 1024' if mode=='gate' else '1024 → 576')
        yield [quartet[0]['seed'],quartet[0]['steps'],width,mode,
               f'{x:+.5f}',f'{y:+.5f}',f'{y-x:+.5f}',f'{100*math.expm1(y-x):+.3f}%',
               ' → '.join(names[:2]),' → '.join(names[2:])]


def gate_curves(runs, rows):
    """Effects within each architecture, restricted to complete long quartets."""
    variants = ('narrow','bank:narrow_gate','bank:matrix','bank:matrix_gate')
    groups = {}
    for r in rows:
        if (r['variant'] not in variants or r['steps']!=8192 or r['requested']!=8192 or
                r['budget'] or r['tokens']!=67108864 or r['lr']!=.00075):
            continue
        group = groups.setdefault(r['seed'],{})
        if r['variant'] in group:
            raise ValueError(f"Ambiguous long control {r['run']}")
        group[r['variant']] = r
    for seed,group in sorted(groups.items()):
        if len(group)!=4:
            continue
        points = []
        for step in range(1024,8193,1024):
            n,ng,m,mg = [r['ppl'] if step==8192 else dev_ppl(read(runs/r['run']/f'dev_{step}.json'))
                         for r in (group[v] for v in variants)]
            points.append((step,100*(ng/n-1),100*(mg/m-1)))
        yield seed,points


def matrix_budget(runs, base, candidate):
    """Match the final narrow budget to measured points on the matching matrix curve."""
    flop = {'bank:matrix':591470592,'bank:matrix_gate':591544320,'modulation:b_tilecall':592060416}[candidate['variant']]
    folder = runs/candidate['run']
    times = {x['step']:x['seconds'] for x in
             map(json.loads,(folder/'metrics.jsonl').read_text().splitlines())}
    curve = [(s,times[s],math.log(dev_ppl(read(folder/f'dev_{s}.json'))))
             for s in range(1024,8192,1024)]
    curve.append((8192,candidate['seconds'],math.log(candidate['ppl'])))
    def estimate(axis,target):
        for a,b in zip(curve,curve[1:]):
            if a[axis]<=target<=b[axis] and a[axis]<b[axis]:
                frac = (target-a[axis])/(b[axis]-a[axis])
                return math.exp(a[2]+frac*(b[2]-a[2]))/base['ppl']
        raise ValueError('No bracket for matrix comparison')
    return (candidate['ppl']/base['ppl'], estimate(1,base['seconds']),
            estimate(0,8192*478224384/flop))


def paired_dev_interval(runs, base, candidate):
    """Document bootstrap conditional on one trained pair, as in core.check_time."""
    import numpy as np
    dev = [read(runs/name/'result.json')['dev'] for name in (base,candidate)]
    for d in dev:
        dev_ppl(d)
    lengths = [[x['tokens'] for x in d['docs']] for d in dev]
    if lengths[0]!=lengths[1]:
        raise ValueError('Unpaired dev document lengths')
    sums = np.array([[x['nll_sum'] for x in d['docs']] for d in dev])
    indices = np.random.Generator(np.random.PCG64(170717)).integers(60,size=(10000,60))
    totals = np.asarray(lengths[0])[indices].sum(axis=1)
    changes = np.expm1((sums[1]-sums[0])[indices].sum(axis=1)/totals)
    return np.percentile(changes*100,[2.5,97.5])


def process_times(runs, rows, records):
    events = runs/'worker.jsonl'
    if not events.exists():
        return {}
    started,elapsed = {},{}
    for event in map(json.loads,events.read_text(encoding='utf-8-sig').splitlines()):
        if isinstance(event.get('start'),dict):
            started[event['start']['id']] = event['t']
        run = event.get('end')
        if run in started and event.get('code')==0:
            if run in elapsed:
                raise ValueError(f'Duplicate completed process {run}')
            elapsed[run] = event['t']-started.pop(run)
    by_run = {r['run']:r for r in rows}
    for t in records:
        run = t['run']
        r = by_run[run]
        values = dict(train_seconds=r['seconds'],process_seconds=elapsed[run],
                      outside_train=elapsed[run]-r['seconds'])
        if r['wall'] is not None:
            values['wall_seconds'] = r['wall']
        if any(not math.isclose(float(t[k]),v,abs_tol=1e-8) for k,v in values.items()):
            raise ValueError(f'Invalid timer {run}')
    return elapsed
