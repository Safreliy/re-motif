"""Independent audit of Mosaic XIII logs. Uses only the Python standard library."""
import json
import math
import random
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_metric(row):
    n, total = row['n_tokens'], row['nll_sum']
    require(type(n) is int and n > 0 and number(total) and total >= 0, 'invalid totals')
    ppl = math.exp(total / n)
    require(number(row['ppl']) and math.isclose(ppl, row['ppl'], rel_tol=1e-9), 'PPL mismatch')
    return ppl


def documents(row):
    docs = {}
    for d in row['docs']:
        i, n, total = d['id'], d['n_tokens'], d['nll_sum']
        require(type(i) is int and i >= 0 and i not in docs, 'duplicate or invalid document')
        require(type(n) is int and n >= 0 and number(total) and total >= 0, 'invalid document')
        require(n or total == 0, 'loss without tokens')
        docs[i] = (n, total)
    require(sum(n for n, _ in docs.values()) == row['n_tokens'], 'token sum mismatch')
    require(math.isclose(math.fsum(t for _, t in docs.values()), row['nll_sum'],
                         rel_tol=1e-10), 'document loss mismatch')
    check_metric(row)
    return docs


def paired(candidate, baseline, repeats=2000):
    """Input dictionaries map seed to evaluation row for the same split and data hash."""
    require(candidate and candidate.keys() == baseline.keys(), 'unmatched seeds')
    require(repeats >= 40, 'too few bootstrap replicates')
    counts = None
    diffs = []
    for seed in sorted(candidate):
        a, b = documents(candidate[seed]), documents(baseline[seed])
        if counts is None:
            counts = {i: n for i, (n, _) in a.items()}
            ids = sorted(i for i, n in counts.items() if n)
        for docs in (a, b):
            require(counts == {i: n for i, (n, _) in docs.items()}, 'unmatched documents')
        diffs.append([a[i][1] - b[i][1] for i in ids])
    weights = [counts[i] for i in ids]
    mean_delta = list(map(statistics.fmean, zip(*diffs)))
    log_ratios = [math.fsum(d) / sum(weights) for d in diffs]
    rng = random.Random(13)
    samples = []
    for _ in range(repeats):
        draw = rng.choices(range(len(ids)), k=len(ids))
        samples.append(math.fsum(map(mean_delta.__getitem__, draw)) /
                       sum(map(weights.__getitem__, draw)))
    limits = statistics.quantiles(samples, n=40, method='inclusive')
    return dict(by_seed=dict(zip(sorted(candidate), map(math.exp, log_ratios))),
                ratio=math.exp(statistics.fmean(log_ratios)),
                sd_log=statistics.stdev(log_ratios) if len(diffs) > 1 else None,
                ci95=[math.exp(limits[0]), math.exp(limits[-1])],
                n_docs=len(ids), tokens=sum(weights))


def interpolate(curve, seconds):
    """Dev log PPL at a time. No extrapolation across missing endpoints."""
    previous = None
    result = None
    for point in curve:
        t = point['train_s']
        require(point['event'] == 'dev' and number(t) and t >= 0, 'invalid dev point')
        y = point['nll_sum'] / point['n_tokens']
        if seconds == t:
            result = y
        if previous:
            t0, y0 = previous
            require(t > t0, 'unordered curve')
            if t0 < seconds < t:
                result = y0 + (seconds - t0) * (y - y0) / (t - t0)
        previous = t, y
    return result


def timed_documents(curve, seconds):
    """Interpolate each document at the same fraction as aggregate NLL."""
    y = interpolate(curve, seconds)
    if y is None:
        return None
    j = next(i for i,r in enumerate(curve) if r['train_s'] >= seconds)
    end = curve[j]
    if end['train_s'] == seconds:
        return end
    start = curve[j-1]
    fraction = (seconds-start['train_s'])/(end['train_s']-start['train_s'])
    a, b = documents(start), documents(end)
    require(a.keys()==b.keys() and all(a[k][0]==b[k][0] for k in a), 'changed dev documents')
    docs = [dict(id=k,n_tokens=n,nll_sum=v+fraction*(b[k][1]-v)) for k,(n,v) in a.items()]
    return dict(event='dev', train_s=seconds, docs=docs, n_tokens=end['n_tokens'],
                nll_sum=y*end['n_tokens'], ppl=math.exp(y))


def load_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def estimate(cfg):
    m = cfg['model']
    d, layers, vocab = m.get('d', 256), m.get('layers', 6), m.get('vocab', 4096)
    h, ports, k = m.get('hidden', 768), m.get('ports', 4), m.get('blocks', 8)
    t = cfg.get('seq', m.get('seq', 256))
    kind = m['kind']
    total_width = layers*h if kind in ('independent', 'dense') else k*h//ports
    ffn = 3*d*total_width + (layers*k if kind=='learned' else 0)
    params = vocab*d + 4*layers*d*d + (2*layers+1)*d + ffn
    graph = 0 if kind in ('dense', 'tied') else 8*layers*ports
    if kind == 'learned':
        graph += 8*layers*(2*k+1)  # visits, previous, changes
    flops = 2*(vocab*d + layers*d*(4*d + 3*h + t+1))
    return dict(params=params, ffn_params=ffn, bytes=params*4+graph, flops_per_token=flops)


def evaluate_split(row, meta, limit=0):
    docs = documents(row)
    split = meta['splits'][row['event']]
    require(sorted(docs) == list(range(min(limit or split['docs'], split['docs']))),
            'missing documents')
    if not limit or limit >= split['docs']:
        require(row['n_tokens'] == split['tokens'] - split['docs'], 'missing validation tokens')


def check_learning_rate(cfg, row):
    steps, step = cfg['steps'], row['step']
    warm = cfg.get('warmup', max(1, steps//20))
    if step <= warm:
        scale = step/warm
    else:
        phase = (step-warm)/(steps-warm)
        scale = .1 + .9*math.cos(math.pi*phase/2)**2
    require(math.isclose(row['lr'], cfg['lr']*scale, rel_tol=1e-12),
            f'learning rate mismatch at step {step}')


def audit_run(folder, meta, digest, *, read_test=True):
    rows = load_jsonl(folder/'metrics.jsonl')
    first = rows[0]
    require(first['event'] == 'start' and first['data_sha256'] == digest, 'wrong data or start')
    cfg = first['config']
    budget = estimate(cfg)
    for key, value in budget.items():
        require(first['budget'][key] == value, f'invalid {key}')
    require(first['params'] == budget['params'] and first['model_bytes'] == budget['bytes'],
            'state size mismatch')
    batch_tokens = cfg['batch'] * cfg.get('seq', cfg['model'].get('seq', 256))
    step = 0
    elapsed = 0.
    curve, train = [], []
    require(len(set((r['event'],r['step']) for r in rows))==len(rows),'duplicate event')
    for row in rows:
        event, s, t = row['event'], row['step'], row['train_s']
        require(row['tokens'] == s*batch_tokens and 0 <= s <= cfg['steps'], 'step/token mismatch')
        if event == 'train':
            check_metric(row)
            check_learning_rate(cfg, row)
            require(s > step and t > elapsed and row['n_tokens'] == (s-step)*batch_tokens,
                    'missing training segment')
            require(math.isclose(row['tokens_s'], row['n_tokens']/(t-elapsed), rel_tol=1e-7),
                    'speed mismatch')
            step, elapsed = s, t
            train.append(row)
        else:
            require(step == s and t == elapsed, 'event timing mismatch')
            if event == 'dev':
                evaluate_split(row, meta, cfg.get('dev_docs', 0))
                curve.append(row)
            if event == 'resume':
                require(row['data_sha256'] == digest and row['config'] == cfg, 'resume mismatch')
    if rows[-1]['event'] != 'end':
        return None
    every = cfg.get('eval_every', cfg['steps'])
    require(step == cfg['steps'] and [x['step'] for x in curve] ==
            list(range(every, step, every)) + [step], 'incomplete run')
    test = None
    if read_test and (folder/'test.jsonl').is_file():
        test, = load_jsonl(folder/'test.jsonl')
        require(test['event'] == 'test' and test['step'] == step and
                test['tokens'] == step*batch_tokens and test['train_s'] == elapsed,
                'wrong test endpoint')
        evaluate_split(test, meta)
    tokens = step*batch_tokens
    return dict(name=folder.name, config=cfg, budget=budget, rows=rows, curve=curve, test=test,
                ppl=check_metric(curve[-1]), seconds=elapsed, speed=tokens/elapsed, tokens=tokens,
                goal=next((r['train_s'] for r in curve if check_metric(r) <= 200), None),
                peak=max(r['peak_alloc'] for r in train),
                reserved=max(r['peak_reserved'] for r in train))


def collect(root, *, read_test=True):
    import hashlib
    data = (root/'data/data.json').read_bytes()
    meta = json.loads(data)
    digest = hashlib.sha256(data).hexdigest()
    runs = {}
    for path in sorted((root/'runs').glob('*/metrics.jsonl')):
        try:
            runs[path.parent.name] = audit_run(path.parent, meta, digest, read_test=read_test)
        except (ValueError, KeyError, IndexError) as e:
            raise ValueError(f'{path}: {e}') from e
    return runs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, nargs='?', default=Path(__file__).with_name('raw'))
    for name, run in collect(parser.parse_args().raw).items():
        if run:
            print(name, f"{run['seconds']:.4f} s {run['speed']:.0f} tok/s dev {run['ppl']:.5f}")
        else:
            print(name, 'incomplete')


VARIANTS = ('dense','narrow','tied','independent','shared','evo','evo_random','hier','flat')
SEEDS = (17, 29, 43)


def main_series(runs):
    groups = {name:{} for name in VARIANTS}
    for name in VARIANTS:
        for seed in SEEDS:
            r = runs.get(f'{name}_{seed}')
            if not r:
                continue
            c = r['config']
            m = c['model']
            kind = {'narrow':'dense', 'evo':'shared','evo_random':'shared'}.get(name, name)
            require(c['seed'] == seed and c['steps'] == 4096 and c['batch'] == 32
                    and c['lr'] == .003 and c['eval_every'] == 512 and not c.get('dev_docs')
                    and r['tokens'] == 33554432, f'non-primary settings: {r["name"]}')
            require(m['kind'] == kind and m.get('hidden',768) == (256 if name == 'narrow' else 768)
                    and m.get('d',256) == 256 and m.get('layers',6) == 6 and m.get('ports',4)==4
                    and m.get('heads',4)==4 and m.get('vocab',4096)==4096
                    and (name=='independent' or m.get('blocks',8)==8), 'model mismatch')
            require(not m.get('stage_skip') and m.get('stage_scale','native')=='native'
                    and m.get('motif_routes') is None and m.get('seq',256)==256,
                    'exploratory model in primary series')
            if name=='shared':
                routes = [[(4*i+j+i//2)%8 for j in range(4)] for i in range(6)]
                require(r['rows'][0]['routes']==routes==r['rows'][-1]['routes'],
                        'unexpected primary shared map')
            if name.startswith('evo'):
                require(not c['evolution'].get('adaptive'), 'adaptive B in primary series')
                require(c['evolution']['random'] == (name=='evo_random'), 'wrong B control')
            else:
                require(not c.get('evolution'), 'unexpected B')
            groups[name][seed] = r
    return groups


def compare(left, right, split='dev'):
    seeds = sorted(left.keys() & right.keys())
    if split == 'test':
        seeds = [s for s in seeds if left[s]['test'] and right[s]['test']]
    if not seeds:
        return None
    def rows(group):
        return {s: group[s]['test'] if split=='test' else group[s]['curve'][-1] for s in seeds}
    for s in seeds:
        require(left[s]['tokens']==right[s]['tokens'], 'different training tokens')
    result = paired(rows(left), rows(right))
    result['speed_ratio'] = math.exp(statistics.fmean(
        math.log(left[s]['speed']/right[s]['speed']) for s in seeds))
    if split=='dev':
        first, second = {}, {}
        for s in seeds:
            t = min(left[s]['seconds'], right[s]['seconds'])
            first[s], second[s] = (timed_documents(g[s]['curve'], t) for g in (left,right))
        if all(first.values()) and all(second.values()):
            result['timed'] = paired(first,second)
            result['time_ratio'] = result['timed']['ratio']
    return result


def evolution_history(run):
    """Reconstruct active lineages from slot changes independently of lineage.py."""
    rows = run['rows']
    current = sum(rows[0]['routes'], [])
    names = {i: f'{i}₀' for i in set(current)}
    history = []
    for row in rows:
        if row['event'] != 'evolution':
            continue
        event, = row['events']
        op = event['op']
        a, b = event['src'], event['dst']
        step = row['step']
        require(current == event['before'] and step == event['step'], 'bad prior graph')
        moved = sorted(event['moved'])
        require(moved and len(moved)==len(set(moved)) and
                all(0 <= i < len(current) and current[i] == a for i in moved), 'invalid moved sites')
        require((b in names) == (op != 'split') and a != b, 'invalid destination')
        previous = names[a]
        target = names.get(b)
        if op != 'split':
            del names[a]
        if op != 'prune':
            names[b] = f'{b}@{step}'
        for idx in moved:
            current[idx] = b
        require(set(current)==set(names) and event['active']==len(names)
                and current==event['after']==sum(row['routes'], []), 'incorrect child graph')
        med = statistics.median(event['cosines']) if op == 'split' else None
        history.append(dict(step=step, op=op, source=previous, target=target, result=names[b],
                            moved=moved, median=med, active=len(names)))
    require([e['op'] for e in history] == ['split','split','merge','split','prune','split'],
            'unexpected primary schedule')
    require(current==sum(rows[-1]['routes'], []), 'final graph mismatch')
    return history


def repeated_addresses(run):
    events = evolution_history(run)
    steps = [0]+[e['step'] for e in events]+[run['config']['steps']]
    schedule = {4096:[0,409,819,1228,1638,2048,2457,4096],
                8192:[0,819,1638,2457,3276,4096,4915,8192]}
    require(steps==schedule.get(steps[-1]), 'unexpected duplicate schedule')
    states = [run['rows'][0]]+[r for r in run['rows'] if r['event']=='evolution']
    unique = []
    for state,k in zip(states,(6,7,8,7,8,7,8)):
        routes = state['routes']
        require(len(routes)==6 and all(len(row)==4 for row in routes)
                and len(set(sum(routes,[])))==k,'invalid block count')
        unique.append(tuple(len(set(row)) for row in routes))
    counts = [24-sum(v) for v in unique]
    weighted = sum((b-a)*n for a,b,n in zip(steps,steps[1:],counts))
    return weighted, counts[1:], unique[1:]


def check_ranks(row):
    ranks = row['ranks']
    require(len(ranks) == 512 and all(type(r) is int and 1 <= r <= 512 for r in ranks),
            'invalid retrieval ranks')
    values = dict(r1=ranks.count(1)/512, r10=sum(r <= 10 for r in ranks)/512,
                  mrr=math.fsum(1/r for r in ranks)/512)
    for key, value in values.items():
        require(math.isclose(value, row[key], abs_tol=1e-12), f'invalid {key}')
    return values


RETRIEVAL_KEYS = {(k,s) for k in ('dense','narrow','tied','shared') for s in SEEDS}


def retrieval_logs(root):
    import hashlib
    result = {}
    for path in sorted((root/'retrieval').glob('*.jsonl')):
        rows = load_jsonl(path)
        if not rows:
            continue
        first = rows[0]
        manifest = first['manifest']
        require(manifest['source'] == hashlib.sha256((root/'data/data.json').read_bytes()).hexdigest()
                and manifest['sha256'] == '0068c19f7562c69b43b142becb8be39b6e8b6c1215f0e8b1deb8f3a9f77324c1'
                and manifest['audit']['overlap'] == 0 and manifest['train'] == 5851
                and manifest['dev'] == manifest['test'] == 512, 'retrieval data mismatch')
        kind, seed = first['kind'], first['seed']
        model = first['model']
        require((kind,seed) in RETRIEVAL_KEYS
                and model['vocab']==4096 and model['d']==256 and model['layers']==6
                and model['heads']==model['ports']==4 and model['blocks']==8
                and model['kind'] == ('dense' if kind == 'narrow' else kind)
                and model['seed'] == seed and model['seq'] == 64
                and model['hidden'] == (256 if kind == 'narrow' else 768)
                and first['params'] == estimate(first)['params']
                and first['batch'] == 128 and first['epochs'] == 8, 'retrieval config')
        events = ['start','init_dev'] + ['dev']*8 + ['test']
        require([r['event'] for r in rows] == events[:len(rows)], 'retrieval event order')
        elapsed = 0
        for i, row in enumerate(rows):
            epoch = min(8,max(0,i-1))
            require(row['kind'] == kind and row['seed'] == seed and row['step'] == epoch*45,
                    'retrieval step')
            if row['event'] == 'dev':
                require(row['epoch'] == epoch and row['tokens'] == row['step']*128*128
                        and row['train_s'] > elapsed and math.isfinite(row['loss'])
                        and math.isclose(row['tokens_s'],row['tokens']/row['train_s']), 'retrieval timing')
                elapsed = row['train_s']
            require(row['train_s'] == elapsed, 'retrieval clock')
            if i:
                check_ranks(row)
        if len(rows) == len(events):
            require((kind,seed) not in result, 'duplicate retrieval run')
            result[kind,seed] = dict(rows[-1], params=first['params'])
    return result


# Original matrix.json at f7e3c26, LF and CRLF respectively.
MATRIX_HASHES = (
    '0d620ac958823a4a4af72ec0b6c1a70140f057b03350eea6253111e277e080e5',
    'ad031287033f3ea8dfdaf878d009b95ea8f645bd361dcd38cc2ac4cb9bd72e77',
)


def verify_retained(record, check, locked):
    """Compare archived metadata without accessing the training host."""
    from datetime import datetime
    from pathlib import PureWindowsPath
    stamp = datetime.fromisoformat(check['utc'])
    expected = PureWindowsPath('D:/MosaicXIII/runs') / record['name'] / 'last.pt'
    require(stamp.tzinfo is not None and stamp.timestamp()>=locked
            and check['name']==record['name'] and check['sha256']==record['sha256']
            and check['bytes']==record['bytes'] and PureWindowsPath(check['path'])==expected
            and PureWindowsPath(record['path'])==expected.relative_to('D:/MosaicXIII'),
            'retained checkpoint mismatch')


def check_selection(root, runs):
    """Verify exported metadata only. Checkpoint bytes stay on the training host."""
    folder = root/'runs'
    lock = folder/'selection.json'
    names = {f'{k}_{s}' for k in VARIANTS for s in SEEDS}
    if not lock.exists():
        require(not any(r and r['test'] for k,r in runs.items() if k in names),
                'test without selection')
        return None
    selection = json.loads(lock.read_bytes())
    jobs = selection['jobs']
    require(set(jobs)==names and selection['plan_sha256'] in MATRIX_HASHES, 'wrong plan')
    import hashlib
    configs = {k:v['config'] for k,v in jobs.items()}
    require(hashlib.sha256(json.dumps(configs,sort_keys=True).encode()).hexdigest()
            == '2a56fe8d7bdf25df9a013ce724d8d698494850301ae9a98ce80f501dce748b45',
            'changed frozen configuration')
    when = selection['locked_epoch']
    scores, hashes = {}, set()
    tested = exact = 0
    for key, job in jobs.items():
        r = runs[key]
        record = json.loads((folder/key/'reload.json').read_bytes())
        dev = r['curve'][-1]
        sha = record['sha256']
        require(record['name']==key and len(sha)==64 and len(bytes.fromhex(sha))==32
                and sha==job['sha256'] and sha not in hashes and record['bytes']>0,
                'checkpoint identity')
        hashes.add(sha)
        require(job['config']==r['config'] and record['n_tokens']==dev['n_tokens']
                and record['before']==dev['nll_sum'], 'reload input')
        delta = (record['after']-record['before'])/dev['n_tokens']
        score = math.exp(record['after']/dev['n_tokens'])
        require(abs(delta)<=1e-6 and math.isclose(delta,record['delta_per_token'],abs_tol=1e-14)
                and math.isclose(score,record['dev_ppl'],rel_tol=1e-9)
                and job['dev_ppl']==record['dev_ppl'], 'reload metric')
        # A repeat verification can refresh reload.json after locking.
        require(r['rows'][-1]['utc_epoch'] <= when, 'late training')
        if r['test']:
            require(when <= r['test']['utc_epoch'], 'test before selection')
            tested += 1
        exact += int(record['equal_docs'])
        scores[key] = score
    means = {k:statistics.geometric_mean(scores[f'{k}_{s}'] for s in SEEDS) for k in VARIANTS}
    require(min(scores,key=scores.get)==selection['best_checkpoint']
            and min(means,key=means.get)==selection['best_family']
            and all(math.isclose(x,selection['geometric_dev_ppl'][k],rel_tol=1e-10)
                    for k,x in means.items()), 'incorrect dev selection')
    best = selection['best_checkpoint']
    retained = None
    certificate = root/'checkpoint_check.json'
    if certificate.is_file():
        retained = json.loads(certificate.read_bytes())
        verify_retained(json.loads((folder/best/'reload.json').read_bytes()),retained,when)
    return dict(best=best, family=selection['best_family'],best_ppl=scores[best],
                family_ppl=min(means.values()),retained=retained,exact=exact,tested=tested)


def dev_subset(row, first_id):
    """Keep held-out IDs by identity, independent of serialization order."""
    require(set(documents(row)) == set(range(60)), 'unexpected motif dev set')
    kept = [d for d in row['docs'] if d['id'] >= first_id]
    n = sum(d['n_tokens'] for d in kept)
    loss = math.fsum(d['nll_sum'] for d in kept)
    require(n > 0, 'empty dev subset')
    return dict(docs=kept, n_tokens=n, nll_sum=loss, ppl=math.exp(loss/n))


def motif_pairs(runs):
    seeds = (61,73,89)
    cohort = {'hier':{}, 'flat':{}}
    for run in runs.values():
        if not run:
            continue
        cfg = run['config']
        m = cfg['model']
        kind, seed = m['kind'],cfg['seed']
        expected_name = f'auto_{seed}' if kind=='hier' else f'flat_{seed}'
        if kind not in cohort or seed not in seeds or run['name']!=expected_name:
            continue
        if kind=='hier':
            require(m.get('motif_routes')==AUTO_ROUTES,'wrong selected motif')
        require(seed not in cohort[kind] and not run['test'] and not m.get('stage_skip')
                and m.get('stage_scale','native')=='native' and cfg['lr']==.003
                and cfg['steps']==4096 and cfg['batch']==32 and run['tokens']==33554432,
                'unexpected motif run')
        cohort[kind][seed] = run
        expected = AUTO_ROUTES if kind=='hier' else runs['flat_17']['rows'][0]['routes']
        require(run['rows'][0]['routes']==run['rows'][-1]['routes']==expected
                and run['budget']==runs['flat_17']['budget'], 'motif graph or budget changed')
        require(dev_subset(run['curve'][-1],8)['n_tokens']==282176,'unexpected motif evaluation budget')
    if any(len(group)!=3 for group in cohort.values()):
        return {}
    return {start:paired(*({s:dev_subset(group[s]['curve'][-1],start) for s in seeds}
                            for group in cohort.values())) for start in (8,0)}


def layer_routes(row):
    # Older whole-FFN logs represented the one address per layer as a scalar.
    return [[v] if isinstance(v,int) else v for v in row['routes']]


def scale_routes(base):
    if base in ('dense','narrow','tied'):
        return [[layer % (4 if base=='tied' else 8)] for layer in range(8)]
    require(base in ('shared','independent'),'unknown scale control')
    # The second 16-slot cycle starts one block farther round the bank.
    slots = list(range(32)) if base=='independent' else list(range(16))+list(range(1,16))+[0]
    return [slots[i:i+4] for i in range(0,32,4)]


def extra_group(runs, name):
    result = {}
    for seed in SEEDS:
        run = runs.get(f'{name}_{seed}')
        if not run:
            continue
        c = run['config']
        m = c['model']
        if name.startswith('lowlr_'):
            control = runs[f"{name[6:]}_{seed}"]
            require(c==dict(control['config'],lr=.0015,save=False)
                    and run['test'] is None and run['tokens']==control['tokens']
                    and run['budget']==control['budget']
                    and layer_routes(run['rows'][0])==layer_routes(control['rows'][0])==layer_routes(run['rows'][-1])
                    and run['rows'][0]['data_sha256']==control['rows'][0]['data_sha256'],
                    'invalid half-rate control '+name)
            result[seed] = run
            continue
        large = name.startswith('large_')
        steps = 8192 if name.startswith('long_') else 4096
        base = name.removeprefix('long_').removeprefix('large_')
        if large or name.startswith('long_'):
            source = runs[f'{base}_{seed}']
            expected = dict(source['config'],steps=steps,eval_every=steps//8,save=False)
            if large:
                expected['model'] = dict(expected['model'],d=384,layers=8,heads=6,
                                         hidden=576 if base=='narrow' else 1152,blocks=16,ports=4)
            first, original = run['rows'][0], source['rows'][0]
            if base in ('evo','evo_random') and not large:
                require(c==expected and c['evolution']==dict(random=base=='evo_random')
                        and run['test'] is None and run['tokens']==67108864
                        and run['budget']==source['budget']
                        and first['data_sha256']==original['data_sha256']
                        and first['routes']==original['routes'], 'changed long B control')
                repeated_addresses(run)
                result[seed] = run
                continue
            routes = scale_routes(base) if large else layer_routes(original)
            require(c==expected and run['test'] is None
                    and first['data_sha256']==original['data_sha256']
                    and layer_routes(first)==routes==layer_routes(run['rows'][-1]),
                    'changed scale or duration control '+name)
        kind = {'narrow':'dense','k6':'shared','ad':'shared','hier_scale':'hier',
                'hier_both':'hier','flat_both':'flat','hier_skip':'hier','flat_scale':'flat','flat_skip':'flat'}.get(base,base)
        require(c['seed']==seed and c['steps']==steps and c['batch']==32 and c['lr']==.003
                and c['eval_every']==steps//8 and not c.get('dev_docs')
                and run['tokens']==steps*8192 and m['kind']==kind, 'unexpected protocol '+name)
        require(m.get('d',256)==(384 if large else 256)
                and m.get('layers',6)==(8 if large else 6) and m.get('heads',4)==(6 if large else 4)
                and m.get('hidden',768)==((576 if large else 256) if base=='narrow' else (1152 if large else 768))
                and m.get('blocks',8)==(16 if large else 6 if base=='k6' else 8)
                and m.get('stage_scale','native')==('dense' if base.endswith(('_scale','_both')) else 'native')
                and m.get('stage_skip',False)==base.endswith(('_skip','_both')) and not m.get('motif_routes')
                and c.get('evolution',{}).get('adaptive',False)==(base=='ad'),
                'unexpected model '+name)
        result[seed] = run
    return result


def stage_interaction(groups,kind):
    """Interaction in nats per token, matched within seed and architecture."""
    result = {}
    for seed,both in groups[kind+'_both'].items():
        cells = [both] + [groups[kind+suffix][seed] for suffix in ('','_scale','_skip')]
        losses = []
        for run in cells:
            first,last = run['rows'][0],run['rows'][-1]
            require(first['routes']==last['routes']==both['rows'][0]['routes']
                    and first['data_sha256']==both['rows'][0]['data_sha256']
                    and run['budget']==both['budget'] and run['tokens']==33554432,
                    'different factorial control')
            docs = documents(run['curve'][-1])
            counts = {i:v[0] for i,v in docs.items()}
            if not losses:
                reference = counts
            require(counts==reference and set(counts)==set(range(60)), 'different factorial documents')
            losses.append(math.fsum(v[1] for v in docs.values())/sum(counts.values()))
        result[seed] = math.fsum(losses[:2]+[-v for v in losses[2:]])
    return result


def interrupted_training(root, runs):
    run = runs.get('narrow_43')
    if not run or not any(r['event']=='resume' for r in run['rows']):
        return None
    rows = run['rows']
    pos, = [i for i,r in enumerate(rows) if r['event']=='resume']
    checkpoint = rows[pos]
    require(checkpoint['step']==512 and rows[pos-1]['event']=='dev'
            and rows[pos-1]['step']==512, 'resume off checkpoint')
    for step in (640,768):
        hits = [i for i,r in enumerate(rows) if r['event']=='train' and r['step']==step]
        require(len(hits)==1 and hits[0]>pos, 'wrong replay count')
    source = root/'interrupt_narrow43.jsonl'
    if not source.exists():
        return 'pending'
    original = load_jsonl(source)
    require(original[:pos]==rows[:pos], 'pre-interruption prefix changed')
    discarded = original[pos:]
    require([(r['event'],r['step']) for r in discarded]==[('train',640),('train',768)],
            'unexpected discarded records')
    seconds = discarded[-1]['train_s']-checkpoint['train_s']
    require(seconds>0 and math.isclose(seconds,math.fsum(r['n_tokens']/r['tokens_s'] for r in discarded)),
            'discarded time mismatch')
    return seconds, checkpoint['utc_epoch']-discarded[-1]['utc_epoch']


def bench_seed(rows,seed,*,batch=1,rounds=10,repeat=8,warmup=2):
    """Validate one interleaved export. Return medians only for complete rounds."""
    require(batch in (1,16,64) and seed in SEEDS, 'unknown benchmark configuration')
    base = ['dense','shared','narrow','tied','independent','evo','evo_random','hier','flat']
    shift = 3*SEEDS.index(seed)
    names = [f'{v}_{seed}' for v in base[shift:]+base[:shift]]
    seen = {}
    require(len(rows)<=9*rounds, 'too many benchmark measurements')
    for i,row in enumerate(rows):
        rnd,pos = divmod(i,9)
        name = row['run']
        require(name in names and row['position']==pos and row['round']==rnd, 'bench position')
        require(name==names[8-pos if rnd%2 else pos], 'bench order')
        require((row['batch'],row['prompt'],row['decode'],row['repeat'],row['warmup'])==(batch,128,32,repeat,warmup)
                and row['device']=='cuda' and row['dtype']=='torch.bfloat16'
                and row['kv_bytes']==batch*6*2*256*256*2 and 0<=row['kv_relative_error']<.05,
                'bench protocol')
        for phase,tokens in (('prefill',128),('decode',32)):
            t = row[phase+'_s']
            require(number(t) and t>0 and math.isclose(row[phase+'_tokens_s'],batch*tokens/t),
                    'bench speed mismatch')
        seen.setdefault(name,[]).append(row)
    if len(rows)!=9*rounds:
        return {}
    return {name.rsplit('_',1)[0]:dict(
        prefill=batch*128/statistics.median(r['prefill_s'] for r in series),
        decode=batch*32/statistics.median(r['decode_s'] for r in series),
        step_ms=1000*statistics.median(r['decode_s'] for r in series)/32,
        error=max(r['kv_relative_error'] for r in series)) for name,series in seen.items()}


REPEAT_SEEDS = (61,73,89)
AUTO_ROUTES = [[4,1,2,7],[0,5,6,7],[0,5,6,7],[4,5,2,3],[4,1,6,3],[0,1,2,3]]


def repeat_series(runs):
    groups = {k:{} for k in (*VARIANTS,'auto')}
    for kind in groups:
        for s in REPEAT_SEEDS:
            name = f'{kind}_{s}'
            run = runs.get(name)
            if not run:
                continue
            base = 'hier' if kind=='auto' else kind
            source = runs[f'{base}_17']
            expected = dict(source['config'],seed=s,save=False)
            if kind=='auto':
                expected['model'] = dict(expected['model'],motif_routes=AUTO_ROUTES)
            require(run['config']==expected and run['test'] is None
                    and run['budget']==source['budget'] and run['tokens']==source['tokens']
                    and run['rows'][0]['data_sha256']==source['rows'][0]['data_sha256'],
                    'repeat differs from registered plan: '+name)
            groups[kind][s] = run
    return groups


def width_groups(runs):
    """Port granularity at fixed capacity, then a distinct 12-block capacity control."""
    specs = {f'ports{p}':('shared',dict(ports=p,blocks=2*p)) for p in (2,8,16)}
    specs.update(balanced16=('shared',dict(kind='random_unique',ports=16,blocks=32)),shared12=('shared',dict(blocks=12)), tied12=('tied',dict(blocks=12)),
                 narrow384=('narrow',dict(hidden=384)))
    groups = {name:{} for name in specs}
    for name,(base,patch) in specs.items():
        for seed in SEEDS:
            run = runs.get(f'{name}_{seed}')
            if not run:
                continue
            source = runs[f'{base}_{seed}']
            model = dict(source['config']['model'],**patch)
            expected = dict(source['config'],model=model,save=False)
            require(run['config']==expected and not run['test'] and run['budget']==estimate(expected)
                    and run['tokens']==source['tokens'], 'width study mismatch '+name)
            routes = layer_routes(run['rows'][0])
            require(routes==layer_routes(run['rows'][-1]),'changed static routes')
            if name!='balanced16':
                if base=='shared':
                    ports,blocks = model.get('ports',4),model['blocks']
                    slots = [(i+i//blocks)%blocks for i in range(6*ports)]
                    expected_routes = [slots[i:i+ports] for i in range(0,len(slots),ports)]
                else:
                    expected_routes = [[i%3 if base=='tied' else i] for i in range(6)]
                require(routes==expected_routes,'wrong width map '+name)
            if name.startswith('ports') or name=='balanced16':
                port_structure(routes,model['ports'])
                require(run['budget']['params']==source['budget']['params'] and
                        run['budget']['flops_per_token']==source['budget']['flops_per_token'],
                        'changed width budget')
            groups[name][seed] = run
    return groups


def adaptive_events(run):
    rows = run['rows']
    routes = sum(rows[0]['routes'],[])
    observed = []
    require(len(set(routes))==6, 'unexpected initial adaptive bank')
    schedule = ('split','split','merge','split','prune','split')
    for row in rows:
        if row['event']!='evolution':
            continue
        event, = row['events']
        op = event['op']
        index = len(observed)
        require(index<6 and event['step']==row['step']==4096*(index+1)//10
                and op in (schedule[index],'skip') and event['before']==routes,
                'adaptive schedule')
        nxt = sum(row['routes'],[])
        require(nxt==event['after'] and len(nxt)==24 and event['active']==len(set(nxt))
                and set(nxt)<=set(range(8)) and all(len(set(r))==4 for r in row['routes']),
                'adaptive route')
        if op=='skip':
            require(routes==nxt,'skipped adaptive edit changed routes')
        else:
            moved = [j for j,(a,b) in enumerate(zip(routes,nxt)) if a!=b]
            require(moved and moved==sorted(event['moved'])
                    and all(routes[j]==event['src'] and nxt[j]==event['dst'] for j in moved)
                    and len(set(nxt))-len(set(routes))==(1 if op=='split' else -1),
                    'adaptive edit mismatch')
        observed.append(op)
        routes = nxt
    require(len(observed)==6 and routes==sum(rows[-1]['routes'],[]),'adaptive final state')
    return observed,len(set(routes))


def adaptive_comparisons(runs):
    adaptive = extra_group(runs,'ad')
    fixed, replay, details = {}, {}, []
    for seed,run in adaptive.items():
        ops,k = adaptive_events(run)
        mask = [op!='skip' for op in ops]
        target = {6:'k6',8:'shared'}.get(k,'ad_fixed')
        other = runs.get(f'{target}_{seed}')
        if other:
            c = other['config']
            require(not c.get('evolution') and c['model']==dict(run['config']['model'],blocks=k)
                    and all(c[key]==run['config'][key] for key in ('lr','batch','steps','seed','eval_every'))
                    and other['tokens']==run['tokens'] and not c['dev_docs'],'wrong fixed control')
            fixed[seed] = other
        random_run = runs.get(f'ad_replay_{seed}')
        if random_run:
            expected = dict(run['config'],evolution=dict(adaptive=True,random=True,replay=mask))
            require(any(mask) and random_run['config']==expected and adaptive_events(random_run)==(ops,k)
                    and random_run['budget']==run['budget'],'unmatched adaptive replay')
            replay[seed] = random_run
        details.append([seed,ops.count('split'),ops.count('merge'),ops.count('prune'),ops.count('skip'),
                        k,target, 'да' if seed in replay else '—'])
    return details,compare(adaptive,fixed),compare(adaptive,replay)


def skip_checks(runs):
    checks = []
    for seeds in (SEEDS,REPEAT_SEEDS):
        groups = {name:{s:runs[f'{name}_{s}'] for s in seeds if runs.get(f'{name}_{s}')}
                  for name in ('hier','flat','shared','hier_skip','flat_skip')}
        if not all(len(g)==3 for g in groups.values()):
            break
        for kind in ('hier','flat'):
            for s in seeds:
                original = groups[kind][s]
                skip = groups[kind+'_skip'][s]
                c = original['config']
                expected = dict(c,model=dict(c['model'],stage_skip=True),save=False)
                require(skip['config']==expected and skip['budget']==original['budget']
                        and skip['rows'][0]['routes']==original['rows'][0]['routes']
                        and not skip['test'],'unexpected skip control')
        checks.append({(a,b):compare(groups[a],groups[b]) for a,b in (
            ('hier_skip','hier'),('flat_skip','flat'),('hier_skip','flat_skip'),('hier_skip','shared'))})
    return checks


def query_bootstrap(logs,control):
    """Exploratory paired Recall@1 difference in percentage points, conditional on pool."""
    diffs = [sum((logs['shared',s]['ranks'][i]==1)-(logs[control,s]['ranks'][i]==1)
                 for s in SEEDS) for i in range(512)]
    rng = random.Random(13)
    scale = 100/(512*len(SEEDS))
    samples = [scale*sum(rng.choices(diffs,k=512)) for _ in range(2000)]
    q = statistics.quantiles(samples,n=40,method='inclusive')
    return scale*sum(diffs),q[0],q[-1]


def port_structure(routes,ports):
    """Integer row reduction of a six-layer incidence matrix."""
    from collections import Counter
    k = 2*ports
    require(len(routes)==6 and all(len(row)==len(set(row))==ports for row in routes)
            and Counter(sum(routes,[]))=={j:3 for j in range(k)},'unbalanced bank')
    rows = [[int(j in row) for j in range(k)] for row in routes]
    triples = Counter(zip(*rows))
    rank = 0
    for j in range(k):
        pivot = next((i for i in range(rank,6) if rows[i][j]),None)
        if pivot is None:
            continue
        rows[rank],rows[pivot] = rows[pivot],rows[rank]
        for i in range(rank+1,6):
            rows[i] = [rows[rank][j]*a-rows[i][j]*b for a,b in zip(rows[i],rows[rank])]
        rank += 1
    return len(triples),rank,max(triples.values())

ALT_ROUTES = [[4,1,2,7],[0,5,2,3],[0,5,2,3],[4,5,6,7],[4,1,6,3],[0,1,6,7]]
OPERATION_SEEDS = {17:170010,29:290003,43:430005,61:610043,73:730004,89:890020}


def reserve_pairs(runs):
    matched, directed = {}, {}
    motifs = {k:{} for k in ('auto','flat','alt')}
    for seed,op in OPERATION_SEEDS.items():
        for name in ('alt','evo_matched'):
            run = runs.get(f'{name}_{seed}')
            if not run:
                continue
            base = runs[f'auto_{seed}' if name=='alt' else f'evo_random_{seed}']
            expected = dict(base['config'],save=False)
            if name=='alt':
                expected['model'] = dict(expected['model'],motif_routes=ALT_ROUTES)
                require(run['rows'][0]['routes']==run['rows'][-1]['routes']==ALT_ROUTES,'alternate map')
                for key in motifs:
                    motifs[key][seed] = runs[f'{key}_{seed}']
            else:
                expected['evolution'] = dict(random=True,operation_seed=op)
                directed[seed] = runs[f'evo_{seed}']
                matched[seed] = run
                require(run['rows'][0]['routes']==base['rows'][0]['routes']
                        and repeated_addresses(run)==repeated_addresses(directed[seed]),'unmatched B states')
            require(run['config']==expected and run['tokens']==base['tokens'] and run['test'] is None
                    and run['budget']==base['budget'] and run['rows'][0]['data_sha256']==base['rows'][0]['data_sha256'],
                    'invalid reserve control '+name)
    results = {}
    if matched:
        results['B / matched',0] = compare(directed,matched)
    if motifs['alt']:
        for start in (8,0):
            subsets = {key:{s:dict(run,curve=[dict(row,**dev_subset(row,start)) for row in run['curve']])
                            for s,run in group.items()} for key,group in motifs.items()}
            for a,b in [('auto','alt'),('alt','flat')]:
                results[f'{a} / {b}',start] = compare(subsets[a],subsets[b])
    return results
