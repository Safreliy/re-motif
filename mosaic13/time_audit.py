"""Independent elapsed-time reconciliation from queue events and successful steps."""
from collections import defaultdict
import math
import csv
from bisect import bisect_left, bisect_right
from datetime import datetime
from statistics import median

if __package__:
    from .audit import load_jsonl, require, number, SEEDS, VARIANTS
else:
    from audit import load_jsonl, require, number, SEEDS, VARIANTS


def timeline(spans):
    edges = defaultdict(int)
    for a,b in spans:
        require(number(a) and number(b) and b>=a,'invalid elapsed interval')
        edges[a] += 1
        edges[b] -= 1
    require(edges,'empty timeline')
    last = min(edges)
    covered, gaps = [], []
    active = 0
    for t in sorted(edges):
        if t>last:
            (covered if active else gaps).append(t-last)
        active += edges[t]
        last = t
    return dict(first=min(edges),last=max(edges),covered=math.fsum(covered),
                gaps=math.fsum(gaps),longest=max(gaps,default=0))


def telemetry(path, spans):
    """Count individual device samples once, even in overlapping jobs."""
    if not path.is_file():
        return None
    starts, ends = (sorted(x[i] for x in spans) for i in (0,1))
    times, observed, active, after = [], [], [], []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            date = datetime.fromisoformat(row['utc'].replace('Z','+00:00'))
            t = date.timestamp()
            require(date.utcoffset() is not None and (not times or t>times[-1]), 'invalid GPU sample timestamp')
            util = float(row['util_percent'])
            values = int(row['used_MiB']),float(row['temperature_C']),float(row['power_W'])
            require(0<=util<=100 and all(math.isfinite(v) and v>=0 for v in values),'invalid GPU reading')
            times.append(t)
            observed.append(values)
            if bisect_right(starts,t)>bisect_left(ends,t):
                active.append(util)
            elif ends and t>ends[-1]:
                after.append(util)
    if not times:
        return None
    return dict(breaks=[(a,b) for a,b in zip(times,times[1:]) if b-a>30],
                first=times[0], last=times[-1], count=len(times), inside=len(active),
                utilization=median(active) if active else None,
                after=len(after), after_peak=max(after,default=None),
                peaks=tuple(map(max,zip(*observed))),
                gap=max((b-a for a,b in zip(times,times[1:])), default=None))


def observed_training(queue,runs,a,b):
    """Count only differences between two recorded step boundaries inside a gap."""
    result = []
    for job in queue:
        name = job['name']
        if not job['ok'] or job['start']>=b or job['end']<=a or not runs.get(name):
            continue
        events = [r for r in runs[name]['rows'] if r['event'] in ('start','resume','train')
                  and max(job['start'],a)<=r['utc_epoch']<=min(job['end'],b)]
        if len(events)<2:
            continue
        first,last = events[0],events[-1]
        elapsed = last['train_s']-first['train_s']
        require(0<=elapsed<=b-a and last['step']>first['step'],'invalid telemetry interval')
        result.append((name,first['step'],last['step'],elapsed))
    return result


def account(root,runs):
    def records(name):
        return load_jsonl(root/name) if (root/name).is_file() else []
    queue = records('queue.jsonl')
    measurements = records('runs/measurement.jsonl')
    retrieval = records('retrieval_queue.jsonl')
    timed_queue = records('timed_queue.jsonl')
    spans = [(r['start'],r['end']) for r in queue+measurements+retrieval+timed_queue]
    queued = {r['name'] for r in queue if r['ok']}
    require(len(queued)==sum(r['ok'] for r in queue),'repeated successful queue record')
    old = records('interrupt_narrow43.jsonl')
    if old:
        spans.append((old[0]['utc_epoch'],old[-1]['utc_epoch']))
    parts = defaultdict(list)
    primary = {f'{k}_{s}' for k in VARIANTS for s in SEEDS}
    for name,r in runs.items():
        if not r:
            continue
        history = r['rows']
        if name not in queued:
            starts = [i for i,row in enumerate(history) if row['event'] in ('start','resume')]
            for i,j in zip(starts,starts[1:]+[len(history)]):
                spans.append((history[i]['utc_epoch'],history[j-1]['utc_epoch']))
        category = ('Основная серия' if name in primary else 'Профили' if name.startswith('p') and
                    r['config']['steps']==80 else 'Настройка LR' if name.startswith('tune') else
                    'Дополнительные серии')
        train = [row for row in history if row['event']=='train']
        seconds = math.fsum(row['n_tokens']/row['tokens_s'] for row in train)
        tokens = sum(row['n_tokens'] for row in train)
        require(math.isclose(seconds,r['seconds'],rel_tol=1e-7) and tokens==r['tokens'],
                'elapsed step reconciliation failed')
        parts[category].append((seconds,tokens))
    for job in retrieval:
        if job['ok']:
            log = records('retrieval/'+job['name']+'.jsonl')
            require(log and log[-1]['event']=='test','missing retrieval result')
            final = log[-2]
            require(final['event']=='dev' and final['train_s']==log[-1]['train_s'],'retrieval timing')
            parts['Поиск продолжения'].append((final['train_s'],final['tokens']))
    for r in timed_runs(root,runs):
        parts['Прямой контроль 48 с'].append((r['train_s'],r['tokens']))
        spans.append((r['start_epoch'],r['evaluation_end_epoch']))
    totals = {k:(len(v),math.fsum(pair[0] for pair in v),sum(pair[1] for pair in v))
              for k,v in parts.items()}
    bench = math.fsum(r['decode_s']+r['prefill_s']*r['repeat'] for s in SEEDS
                      for r in records(f'runs/bench_{s}.jsonl'))
    batched = {b:math.fsum(r['decode_s']+r['prefill_s']*r['repeat'] for s in SEEDS
                           for r in records(f'batched/b{b}_{s}.jsonl')) for b in (16,64)}
    device = telemetry(root/"telemetry.csv",spans)
    if device:
        device['training'] = [observed_training(queue,runs,a,b) for a,b in device['breaks']]
    reserve = long_reserve(queue)
    log = root/'operator/reserve13.log'
    gate = long_admission(log.read_text(encoding='utf-8-sig'),queue,reserve) if log.exists() else None
    return dict(**timeline(spans),device=device,totals=totals,long_b=reserve,long_gate=gate,bench=bench,batched=batched,measurements=len(measurements),
                partial=sum(r is None for r in runs.values()))


def dev_estimate(points, seconds):
    """Evaluate the low-degree interpolating polynomial of per-token NLL."""
    require(len(points) in (2,3) and points[0]['train_s']<=seconds<=points[-1]['train_s'],
            'invalid interpolation window')
    times = [p['train_s'] for p in points]
    require(all(a<b for a,b in zip(times,times[1:])), 'unordered times')
    return math.fsum((p['nll_sum']/p['n_tokens'])*math.prod(
        (seconds-t)/(times[i]-t) for j,t in enumerate(times) if j!=i)
        for i,p in enumerate(points))


def omit_measurements(groups):
    from statistics import median
    errors = defaultdict(list)
    for group in groups.values():
        for run in group.values():
            curve = run['curve']
            for l,m,r in zip(curve,curve[1:],curve[2:]):
                estimate = dev_estimate([l,r],m['train_s'])
                errors[m['step']].append(abs(math.expm1(estimate-m['nll_sum']/m['n_tokens'])))
    return [(step,len(v),median(v),max(v)) for step,v in sorted(errors.items())]


TIMED_ORDER = [f'{k}_{s}' for s,kinds in (
    (17,'shared tied dense narrow'), (29,'narrow dense tied shared'),
    (43,'dense shared narrow tied'), (61,'dense shared'),
    (73,'shared dense'), (89,'shared dense')) for k in kinds.split()]


def check_trace(row):
    elapsed = 0.
    trace = row['trace']
    require(row['budget_s']==48 and len(trace)==row['step']>0,'timed step count')
    for end,lr in trace:
        require(number(end) and elapsed<48 and end>elapsed,'timed stop condition')
        expected = (.003*elapsed/2.4 if elapsed<=2.4 else
                    .003*(.55+.45*math.cos(math.pi*(elapsed-2.4)/45.6)))
        require(math.isclose(lr,expected,abs_tol=1e-14),'timed LR')
        before,elapsed = elapsed,end
    require(row['train_s']==elapsed>=48 and row['before_last_s']==before
            and row['lr']==lr and math.isclose(row['overshoot_s'],elapsed-48,abs_tol=1e-12)
            and row['tokens']==len(trace)*8192 and math.isclose(row['tokens_s'],row['tokens']/elapsed),
            'timed endpoint')


def timed_runs(root,runs):
    import json
    if __package__:
        from .audit import evaluate_split
    else:
        from audit import evaluate_split
    result = {}
    meta = json.loads((root/'data/data.json').read_bytes())
    for path in (root/'timed').glob('*.jsonl'):
        row, = load_jsonl(path)
        name = path.stem
        require(name in TIMED_ORDER and row['job']==name and row['order']==TIMED_ORDER.index(name)
                and name==f"{row['kind']}_{row['seed']}" and row['device']=='cuda' and row['bf16']
                and row['event']=='dev' and row['batch']==32,'timed identity')
        source = runs[name]
        cfg = row['config']
        require(row['data_sha256']==source['rows'][0]['data_sha256']
                and row['params']==source['budget']['params'] and cfg['seed']==row['seed']
                and all(cfg[k]==v for k,v in source['config']['model'].items())
                and (cfg['seq'],cfg['vocab'],cfg['d'],cfg['layers'],cfg['heads'],cfg['ports'])
                ==(256,4096,256,6,4,4),'timed model')
        check_trace(row)
        evaluate_split(row,meta)
        result[name] = row
    ordered = [result[name] for name in TIMED_ORDER if name in result]
    require(all(r['start_epoch']<r['utc_epoch']<=r['evaluation_end_epoch'] for r in ordered)
            and all(a['evaluation_end_epoch']<=b['start_epoch'] for a,b in zip(ordered,ordered[1:])),
            'timed execution order')
    queue_path = root/'timed_queue.jsonl'
    if queue_path.is_file():
        return match_timed_queue(ordered,load_jsonl(queue_path))
    return ordered


def match_timed_queue(records,queue):
    """Keep partial exports readable, validate every available process match."""
    success = [r for r in queue if r['ok']]
    jobs = {r['name']:r for r in success}
    require(len(success)==len(jobs) and list(jobs)==[k for k in TIMED_ORDER if k in jobs]
            and all(number(r['start']) and number(r['end']) and r['start']<r['end']
                    for r in success)
            and all(a['end']<=b['start'] for a,b in zip(success,success[1:])),
            'invalid timed process order')
    matched = []
    for record in records:
        job = jobs.get(record['job'])
        if job is None:
            matched.append(record)
            continue
        require(job['start']<=record['start_epoch']<record['utc_epoch']
                <=record['evaluation_end_epoch']<=job['end']
                and type(job['peak']) is int and job['peak']>0,'invalid timed process bounds')
        matched.append(dict(record,process_s=job['end']-job['start'],peak_bytes=job['peak']))
    return matched


def timed_reserve(queue, decision=None, training=()):
    """Recompute extra13.ps1 admission from the first 12 process intervals."""
    initial = queue[:12]
    require(len(initial)==12 and [r['name'] for r in initial]==TIMED_ORDER[:12]
            and all(r['ok'] and number(r['start']) and number(r['end'])
                    and r['end']>r['start'] for r in initial)
            and all(a['end']<=b['start'] for a,b in zip(initial,initial[1:])),
            'invalid initial timed queue')
    intervals = [r['end']-r['start'] for r in initial]
    intervals.extend(b[key]-a[key] for a,b in zip(initial,initial[1:]) for key in ('start','end'))
    p = max(intervals)
    required = max(370,math.ceil(6*p+40))
    if decision is not None:
        when = datetime.fromisoformat(decision['utc'])
        cutoff = datetime.fromisoformat('2026-12-16T10:27:00+00:00')
        remaining = (cutoff-when).total_seconds()
        extended = [r for r in training if r['name'].startswith('long_evo')]
        if extended:
            expected = {f'{kind}_{s}' for kind in ('long_evo','long_evo_random') for s in SEEDS}
            require(len(extended)==6 and {r['name'] for r in extended}==expected
                    and all(r['ok'] and r['end']<=when.timestamp() for r in extended),
                    'timed decision before long B completion')
        require(decision['order']==TIMED_ORDER[12:] and decision['required']==required
                and abs(decision['p']-p)<1e-5 and abs(decision['remaining']-remaining)<1e-4
                and decision['go'] is (decision['remaining']>=required)
                and when.timestamp()>=initial[-1]['end']
                and (len(queue)==12 or decision['go'] and queue[12]['start']>=when.timestamp()),
                'invalid timed admission')
    return p,required


def long_reserve(queue):
    """Reconstruct the threshold, independently of whether the operator launched B."""
    expected = {f'{kind}_{seed}' for kind in ('evo','evo_random','evo_matched')
                for seed in (17,29,43,61,73,89)}
    expected.update(f'alt_{seed}' for seed in (61,73,89))
    rows = [r for r in queue if r['ok'] and r['name'] in expected]
    if {r['name'] for r in rows} != expected:
        return None
    require(len(rows)==21 and all(number(r['start']) and number(r['end']) and
                                  r['end']>r['start'] for r in rows),'invalid long B calibration')
    worst = max(r['end']-r['start'] for r in rows)
    interval = 2*worst+1
    return worst,max(760,math.ceil(5*interval+215),math.ceil(6*interval+50))


def long_admission(log, queue, reserve):
    decisions = [line.split() for line in log.splitlines() if ' long_b required=' in line]
    jobs = [r for r in queue if r['name'].startswith('long_evo')]
    if not decisions and not jobs:
        return None
    require(len(decisions)==1 and reserve is not None,'missing or duplicate long B decision')
    stamp,_,threshold,remaining = decisions[0]
    when = datetime.fromisoformat(stamp)
    left = (datetime.fromisoformat('2026-12-16T10:27:00+00:00')-when).total_seconds()
    require(threshold==f'required={reserve[1]}' and remaining.startswith('remaining=')
            and abs(float(remaining.split('=')[1])-left)<1e-4
            and all(r['end']<=when.timestamp() for r in queue if r['name'].startswith('alt_'))
            and all(when.timestamp()<=r['start'] and
                    left>=reserve[1] for r in jobs),
            'invalid long B admission')
    return when.timestamp(),left,len(jobs)


def batch_admission(decision, extra, queue, measurements):
    """Validate the 210-second gate and the observed prefix of the six commands."""
    cutoff = datetime.fromisoformat('2026-12-16T10:27:00+00:00')
    stamp = datetime.fromisoformat(decision['utc'])
    remaining = (cutoff-stamp).total_seconds()
    require(decision['required']==210 and abs(decision['remaining']-remaining)<1e-4
            and decision['go'] is (decision['remaining']>=210)
            and datetime.fromisoformat(extra['utc'])<=stamp,'invalid batch admission')
    if extra['go']:
        done = [r['name'] for r in queue if r['ok'] and r['end']<=stamp.timestamp()]
        require(done==TIMED_ORDER,'batch before timed completion')
    commands = [r for r in measurements if r['command'][0]=='bench'
                and r['command'][-1].startswith('batched/')]
    order = ['b16_17','b64_17','b64_29','b16_29','b16_43','b64_43']
    require([r['command'][-1] for r in commands]==[f'batched/{v}.jsonl' for v in order[:len(commands)]]
            and (not commands or decision['go'] and commands[0]['start']>=stamp.timestamp())
            and all(a['end']<=b['start'] for a,b in zip(commands,commands[1:])),
            'batch launch order')
    return sum(r['ok'] for r in commands)
