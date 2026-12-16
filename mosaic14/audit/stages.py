"""Separate exploratory pilot contrasts from LR search and main runs."""
import re

if __package__:
    from .paired import paired, require, intervals
else:
    from paired import paired, require, intervals


def pilots(data):
    rows = []
    for name, control in [
        ('a_no_skip','hier_both'), ('a_native_scale','hier_both'), ('a_neither','hier_both'),
        ('a_half','hier_both'), ('a_gain','hier_both'), ('a_no_norm','hier_both'),
        ('a_layer_norm','hier_both'), ('a_repeat','a_unique'), ('a_repeat_swap','a_unique_swap'), ('b_pilot','hier_both'), ('b_aligned_mixed','hier_both'),
        ('c_fixed','hier_both'), ('c_balanced','c_fixed'), ('c_slow','c_fixed'), ('evo_loss','hier_both'),
        ('evo_loss','evo_unchanged'), ('evo_loss','evo_random'), ('evo_loss','evo_gradient')]:
        if name+'_223' not in data or control+'_223' not in data:
            continue
        a, b = data[name+'_223'], data[control+'_223']
        for x in (a,b):
            require(x['tokens'] == 512*8192 and x['seed'] == 223 and x['config']['lr'] == .003
                    and not x['config'].get('evolution',{}).get('causal'), 'pilot identity')
        result = paired([a], [b])
        docs = sum(l['nll_sum'] < r['nll_sum'] for l,r in zip(a['docs'], b['docs']))
        lo,hi = result['doc_ci_pct']
        rows.append([name,control,f"{a['ppl']:.2f}",f"{b['ppl']:.2f}",
                     f"{result['delta_pct']:+.2f}",f"[{lo:+.2f}, {hi:+.2f}]",
                     f"{docs}/60",f"{a['seconds']:.2f}", f"{b['seconds']:.2f}"])
    return rows


def selection(data):
    grid = {}
    for name,run in data.items():
        m = re.fullmatch(r'(.+)_197_(0\.0015|0\.003)',name)
        if not m:
            continue
        label,lr = m[1],float(m[2])
        cfg = run['config']
        require(run['seed'] == 197 and cfg['lr'] == lr and not run['wall'], 'LR identity')
        require(run['tokens'] == 4096*8192 and cfg['batch']*run['seq'] == 8192, 'LR budget')
        grid.setdefault(label,{})[lr] = run
    rows = []
    for name,cells in sorted(grid.items()):
        if len(cells) == 2:
            a,b = cells[.003],cells[.0015]
            fixed = lambda run: {k:v for k,v in run['config'].items() if k != 'lr'}
            require(fixed(a) == fixed(b), name + ' settings')
            diff = paired([a],[b])['delta_pct']
            choice = min(cells, key=lambda rate:(cells[rate]['nll'],rate))
            rows.append([name,f"{b['ppl']:.3f}",f"{a['ppl']:.3f}",f"{diff:+.2f}",choice])
    return rows


def cross(data):
    keys = ['a_'+k+'_223' for k in ('repeat','unique','repeat_swap','unique_swap')]
    if not all(k in data for k in keys):
        return 'Для оценки влияния повторов требуется перекрёстная проверка порядка стадий.'
    runs = [data[k] for k in keys]
    routes = [r['config']['model']['motif_routes'] for r in runs]
    left = [[row[:2] for row in m] for m in routes]
    right = [[row[2:] for row in m] for m in routes]
    require(left[0]==left[1] and left[2]==left[3] and right[0]==right[3]
            and right[1]==right[2], 'crossed routes')
    require([len(set(map(tuple,r))) for r in routes]==[4,6,4,6], 'chain counts')
    for stage in (left,right):
        require(all(sorted(m)==sorted(stage[0]) for m in stage),'pair frequencies')
    a,b,c,d = runs
    first = paired([a],[b])['delta_pct']
    second = paired([c],[d])['delta_pct']
    counts = [v['n_tokens'] for v in a['docs']]
    require(all([v['n_tokens'] for v in r['docs']]==counts for r in runs),'pilot documents')
    delta = (a['nll']-b['nll']+c['nll']-d['nll'])/2
    diff = [(w['nll_sum']-x['nll_sum']+y['nll_sum']-z['nll_sum'])/2
            for w,x,y,z in zip(*(r['docs'] for r in runs))]
    estimate = intervals([delta],[diff],counts)
    low,high = estimate['doc_ci_pct']
    return (
            f'Повтор цепочек при тех же частотах пар дал Δ PPL {first:+.2f}% в исходном порядке '
            f'и {second:+.2f}% после перестановки. В дополнительном опыте 2×2 усреднили '
            f'обе разности NLL до перевода в PPL и получили {estimate["delta_pct"]:+.2f}% '
            f'с интервалом по статьям [{low:+.2f}, {high:+.2f}]%. '
            'Эффект сменил знак. Один seed не подтверждает устойчивую пользу повторов.')
