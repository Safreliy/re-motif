"""Inline diagrams for the Russian report. No external assets or JavaScript."""
from html import escape
from math import exp, log
from statistics import fmean

BANK = ('#125969', '#8e3962', '#985012', '#4955a2', '#397042', '#784694', '#9e362d', '#116e65')
COLORS = {'dense':'#182937', 'narrow':'#98601e','shared':'#027366','tied':'#735099',
          'evo':'#ce492f','evo_random':'#855c51','hier':'#3860ac','flat':'#bd3372',
          'independent':'#66752c'}


def svg(title, height, elements):
    return (f'<div class="scroll"><svg xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="{escape(title)}" viewBox="0 0 920 {height}"><title>{escape(title)}</title>'
            + ''.join(elements) + '</svg></div>')


def label(x, y, value, color='#182937', anchor='middle', size=16):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">'
            f'{escape(str(value))}</text>')


def assembly(run):
    graph = run['rows'][-1]['graph']
    routes = graph['routes']
    k = run['config']['model'].get('blocks', 8)
    assert k == 8 and all(len(row) == 4 for row in routes)
    staged = graph.get('stages', 1) == 2
    items = [label(28, 32, 'Банк', anchor='start')]
    def node(x, y, i, text, w):
        return (f'<rect x="{x-w/2}" y="{y-17}" width="{w}" height="34" rx="6" '
                f'fill="{BANK[i]}"/>' + label(x, y+6, text, 'white'))
    flat = sum(routes, [])
    for i in range(k):
        items.append(node(150+i*95, 26, i, f'{i} ×{flat.count(i)}', 84))
    if staged:
        items.extend([label(260,84,'Стадия 1'),label(685,84,'Стадия 2')])
    else:
        items.append(label(490,84,'Четыре параллельных порта'))
    for l, row in enumerate(routes):
        y = 124 + 55*l
        items.append(label(28, y+5, f'Слой {l}', anchor='start'))
        items.append(f'<path d="M115 {y} H858 l-8 -6 m8 6 l-8 6" fill="none" stroke="#91a4a6" stroke-width="2"/>')
        for p, i in enumerate(row):
            items.append(node((182, 337, 608, 763)[p], y, i, f'блок {i}', 116))
        for x in [260, 685]:
            items.append(label(x, y+5, '∥'))
        items.append(label(472, y+5, '→ RMS →' if staged else '∥'))
    return svg('Карта сборки '+run['name'], 155+55*(len(routes)-1), items)


def curves(series, seconds=False, *, repeat_at=None):
    """Raw endpoint abscissas (seconds or tokens), geometric mean PPL per step."""
    key = 'train_s' if seconds else 'tokens'
    traces = {}
    for name, replicas in series.items():
        traces[name] = [(fmean(r[key] for r in step), exp(fmean(r['nll_sum']/r['n_tokens'] for r in step)))
                        for step in zip(*(rep['curve'] for rep in replicas), strict=True)]
    xhi = max(x for trace in traces.values() for x, y in trace)
    ys = [log(y) for trace in traces.values() for _, y in trace]
    lo, hi = min(ys)-.03, max(ys)+.03
    items = []
    for i in range(5):
        y = 306-65*i
        items += [f'<path d="M72 {y} H890" stroke="#d4dfdf"/>',
                  label(60, y+5, f'{exp(lo+(hi-lo)*i/4):.1f}', anchor='end')]
    for i in range(9):
        x = 72+818*i/8
        items.append(label(x, 332, f'{xhi*i/8/(1 if seconds else 1e6):.1f}'))
    items.append(label(22, 24, 'PPL', anchor='start'))
    items.append(label(480, 362, 'Время обучения, с' if seconds else 'Токены, млн'))
    if repeat_at is not None:
        if seconds or not 0 < repeat_at < xhi:
            raise ValueError('repeat marker requires an interior token position')
        x = 72+818*repeat_at/xhi
        items.append(f'<path d="M{x:.2f} 46 V306" stroke="#8e3962" stroke-dasharray="6 4"/>')
        items.append(label(x+9,62,'Повтор целей','#8e3962',anchor='start',size=14))
    for j, (name, trace) in enumerate(traces.items()):
        color = COLORS[name]
        coords = [(72+818*x/xhi, 306-260*(log(y)-lo)/(hi-lo), y) for x,y in trace]
        points = ' '.join(f'{x:.2f},{y:.2f}' for x,y,_ in coords)
        items.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for x, y, ppl in coords:
            items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"><title>{name} · {ppl:.3f}</title></circle>')
        items.append(label(138+136*j, 24, name, color))
    return svg('Dev PPL по времени' if seconds else 'Dev PPL по токенам', 376, items)


def paired_effects(results, title):
    """Show seed-level percentage changes above document intervals on a shared scale."""
    from math import ceil, floor
    def pct(r):
        return 100*(r-1)
    seeds = sorted(next(iter(results.values()))['by_seed'])
    if not all(sorted(r['by_seed'])==seeds for r in results.values()):
        raise ValueError('inconsistent paired cohorts')
    values = [pct(v) for r in results.values() for v in (*r['ci95'],*r['by_seed'].values())]
    low = 5*floor(min(-5,min(values)-.5)/5)
    high = 5*ceil(max(5,max(values)+.5)/5)
    def x(value):
        return round(214+586*(value-low)/(high-low),2)
    height = 106+len(results)*59
    colors = ('#116e65','#8e3962','#4955a2','#985012','#397042','#784694')
    items = [label(18,25,'Seed',anchor='start'),label(896,62,'Среднее',anchor='end',size=14)]
    for j,seed in enumerate(seeds):
        xx = 82+j*66
        items.extend([f'<circle cx="{xx}" cy="20" r="4.5" fill="{colors[j]}"/>',
                      label(xx+12,25,seed,anchor='start',size=15)])
    items += ['<path d="M545 20 H594" stroke="#182937" stroke-width="3"/>',
              '<path d="M569 13 l7 7 -7 7 -7 -7 Z" fill="#182937"/>',
              label(608,25,'Среднее и 95% по документам',anchor='start',size=15)]
    for j in range(len(results)):
        if j%2==0:
            items.append(f'<rect x="8" y="{72+j*59}" width="904" height="59" fill="#f4f7f7"/>')
    for v in range(low,high+1,5):
        color = '#53666a' if v==0 else '#c8d7d9'
        items.extend([label(x(v),62,f'{v:+d}%' if v else '0%',size=14),
                      f'<path d="M{x(v)} 72 V{height-34}" stroke="{color}"/>'])
    for i,(name,r) in enumerate(results.items()):
        y = 100+59*i
        items.append(label(18,y+5,name,anchor='start',size=15))
        for j,seed in enumerate(seeds):
            value = pct(r['by_seed'][seed])
            yy = y-21+j*5 if len(seeds)>3 else y-17+j*9
            radius = 2.6 if len(seeds)>3 else 4
            items.append(f'<circle cx="{x(value)}" cy="{yy}" r="{radius}" fill="{colors[j]}" stroke="white" stroke-width=".6">'
                         f'<title>{seed} · {value:+.3f}%</title></circle>')
        a,b = map(pct,r['ci95'])
        m = pct(r['ratio'])
        items.append(f'<path d="M{x(a)} {y+13} H{x(b)} M{x(a)} {y+8} v10 M{x(b)} {y+8} v10" stroke="#182937" stroke-width="2.4"/>')
        items.append(f'<path d="M{x(m)} {y+7} l6 6 -6 6 -6 -6 Z" fill="#182937"><title>{m:+.3f}% · [{a:+.3f}%, {b:+.3f}%]</title></path>')
        items.append(label(896,y+5,f'{m:+.2f}%',anchor='end',size=15))
    items.append(label(507,height-10,'Изменение PPL первой модели относительно второй',size=15))
    return svg(title,height,items)


def port_triples(maps):
    """Count block identities per three-layer signature. Indices start at one."""
    from itertools import combinations
    from collections import Counter
    triples = list(combinations(range(1,7),3))
    items = [label(16,29,'Слои',anchor='start')]
    for j,triple in enumerate(triples):
        items.append(label(182+37*j,29,''.join(map(str,triple)),size=14))
    for i,(name,routes) in enumerate(maps):
        ids = set(sum(routes,[]))
        hist = Counter(tuple(l for l,row in enumerate(routes,1) if b in row) for b in ids)
        if not ids or not set(hist).issubset(triples):
            raise ValueError('invalid layer triple')
        y = 41+38*i
        items.append(label(16,y+22,name,anchor='start',size=15))
        for j,triple in enumerate(triples):
            count = hist[triple]
            x = 182+37*j
            fraction = count/len(ids)
            color = ('#edf2ef' if not count else '#c3e5da' if fraction<.1 else
                     '#74c2ac' if fraction<.3 else '#11695e')
            items.append(f'<rect x="{x-17}" y="{y}" width="34" height="34" rx="4" fill="{color}"/>')
            if count:
                items.append(label(x,y+23,count,'white' if fraction>=.3 else '#182937'))
    return svg('Число блоков по тройкам слоёв',50+38*len(maps),items)
