"""Inlined SVGs with exact point labels. No dependencies or network requests."""
from collections import defaultdict
from html import escape

PALETTE = ('#126952','#b34420','#304895','#9a2263','#7a5b00','#374456','#6752ab','#086d85')


def frontier(rows):
    def dominates(a, b):
        return (a["seconds"] <= b["seconds"] and a["dev_ppl"] <= b["dev_ppl"]
                and (a["seconds"] < b["seconds"] or a["dev_ppl"] < b["dev_ppl"]))
    return sorted((r for r in rows if not any(dominates(o,r) for o in rows)),
                  key=lambda r: r["seconds"])


def axes(values):
    lo, hi = min(values), max(values)
    delta = (hi-lo)*.08 if hi > lo else max(1,lo*.05)
    return (lo-delta if lo<0 else max(0,lo-delta)), hi+delta


def plot(series, xlabel, edge=(), ylabel="dev PPL ↓"):
    """series is name -> [(x, y), ...]. edge only connects nondominated points."""
    x0,x1 = axes([x for ps in series.values() for x,_ in ps])
    y0,y1 = axes([y for ps in series.values() for _,y in ps])
    sx = lambda x: 79+680*(x-x0)/(x1-x0)
    sy = lambda y: 298-263*(y-y0)/(y1-y0)
    out = ['<svg viewBox="0 0 810 364" style="width:100%;min-width:500px" role="img" '
           f'aria-label="{escape(ylabel)} · {escape(xlabel)}" font-size="14" fill="#132d39">',
           '<rect x="79" y="35" width="680" height="263" fill="#fff"/>',
           f'<text x="79" y="23">{escape(ylabel)}</text><text x="420" y="350" text-anchor="middle">{escape(xlabel)}</text>']
    for i in range(6):
        x, y = x0+(x1-x0)*i/5, y0+(y1-y0)*i/5
        out.append(f'<path d="M79 {sy(y):.2f}h680 M{sx(x):.2f} 35v263" stroke="#dce5e3"/>'
                   f'<text x="70" y="{sy(y)+5:.2f}" text-anchor="end">{y:.2f}</text>'
                   f'<text x="{sx(x):.2f}" y="321" text-anchor="middle">{x:.1f}</text>')
    if y0<0<y1:
        out.append(f'<path d="M79 {sy(0):.2f}h680" stroke="#132d39" stroke-dasharray="5 3"/>')
    def line(points, color):
        coords = ' '.join(f'{sx(x):.2f},{sy(y):.2f}' for x,y in points)
        return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>'
    if edge:
        out.append(line(edge, '#126952'))
    legend = []
    for i,(name,ps) in enumerate(series.items()):
        color = ('#126952' if ps[0] in edge else '#8c97a5') if edge else PALETTE[i%len(PALETTE)]
        legend.append(f'<span style="color:{color}">● {escape(name)}</span>')
        if len(ps)>1:
            out.append(line(ps,color))
        for x,y in ps:
            out.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="5" fill="{color}" stroke="white">'
                       f'<title>{escape(name)} · {x:.2f} · {escape(ylabel)} {y:.4f}</title></circle>')
    return '<div class="scroll">'+''.join(out)+'</svg></div><div>'+'　'.join(legend)+'</div>'


def charts(rows, points):
    groups, trajectories = defaultdict(list), defaultdict(dict)
    by_name = {r["run"]:r for r in rows}
    for name,step,n,ppl in points:
        r = by_name[name]
        if not r["target_seconds"] and r["target_steps"] == 8192 and n == 321863:
            trajectories[r["seed"]].setdefault(name, []).append((step,ppl))
    for r in rows:
        if (r["status"] != "complete" or r["target_seconds"] or r["dev_tokens"] != 321863
                or r["tokens"] != r["steps"]*8192):
            continue
        if r["run"] in trajectories[r["seed"]]:
            trajectories[r["seed"]][r["run"]].append((r["steps"],r["dev_ppl"]))
        if r["tok_s"] and abs(r["params"]/73425920-1)<=.01:
            groups[r["seed"],r["steps"],r["graph"]].append(r)
    out = []
    for seed,data in sorted(trajectories.items()):
        names = list(data)
        for offset in range(0,len(names),len(PALETTE)):
            subset = {n:data[n] for n in names[offset:offset+len(PALETTE)]}
            out.append(f'<details open><summary>Длинное расписание · seed {seed}</summary>'
                       + plot(subset,'Шаг обучения')+'</details>')
    for (seed,steps,graph),rs in sorted(groups.items()):
        if len(rs)<2:
            continue
        edge = [(r["seconds"],r["dev_ppl"]) for r in frontier(rs)]
        data = {r["run"]:[(r["seconds"],r["dev_ppl"])] for r in rs}
        mode = 'CUDA Graph' if graph else 'eager'
        out.append(f'<details open><summary>Парето · {steps} шагов · seed {seed} · {mode}</summary>'
                   '<p>Зелёные точки нельзя улучшить одновременно по PPL и времени без ухудшения одного из показателей. '
                   'Критерии минимизируются. Включены только полные dev и бюджет весов ±1%, без диагностических шагов A. '
                   'Линия соединяет наблюдения, без оценки промежуточного качества.</p>'
                   + plot(data,'Время обучения, с ↓',edge)+'</details>')
    return ''.join(out)


def gate_history(runs,rows,intervals):
    from .ledger import read,score
    done = {r['run']:r for r in rows if r['status']=='complete'}
    if not {'long640','long640gate','mg05','m05','w640g05','w640_gate'}<=done.keys():
        return ''
    series = {}
    for a,b,label in [('long640','long640gate','640 · gate LR 0,00075'),
                      ('m05','mg05','matrix 1024 · gate LR 0,0005')]:
        if read(runs/a/'ffn.json')['maps']!=read(runs/b/'ffn.json')['maps']:
            raise ValueError('Gate map mismatch')
        curve = []
        for step in range(1024,8193,1024):
            def ppl(name):
                return done[name]['dev_ppl'] if step==8192 else score(read(runs/name/f'dev_{step}.json'))
            curve.append((step,100*(ppl(b)/ppl(a)-1)))
        series[label] = curve
    first = next(iter(series.values()))
    pilot = 100*(done['w640_gate']['dev_ppl']/done['w640g05']['dev_ppl']-1)
    return ('<h3>Что осталось от эффекта gate к концу длинного обучения?</h3>'
            '<p>В каждой паре одинаковы карта банка и основной LR 0,0005. Ниже нуля '
            'модель с gate выигрывает при одинаковом числе целей. Штриховая линия означает равенство.</p>'
            +plot(series,'Шаг в расписании на 8192 шага',ylabel='Δ dev PPL с gate, %')
            +gate_intervals(intervals,first[-1][1])
            +f'<p>На ширине 640 отдельный пилот с расписанием на 2048 шагов дал {pilot:+.2f}%. '
             f'В той же точке длинного расписания изменение составляло {first[1][1]:+.2f}%, '
             f'а на шаге 8192 — {first[-1][1]:+.2f}%. Различие расписаний мешает '
             'переносить величину эффекта пилота на длинный запуск. График показывает '
             'влияние включения модуля на качество, а не амплитуду его активаций.</p>')


def gate_intervals(path,endpoint):
    import csv
    from math import isclose
    if not path.exists():
        raise FileNotFoundError(f'Run long_b.py to create {path}')
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    end, timed = rows[-2:]
    if (end['base_steps']!='8192' or timed['budget']!='420s_interpolated' or
            not isclose(float(end['pct']),endpoint,abs_tol=1e-10) or
            any((r['base'],r['gate'])!=('long640','long640gate') for r in rows)):
        raise ValueError('Incorrect gate intervals')
    def fmt(value):
        return f'{float(value):+.3f}%'.replace('.',',').replace('-','−')
    return (f'<p>На 8192 шагах 95% интервал по dev-документам для ширины 640 составляет '
            f'от {fmt(end["low"])} до {fmt(end["high"])}. На 420 с оценка {fmt(timed["pct"])} '
            f'с интервалом от {fmt(timed["low"])} до {fmt(timed["high"])}. '
            'Интервалы условны на одной инициализации 180701 и во втором случае на линейной '
            'интерполяции. Для отбора по времени из этой пары предпочтителен вариант без gate.</p>'
            '<p>Источник обоих интервалов — long_b_640.csv из long_b.py. Применены 10 000 парных '
            'перевыборок 60 документов с возвращением, NumPy default_rng(180704), процентили 2,5 и 97,5. '
            'В C для тех же документов сгенерированы мультиномиальные частоты с seed 180701. '
            'Небольшое различие границ вызвано разными случайными выборками. '
            'При одних и тех же перевыборках оба расчёта совпадают до машинной точности.</p>')
