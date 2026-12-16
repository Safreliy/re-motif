"""SVG drawing of measured dev points. No score estimated between measurements."""
from html import escape
import math


def chart(series, axis):
    label = 'Обучение, с' if axis == 'seconds' else 'Токены, млн'
    divisor = 1 if axis == 'seconds' else 1e6
    colors = ['#006e61','#ac451b','#405ba6','#8e3b75','#515d25','#514c56']
    xmax = max(row[axis]/divisor for group in series.values() for row in group)
    ymax = max(row['ppl'] for group in series.values() for row in group)
    ymin = min(row['ppl'] for group in series.values() for row in group)
    ceil = math.ceil(ymax/10)*10
    floor = max(1, math.floor(ymin/10)*10)
    if ceil == floor:
        ceil += 10

    def x(value):
        return 53 + 416*value/xmax

    def y(value):
        return 235 - 193*(math.log(value/floor)/math.log(ceil/floor))

    svg = [f'<article><h3>{label}</h3><svg role="img" aria-label="Dev PPL · {label}" '
           'viewBox="0 0 500 283" width="100%" font-size="14" fill="#284c52">',
           '<text x="4" y="19">Dev PPL · логарифмическая шкала</text>']
    for tick in (10,20,30,40,50,60,80,100,150,200,250,300,400,500):
        if floor <= tick <= ceil:
            py = y(tick)
            svg.append(f'<path d="M53 {py}H469" stroke="#cbd8d4"/>'
                       f'<text x="44" y="{py+5}" text-anchor="end">{tick}</text>')
    for i in range(5):
        tick = xmax*i/4
        px = x(tick)
        svg.append(f'<path d="M{px} 42V235" stroke="#e2eae9"/>'
                   f'<text x="{px}" y="261" text-anchor="middle">{tick:.1f}</text>')
    legend = []
    for i, (name, group) in enumerate(series.items()):
        color = colors[i % len(colors)]
        points = [(x(r[axis]/divisor), y(r['ppl'])) for r in group]
        coords = ' '.join(f'{a:.2f},{b:.2f}' for a,b in points)
        dash = 'stroke-dasharray="5 4"' if i%2 else ''
        svg.append(f'<g data-line="{i}">')
        svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" {dash} fill="none"/>')
        for (a,b), row in zip(points, group):
            tip = f"{escape(name)} · {row[axis]/divisor:.3f} · PPL {row['ppl']:.3f}"
            svg.append(f'<circle cx="{a}" cy="{b}" r="{4 if not i else 2.6}" fill="{color}">'
                       f'<title>{tip}</title></circle>')
        svg.append('</g>')
        legend.append(f'<button type="button" class="series" data-line="{i}" aria-pressed="false" '
                      f'style="color:{color}">{"━" if not i%2 else "┄"} {escape(name)}</button>')
    svg.append('</svg><div class="legend">' + ''.join(legend) + '</div></article>')
    return ''.join(svg)


def charts(series):
    return '<div class="grid chart-pair">' + ''.join(chart(series, k) for k in ['tokens','seconds']) + '</div>'


def trajectory(group,names):
    """Use the same seed intersection and evaluation grid for every displayed line."""
    from statistics import geometric_mean, median
    if not all(name in group for name in names):
        return [],{}
    seeds = sorted(set.intersection(*(set(group[name]) for name in names)))
    if not seeds:
        return [],{}
    conditions = {
        (r['data'], r['config']['batch'], r['seq'], r['wall'],
         tuple((d['id'], d['n_tokens']) for d in r['docs']))
        for name in names for seed in seeds for r in (group[name][seed],)
    }
    if len(conditions) != 1:
        raise ValueError('unequal trajectory conditions')
    grid = None
    series = {}
    for name in names:
        curves = [group[name][s]['curve'] for s in seeds]
        for curve in curves:
            points = [(p['step'],p['tokens']) for p in curve]
            if grid is None:
                grid = points
            if points!=grid or not points:
                raise ValueError('unequal dev evaluation schedule')
        series[name] = [dict(step=step,tokens=tokens,
                             seconds=median(c[i]['seconds'] for c in curves),
                             ppl=geometric_mean(c[i]['ppl'] for c in curves))
                        for i,(step,tokens) in enumerate(grid)]
    return seeds,series


def hierarchy_path(group, table):
    names = ('hier_both', 'flat_both')
    seeds, series = trajectory(group, names)
    if not seeds:
        return ''
    rows = []
    for seed in seeds:
        left, right = (group[name][seed]['curve'] for name in names)
        rows.append([seed, *[f"{100*(a['ppl']/b['ppl']-1):+.3f}" for a,b in zip(left,right)]])
    return ('<h3>Иерархия и плоская сборка по шагам</h3>'
            '<p>Изменение dev PPL у hier_both относительно flat_both в процентах. '
            'Минус означает преимущество иерархии. Для итогового сравнения берём последний шаг. '
            'Промежуточные оценки одного запуска зависимы.</p>'
            + table(['Seed', *[f"Шаг {p['step']}" for p in series[names[0]]]], rows))


def ab_path(group,table):
    names = ('hier_both','a_layer_norm','b_mixed')
    seeds,series = trajectory(group,names)
    if not seeds:
        return ''
    rows = []
    for seed in seeds:
        base = group[names[0]][seed]
        for name in names[1:]:
            run = group[name][seed]
            deltas = [f"{100*(x['ppl']/y['ppl']-1):+.3f}"
                      for x,y in zip(run['curve'],base['curve'])]
            wins = sum(x['nll_sum']<y['nll_sum'] for x,y in zip(run['docs'],base['docs']))
            rows.append([seed,name,*deltas,f"{wins}/{len(run['docs'])}"])
    return ('<h3>A и B относительно hier_both на dev</h3>'
            '<p>Отрицательная разность PPL означает улучшение. Последний столбец показывает, '
            'на скольких статьях итоговая потеря меньше, чем у hier_both на том же seed. '
            'Каждая статья даёт один голос, а в PPL её вклад зависит от числа токенов. '
            'Во всех запусках использованы одни и те же статьи.</p>'
            + table(['Seed','Модель',*[f"Шаг {p['step']}, %" for p in series[names[0]]],
                     'Статей с выигрышем'],rows))


def training_charts(group,table,large=False):
    panels = [('Иерархия и контроли',('hier_both','flat_both','narrow','wide','two_stage'))]
    if large:
        panels.append(('Разреженная модель',('c_slow','hier_both','narrow')))
    else:
        panels += [('Связывание и сборка',('hier_both','flat_both','tied')),
                   ('Нормировка и типы',('hier_both','a_layer_norm','b_mixed')),
                   ('Маршрутизация',('hier_both','c_fixed','c_slow')),
                   ('Разделение блоков',('evo_loss','evo_gradient','evo_random','evo_unchanged'))]
    html = ''
    for title,names in panels:
        seeds,series = trajectory(group,names)
        if not seeds:
            continue
        opened = ' open' if not html else ''
        html += (f'<details class="trajectory"{opened}><summary>{title} · seed '
                 + ', '.join(map(str,seeds)) + '</summary>' + charts(series))
        rows = []
        for name,points in series.items():
            observed = [group[name][s]['target_s'] for s in seeds]
            targets = [v for v in observed if v is not None]
            rows.append([name,*[f"{p['ppl']:.3f} / {p['seconds']:.2f}" for p in points],
                         f'{len(targets)}/{len(seeds)}',
                         '—' if not targets else f'{targets[0]:.2f}' if len(targets)==1 else f'{min(targets):.2f}–{max(targets):.2f}'])
        html += table(['Модель',*[f"Шаг {p['step']}" for p in series[names[0]]],
                       '≤50','Диапазон, с'],rows)
        if 'b_mixed' in names:
            html += ab_path(group,table)
        html += '</details>'
    path = hierarchy_path(group,table)
    if not html:
        return path
    return path + """<h3>Как менялась PPL на dev</h3>
<p>Нажмите название в легенде, чтобы выделить модель на обоих графиках. В каждой панели использованы только общие завершённые seed. В ячейках показаны
геометрическое среднее PPL и медиана секунд на том же шаге. Справа — доля запусков,
достигших PPL ≤50, и диапазон времени первого наблюдения среди достигших.
Между точками качество не измерялось. Сравнение за 48 с проводится отдельными запусками.</p>"""+html


def first_hits(group, seeds, table, timed=False):
    """Keep missing runs, observed hits and right censoring distinct."""
    rows = []
    total = hits = 0
    for name, runs in sorted(group.items()):
        cells = []
        success = count = 0
        for seed in seeds:
            if seed not in runs:
                cells.append('—')
                continue
            run = runs[seed]
            points = run['curve']
            if not points or (timed and len(points)!=1):
                raise ValueError('dev evaluation schedule '+name)
            first = next((p for p in points if p['ppl']<=50),None)
            if run['target_s'] != (first['seconds'] if first else None):
                raise ValueError('dev first observation '+name)
            if first:
                success += 1
                cells.append(f"{first['seconds']:.2f} / {first['step']}")
            else:
                cells.append(f"> {points[-1]['seconds']:.2f}")
            count += 1
        rows.append([name,*cells,f'{success}/{count}'])
        total += count
        hits += success
    if not total:
        return ''
    schedule = ('В серии за 48 с есть только одна оценка после остановки. '
                'Она не определяет время пересечения порога.' if timed else
                'Между оценками PPL неизвестна. Время указано без интерполяции.')
    return (f'<details><summary>Dev PPL ≤50 наблюдалась в {hits} из {total} завершённых запусков</summary>'
            '<p>В ячейке указаны секунды обучения и шаг первого наблюдения. Знак &gt; означает, '
            'что до указанного времени включительно ни одна оценка не достигла цели. '
            'Прочерк означает отсутствие завершённого запуска. '+schedule+'</p>'
            +table(['Модель',*map(str,seeds),'Достигли'],rows)+'</details>')
