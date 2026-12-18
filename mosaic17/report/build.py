"""Run python -B -m report.build from mosaic17. Offline HTML, no JS."""
import argparse
import json
import math
from statistics import geometric_mean
from report.evidence import read, dev_ppl, primary, gate_curves, matrix_budget, paired_dev_interval, process_times
import csv
from html import escape
from pathlib import Path

from bank import build
from report.evidence import completed, frontier, interactions
from report.chart import pareto, gate_chart


STYLE = """
*{box-sizing:border-box}body{margin:auto;background:#f2f1eb;color:#132f39;font:17px/1.5 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:3vw}header{background:#12363c;color:#fff;padding:4vw;border-radius:22px}
h1{font:normal clamp(38px,7vw,78px)/1.02 Georgia,serif;letter-spacing:-.04em;margin:.4em 0}
h2{font:normal 34px/1.12 Georgia,serif;margin:0 0 .5em}p{max-width:78ch}
strong,summary{color:#026a61}summary{cursor:pointer;font-weight:bold}
header small{color:#bde6ce;letter-spacing:.12em}section{padding:2em 0;border-bottom:1px solid #b3c6bf}
.scroll{overflow:auto}table{font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%}
td,th{text-align:right;padding:.5em;white-space:nowrap;border-bottom:1px solid #d7dfda}
td:first-child,th:first-child{text-align:left}th{background:#dce7e2}tr:hover{background:#fff}
nav{display:flex;flex-wrap:wrap;gap:10px 22px;padding:20px 0}nav a{color:#026a61;text-underline-offset:4px}code{overflow-wrap:anywhere}figure{background:white;padding:1em;margin:1em 0;border-radius:14px}
.map{display:grid;grid-template-columns:repeat(6,minmax(100px,1fr));gap:5px;min-width:645px}
.map div{padding:6px;background:#e9eeee;text-align:center;font-size:14px}
.map b{display:block;margin:3px;color:white;border-radius:3px;padding:2px}
svg{width:100%;max-height:400px}svg text{font:14px system-ui;fill:#132f39}
@media print{body{background:white}figure,table{break-inside:avoid}.scroll{overflow:visible}table{font-size:9px}}
"""


def table(head, rows):
    def tr(tag, values):
        return '<tr>'+''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in values)+'</tr>'
    return ('<div class="scroll"><table><thead>'+tr('th',head)+'</thead><tbody>'+
            ''.join(tr('td',row) for row in rows)+'</tbody></table></div>')


def physical():
    colors = ['#156761','#82446b','#30558a','#a34821','#46561b','#6a548b']
    # Mapping is independent of embedding dimension. Only allocate one column.
    maps = build('matrix_gate', d=1).stats()['maps']
    pieces = []
    for layer, (triplet,) in enumerate(maps):
        blocks = ''.join(f'<b style="background:{colors[j]}">{r}{j}</b>'
                         for r,j in zip('GUD',triplet,strict=True))
        pieces.append(f'<div>Слой {layer+1}{blocks}× a<sub>{layer+1}</sub>(x)</div>')
    tiles = build('independent128_gate',d=1).stats()['maps']
    details = table(['Слой']+list(range(1,9)), ([i+1,*('/'.join(map(str,t)) for t in calls)]
                                     for i,calls in enumerate(tiles)))
    return """<section id="bank"><h2>А · Где повторяются матрицы</h2>
<p>В каждом слое x — нормализованное состояние токена. Проекции G и U получают один и тот же x.
Результат после D возвращается в остаточную ветвь.</p>
<figure><code>yᵢ = ∑ⱼ aᵢⱼ(x) D[dᵢⱼ] (SiLU(G[gᵢⱼ] x) ⊙ U[uᵢⱼ] x)</code>
<p>В matrix_gate один вызов на слой. Собственная строка wᵢ задаёт aᵢ(x) = 2σ(−wᵢᵀx).
Начальное значение близко к единице. Без модуляции a = 1.</p>
<div class="scroll"><div class="map">"""+''.join(pieces)+"""</div></div>
<figcaption>Цвет кодирует индекс внутри банка. Только совпадение буквы и номера означает одни и те же веса.
Например, слои 1 и 7 используют G0 с разными U и D.</figcaption></figure>
<p>В каждом из трёх банков шесть матриц 1024 × 1024. Все 18 874 368 параметров участвуют в проходе.
Если раскрыть повторные вызовы, получится 37 748 736 коэффициентов FFN. При обратном проходе вклады складываются
в общем тензоре, AdamW хранит одну пару моментов для каждого коэффициента. Множитель добавляет 12 288 весов.</p>
<p>У narrow каждый из 12 слоёв владеет своими 512 каналами. При том же числе уникальных весов FFN
это вдвое меньше операций в основных проекциях. В whole целая тройка повторяется через шесть слоёв.
У independent128 восемь вызовов ширины 128, что позволяет различить один множитель на слой и восемь на вызовы.</p>
<details><summary>Карта independent128 · номера G/U/D для каждого вызова</summary>"""+details+'</details></section>'


def experiments(rows):
    if not rows:
        return '<section><h2>Измерения</h2>Завершённых запусков в этом срезе нет.</section>'
    out = ['<section id="all"><h2>Качество и стоимость на dev</h2>',
           '<p>Время обучения исключает промежуточную оценку. Полное время по таймеру тренера доступно с его второй версии. Пик памяти учитывает выделения PyTorch. PPL пересчитана по 321 863 целям в 60 документах.</p>']
    for steps in sorted({r['steps'] for r in rows},reverse=True):
        group = [r for r in rows if r['steps']==steps]
        out.append(f'<h3>{steps} шагов</h3>')
        out.append(table(['Запуск','Вариант','Seed','LR','Цели','Dev PPL','Обуч., с','Всего, с','Целей/с','GiB','Параметры'],
                  ([r['run'],r['variant'],r['seed'],r['lr'],r['tokens'],round(r['ppl'],3),
                    round(r['seconds'],1), round(r['wall'],1) if r['wall'] else '—',round(r['speed']),
                    round(r['peak'],2),r['params']] for r in group)))
        common = [r for r in group if r['seed']==170701 and r['lr']==.00075 and not r['budget']
                  and r['requested']==steps and r['tokens']==steps*8192]
        if len(common)>1:
            out.append(pareto(common))
            out.append('<p><strong>Граница Парето</strong> при seed 170701, LR 0,00075 и 8192 целях за шаг, от меньшего времени к большему. Минимизируются секунды обучения и dev PPL. '+', '.join(escape(r['run']) for r in frontier(common))+'.</p>')
    return ''.join(out)+'</section>'


def pilots(rows):
    panel = set('narrow narrow_gate matrix matrix_gate independent128 independent128_gate whole whole_gate'.split())
    panel.update('b_'+m for m in 'layer group tilecall tilelayer pre post const'.split())
    panel.update('c_'+m for m in 'g u d gu gd ud gud private clone'.split())
    initial = [r for r in rows if r['run'] in {'p_'+m for m in panel} and r['steps']==r['requested']==1024
               and r['tokens']==8388608 and r['lr']==.00075 and r['seed']==170701 and not r['budget']]
    if len(initial)<24:
        return ''
    data = {r['variant']:r['ppl'] for r in initial}
    def choose(names):
        return min(names,key=lambda v:(data[v],v))
    b = choose(['modulation:b_'+m for m in ('layer','group','pre','post','const')])
    c = choose(['tying:c_'+m for m in ('u','g','d','gu','gd','ud','gud')])
    joint = c+'_'+b.split('_')[-1]
    best = choose([r['variant'] for r in initial if abs(r['params']/73425920-1)<=.01])
    contrasts = [
        ('Множитель в narrow','narrow','bank:narrow_gate'),
        ('Множитель в matrix','bank:matrix','bank:matrix_gate'),
        ('Множитель в whole','bank:whole','bank:whole_gate'),
        ('Множитель в independent128','bank:independent128','bank:independent128_gate'),
        ('Четыре группы вместо скаляра','modulation:b_layer','modulation:b_group'),
        ('Восемь множителей вместо одного на слой','modulation:b_tilelayer','modulation:b_tilecall'),
        ('Маска C против клонов','tying:c_clone',c),
        ('Общие U против D','tying:c_d','tying:c_u')]
    return (f"""<section><h2>Как выбрали совместную модель</h2>
<p>В 24 пилотах с отдельным расписанием на 1024 шага, seed 170701 и LR 0,00075 лучший результат
в пределах 1% числа параметров narrow показал <strong>{escape(best)}</strong> с dev PPL {data[best]:.3f}.
У tilecall восемь отдельных множителей по числу вызовов на слой. В C вызов один.</p>
<p>Из пяти переносимых вариантов B выбрали {b} ({data[b]:.3f}), из семи масок C выбрали {c} ({data[c]:.3f}).
Разница между c_gud и c_gu всего {abs(data['tying:c_gud']-data['tying:c_gu']):.3f} PPL.
Выбранная комбинация — <strong>{joint}</strong>. Выбор по тому же seed делает оценку разведочной.
Ранжирование на коротком горизонте может измениться после 8192 шагов.</p>"""+
            table(['Изменение','База','Кандидат','PPL базы','PPL кандидата','Δ PPL'],
                  ([title,a,v,f'{data[a]:.3f}',f'{data[v]:.3f}',f'{100*(data[v]/data[a]-1):+.2f}%']
                   for title,a,v in contrasts))+
            """<p>У C четыре повтора матриц между слоями 1–4 и 9–12. В c_gud два повтора
приходятся на G, по одному на U и D. Клоны начинают с тех же значений и обновляются независимо.
При той же ширине у клонов на 2 359 296 параметров больше.</p></section>""")


def long_b(rows,runs):
    index = {r['run']:r for r in rows}
    names = ('n1a','m1','b_tilecall_long')
    if not set(names)<=index.keys():
        return ''
    n,m,b = (index[k] for k in names)
    for r,v in zip((n,m,b),('narrow','bank:matrix_gate','modulation:b_tilecall')):
        if (r['variant'],r['seed'],r['lr'],r['steps'],r['requested'],r['tokens'],bool(r['budget']))!=(
                v,170701,.00075,8192,8192,67108864,False):
            raise ValueError('Invalid long B comparison')
    token,time,flop = matrix_budget(runs,n,b)
    points = []
    for step in range(1024,8193,1024):
        a,x,y = (index[k]['ppl'] if step==8192 else dev_ppl(read(runs/k/f'dev_{step}.json')) for k in names)
        points.append([step,f'{a:.3f}',f'{x:.3f}',f'{y:.3f}',f'{100*(y/a-1):+.3f}%',f'{100*(y/x-1):+.3f}%'])
    out = [f"""<section><h2>B · Восемь множителей на длинном горизонте</h2>
<p>После 8192 шагов у b_tilecall dev PPL <strong>{b['ppl']:.4f}</strong>.
По сравнению с narrow изменение составило {100*(token-1):+.3f}%, с matrix_gate — {100*(b['ppl']/m['ppl']-1):+.3f}%.
Все три модели обучались на seed 170701 при LR 0,00075. Выбор b_tilecall по коротким пилотам
и проверка на том же seed ограничивают обобщение результата.</p>
<p>Обучение b_tilecall заняло {b['seconds']:.2f} с. При времени narrow изменение PPL относительно narrow
по интерполяции dev NLL составило {100*(time-1):+.3f}%, при равных расчётных FLOP — {100*(flop-1):+.3f}%.</p>""",
           table(['Шаг','Narrow','Matrix_gate','B_tilecall','Δ к narrow','Δ к matrix_gate'],points)]
    probes = [runs/k/'probe.json' for k in ('p_b_tilecall','b_tilecall_long')]
    if all(p.exists() for p in probes):
        values = []
        for p in probes:
            records = read(p)
            if sorted(x['layer'] for x in records)!=list(range(12)):
                raise ValueError(f'Incomplete probe {p}')
            values.append(sum(x['saturation'] for x in records)*100/12)
        out.append(f'<p>На первом батче dev средняя по слоям доля множителей вне [0,02; 1,98] '
                   f'составила {values[0]:.2f}% в конце отдельного пилота и {values[1]:.2f}% в конце длинного запуска. '
                   'Это два отдельных обучения с разными расписаниями LR.</p>')
    return ''.join(out)+'</section>'


def joint(rows, root=None):
    arms = ('bank:matrix','modulation:b_group','tying:c_gud','tying:c_gud_group')
    groups = {}
    for r in rows:
        if (r['steps']==r['requested']==1024 and r['tokens']==8388608 and r['lr']==.00075
                and not r['budget'] and r['seed'] in (170701,170702)):
            group = groups.setdefault(r['seed'],{})
            if r['variant'] in group:
                raise ValueError('Duplicate joint control')
            group[r['variant']] = r['ppl']
    data, effects = [], []
    for seed,g in sorted(groups.items()):
        if not all(k in g for k in arms):
            continue
        a,b,c,d = (g[k] for k in arms)
        effect = math.log(d/c)-math.log(b/a)
        effects.append(effect)
        data.append([seed,*(f'{v:.3f}' for v in [a,b,c,d]),f'{100*(d/b-1):+.3f}%',f'{effect:+.5f}'])
    if not data:
        return ''
    out = ['<section id="joint"><h2>B × C · Перенос четырёх множителей</h2>'
           '<p>На seed 170701 выбрали четыре группы и маску GUDG. На 170702 повторили тот же квартет '
           'без нового отбора. Все запуски длились 1024 шага. Δ PPL сравнивает совместную модель с matrix '
           'с четырьмя группами. Взаимодействие показывает, насколько сильнее меняется NLL от групп на GUDG, '
           'чем на matrix. Отрицательный знак означает большее снижение NLL на GUDG.</p>',
           table(['Seed','Matrix','Matrix + группы','GUDG','GUDG + группы','Δ PPL','Взаимодействие'],data)]
    if min(effects)<0<max(effects):
        out.append('<p><strong>Знак взаимодействия изменился при повторе.</strong> '
                   'Два квартета на разных seed не подтверждают устойчивого преимущества сочетания. '
                   'При переходе от matrix к GUDG ширина меняется с 1024 до 576.</p>')
    g = groups.get(170701,{})
    fixed = ('tying:c_clone','tying:c_clone_group',*arms[2:])
    if all(k in g for k in fixed):
        a,b,c,d = (g[k] for k in fixed)
        out.append(f'<h3>Одинаковая ширина 576 · seed 170701</h3>'
                   f'<p>С четырьмя множителями dev PPL у свободных клонов равна {b:.3f}, '
                   f'у связанных весов GUDG — {d:.3f}. Связывание изменило PPL на {100*(d/b-1):+.3f}%. '
                   'В таблице показано, как меняется вывод при выборе другой базы. '
                   'Взаимодействие выражено как процентное изменение отношения PPL.</p>')
        ci = {}
        if root is not None:
            path = root/'analysis/results/interaction_ci.csv'
            if path.exists():
                with path.open(encoding='utf-8-sig') as f:
                    ci = {(v['mode'],v['runs']):v for v in csv.DictReader(f)}
        options = [('Без модуляции → четыре группы','clone_group',a,c,'p_c_clone','p_c_gud')]
        if 'tying:c_clone_layer' in g and 'tying:c_gud_layer' in g:
            options.append(('Один множитель → четыре группы','clone_group_vs_layer',
                            g['tying:c_clone_layer'],g['tying:c_gud_layer'],'joint_c_clone_layer','joint_c_gud_layer'))
        fixed_data = []
        for title,mode,x,y,base,alt in options:
            ratio = (d/y)/(b/x)
            record = ci.get((mode,'|'.join([base,'joint_c_clone_group',alt,'joint_c_gud_group'])))
            interval = '—'
            if record:
                lo,hi = float(record['lo']),float(record['hi'])
                if not (math.isclose(ratio,float(record['ratio'])) and 0<lo<=hi and
                        int(record['seed'])==170701 and int(record['steps'])==1024):
                    raise ValueError('Inconsistent interaction interval')
                interval = f'{100*(lo-1):+.3f}% … {100*(hi-1):+.3f}%'
                if lo<=1<=hi:
                    interval += ' (включает ноль)'
            fixed_data.append([title,f'{100*(b/x-1):+.3f}%',f'{100*(d/y-1):+.3f}%',
                               f'{100*(ratio-1):+.3f}%',interval])
        out.append(table(['Сравнение','Δ PPL клонов','Δ PPL GUDG','Взаимодействие','95% по документам'],fixed_data))
        if ci:
            out.append('<p>Интервалы для взаимодействия рассчитаны по 10 000 парных выборок из 60 документов dev '
                       'с генератором PCG64 и seed 170717. Они условны на обученных весах.</p>')
    return ''.join(out)+'</section>'


def learning_rates(rows, grid, tuned, mirror=None):
    if not grid and not tuned:
        return ''
    arms = ('narrow','bank:matrix_gate')
    rates = (.0005,.00075,.001)
    runs = {r['run']:r for r in rows}
    cells = {(g['variant'],float(g['lr'])):g for g in grid}
    if len(grid)!=6 or set(cells)!={(v,lr) for v in arms for lr in rates}:
        raise ValueError('Incomplete LR sweep')
    data, chosen = [], []
    for v in arms:
        trials = []
        for lr in rates:
            g = cells[v,lr]
            r = runs[g['run']]
            if (r['variant'],r['lr'],r['seed'],r['steps'],r['requested'],r['tokens'],bool(r['budget'])) != (
                    v,lr,170701,1024,1024,8388608,False) or not (
                    math.isclose(float(g['ppl']),r['ppl']) and math.isclose(float(g['nll']),math.log(r['ppl']))):
                raise ValueError('Inconsistent LR pilot')
            trials.append(r['ppl'])
        best = min(rates,key=lambda lr:(trials[rates.index(lr)],lr!=.00075,lr))
        if any(cells[v,lr]['selected']!=str(lr==best) for lr in rates):
            raise ValueError('Incorrect LR winner')
        chosen.append(best)
        data.append([v,*(f'{p:.3f}' for p in trials),best])
    out = ['<section id="lr"><h2>Подбор скорости обучения</h2><p>Обе модели прошли одну сетку на 1024 шагах с seed 170701. '
           'Для каждой выбрали LR с минимальной dev NLL. В таблице показана dev PPL. '
           'В основном сравнении трёх пар для обеих моделей сохранён LR 0,00075.</p>',
           table(['Модель',*rates,'Выбранный LR'],data)]
    if tuned:
        if len(tuned)!=3 or {t['axis'] for t in tuned}!={'tokens','seconds','flops'}:
            raise ValueError('Incomplete tuned comparison')
        comparisons = []
        for t in tuned:
            a,b = runs[t['base']],runs[t['candidate']]
            ratio = float(t['ppl_ratio'])
            if (a['run']!='n1a' or int(t['seed'])!=170701 or
                [float(t[k]) for k in ('base_lr','candidate_lr')]!=chosen or
                any((r['variant'],r['lr'],r['seed'],r['steps'],r['requested'],bool(r['budget']))!=
                    (v,lr,170701,8192,8192,False) for r,v,lr in zip((a,b),arms,chosen)) or
                not math.isclose(ratio,math.exp(float(t['candidate_nll'])-float(t['base_nll']))) or
                (t['axis']=='tokens' and not math.isclose(ratio,b['ppl']/a['ppl']))):
                raise ValueError('Inconsistent tuned comparison')
            exact = all(float(t[k+'_lo'])==float(t[k+'_hi']) for k in ('base','candidate'))
            comparisons.append([a['run'],b['run'],t['axis'],f"{float(t['cap']):.6g}",
                                'точки' if exact else 'интерполяция',f'{100*(ratio-1):+.3f}%'])
        if mirror is not None:
            ratios = {t['axis']:float(t['ppl_ratio']) for t in tuned}
            for axis,value in zip(('tokens','seconds','flops'),matrix_budget(mirror,a,b)):
                if not math.isclose(ratios[axis],value,rel_tol=1e-10):
                    raise ValueError('Mismatch in tuned trajectory')
            out.append(f'<p>На 8192 шагах dev PPL составила <strong>{b["ppl"]:.5f}</strong> у matrix_gate '
                       f'и {a["ppl"]:.5f} у narrow. Обучение matrix_gate заняло {b["seconds"]:.3f} с, '
                       f'по таймеру тренера вместе с подготовкой и оценкой — {b["wall"]:.3f} с.')
            worker = mirror/'worker.jsonl'
            if worker.exists():
                events = [json.loads(line) for line in worker.read_text(encoding='utf-8-sig').splitlines()
                          if b['run'] in line]
                starts = [r['t'] for r in events if r.get('start',{}).get('id')==b['run']]
                ends = [r['t'] for r in events if r.get('end')==b['run'] and r['code']==0]
                if len(starts)==len(ends)==1:
                    out.append(f' От запуска процесса до его выхода прошло {ends[0]-starts[0]:.3f} с.')
            out.append('</p>')
            if ratios['tokens']<=.95<min(ratios['seconds'],ratios['flops']):
                out.append('<p>Порог снижения PPL на 5% достигнут только при одинаковом числе целей. '
                           'Сопоставление времени и FLOP использует интерполяцию dev NLL при исходном расписании.</p>')
        out.extend(['<p>Отдельная проверка на 8192 шагах повторно использует n1a и тот же seed 170701, '
                    'на котором выбирали LR. Она не добавляет независимую пару.</p>',
                    table(['База','Кандидат','Бюджет','Предел','Метод','Δ PPL'],comparisons)])
    return ''.join(out)+'</section>'


def followup(rows, runs, repeat, timed):
    if not repeat and not timed:
        return ''
    index = {r['run']:r for r in rows}
    out = ['<section><h2>Дополнительные проверки выбранных LR</h2>'
           '<p>Эти проверки добавили после просмотра результата на 170701. Скорости обучения зафиксировали '
           'без нового подбора. У narrow LR 0,00075, у matrix_gate 0,0005. Обе проверки используют уже обученную базу.</p>']
    for records,seed,budget in [(repeat,170702,0),(timed,170701,420)]:
        if not records:
            continue
        t = records[0]
        a,b = index[t['base']],index[t['candidate']]
        if any((r['seed'],r['variant'],r['lr'],r['budget'])!=(seed,v,lr,budget)
               for r,v,lr in [(a,'narrow',.00075),(b,'bank:matrix_gate',.0005)]) or any(
                (int(x['seed']),x['base'],x['candidate'],float(x['base_lr']),float(x['candidate_lr']))!=
                (seed,a['run'],b['run'],.00075,.0005) for x in records):
            raise ValueError('Unexpected follow-up pair')
        ratio = b['ppl']/a['ppl']
        if budget:
            if len(records)!=1 or min(a['seconds'],b['seconds'])<budget:
                raise ValueError('Invalid follow-up time budget')
            expected = dict(target=budget,base_s=a['seconds'],candidate_s=b['seconds'],
                            token_ratio=b['tokens']/a['tokens'],flop_ratio=b['tokens']/a['tokens']*591544320/478224384,
                            base_ppl=a['ppl'],candidate_ppl=b['ppl'],ppl_ratio=ratio)
            if any(not math.isclose(float(t[k]),v) for k,v in expected.items()):
                raise ValueError('Inconsistent tuned time comparison')
            def pct(value):
                return f'{value:+.3f}%'.replace('.',',').replace('-','−')
            interval = ''
            if runs is not None:
                lo,hi = paired_dev_interval(runs,a['run'],b['run'])
                interval = f'Парный 95% интервал по 60 документам dev [{pct(lo)}, {pct(hi)}]. '
                if ratio>.95 and lo<=-5<=hi:
                    interval += 'Порог −5% входит в интервал. По точечной оценке цель не достигнута. '
                interval += '10 000 парных выборок учитывают разброс по документам при фиксированных весах и LR. '
            out.append(f'<h3>420 секунд · один seed {seed}</h3><p>Изменение dev PPL при выбранных LR '
                       f'<strong>{pct(100*(ratio-1))}</strong>. {interval}'
                       'Расписание зависит от времени. Использована прежняя база n_420.</p>')
            if 'm_420' in index:
                original = index['m_420']
                out.append(f'<p>При исходном LR 0,00075 изменение к той же базе было '
                           f'{100*(original["ppl"]/a["ppl"]-1):+.3f}%. Снижение LR до 0,0005 изменило '
                           f'PPL самой matrix_gate на {100*(b["ppl"]/original["ppl"]-1):+.3f}%. '
                           f'Относительно narrow число целей изменилось на {100*(expected["token_ratio"]-1):+.2f}%, '
                           f'расчётное число FLOP на {100*(expected["flop_ratio"]-1):+.2f}%.</p>')
            out.append(table(['Запуск','Шаги','Цели','Обучение, с','Dev PPL'],
                             ([r['run'],r['steps'],r['tokens'],round(r['seconds'],4),round(r['ppl'],4)] for r in (a,b))))
        else:
            if len(records)!=3 or any(r['steps']!=8192 or r['requested']!=8192 for r in (a,b)):
                raise ValueError('Invalid repeat length')
            actual = matrix_budget(runs,a,b)
            ratios = {r['axis']:float(r['ppl_ratio']) for r in records}
            if any(not math.isclose(ratios[k],v) for k,v in zip(('tokens','seconds','flops'),actual)):
                raise ValueError('Invalid repeat curve')
            out.append(f'<h3>8192 шага · seed {seed}</h3><p>Повтор на другом seed с прежней базой n2a. '
                       'Для времени и FLOP использована интерполяция NLL.</p>')
            out.append(table(['База','Кандидат','PPL narrow','PPL matrix_gate','Δ по целям','Δ по времени','Δ по FLOP'],
                             [[a['run'],b['run'],round(a['ppl'],4),round(b['ppl'],4),
                               *(f'{100*(v-1):+.3f}%' for v in actual)]]))
            if actual[0]<=.95<min(actual[1:]):
                out.append('<p>Как и на 170701, снижение PPL превысило 5% только при равном числе целей.</p>')
        if runs is not None and not budget:
            lo,hi = paired_dev_interval(runs,a['run'],b['run'])
            out.append(f'<p>95% интервал для измеренной разницы PPL в конце обучения '
                       f'[{lo:+.4f}%, {hi:+.4f}%] рассчитан по 10 000 парных выборок из 60 документов dev. '
                       'Он не учитывает разброс между seed или неопределённость выбора LR.</p>')
    return ''.join(out)+'</section>'


def diagnostics(root, rows, runs=None):
    runs = runs or root/'runs'
    out = []
    def section(title, note, head, data):
        if data:
            body = table(head,data)
            if len(data)>25:
                body = f'<details><summary>Все строки ({len(data)})</summary>{body}</details>'
            out.extend(['<section><h2>',title,'</h2><p>',note,'</p>',body,'</section>'])

    points = []
    for path in sorted(runs.glob('*/dev_[0-9]*.json')):
        folder = path.parent
        args = read(folder/'args.json')
        if args['dev_docs']:
            continue
        step = int(path.stem[4:])
        points.append([folder.name,args['variant'],args['seed'],step,args['steps'],
                       round(dev_ppl(read(path)),4)])
    section('Промежуточные оценки', 'Срезы dev до окончания обучения. Каждый запуск показан отдельно. В границу Парето эти точки не входят.',
            ['Запуск','Вариант','Seed','Шаг','План','Dev PPL'],sorted(points,key=lambda p:(p[0],p[3])))

    def records(name):
        path = root/'analysis'/name
        if name in ('matched.csv','interactions.csv','lr_grid.csv','tuned_dev.csv','tuned_repeat_dev.csv','tuned_time_dev.csv','timers.csv') and (path.parent/'results'/name).exists():
            path = path.parent/'results'/name
        if path.exists():
            with path.open(encoding='utf-8-sig') as stream:
                yield from csv.DictReader(stream)

    elapsed = process_times(runs,rows,records('timers.csv'))
    section('Три измерения времени','Время процесса включает запуск и выход. Время тренера включает подготовку и оценку. '
            'Чистое время обучения исключает оценку dev. В последнем столбце из времени процесса вычтено время обучения.',
            ['Запуск','Обучение, с','Тренер, с','Процесс, с','Вне обучения, с'],
            [[r['run'],round(r['seconds'],3),round(r['wall'],3) if r['wall'] else '—',
              round(elapsed[r['run']],3),round(elapsed[r['run']]-r['seconds'],3)] for r in rows if r['run'] in elapsed])
    contrasts = list(interactions(rows,records('interactions.csv')))
    if contrasts:
        out.append('<section><h2>Как меняется эффект модуляции</h2>'
                   '<p>В каждой паре Δ — изменение dev NLL после добавления модуляции. '
                   'В сравнениях group_vs_layer один множитель заменяют четырьмя. '
                   'Взаимодействие равно Δ второй пары минус Δ первой. Отрицательное значение означает '
                   'дополнительное снижение NLL во второй паре. В процентах показано изменение отношения PPL.</p>')
        for fixed,label in [(True,'Одинаковая ширина FFN · клоны и связанные веса'),
                            (False,'Ширина FFN меняется вместе со схемой связывания')]:
            subset = [r for r in contrasts if (r[2]=='576')==fixed]
            if subset:
                out.extend(['<h3>',label,'</h3>',table(
                    ['Seed','Шаги','Ширина','Сравнение','Δ₁','Δ₂','Δ₂ − Δ₁','Отн. PPL','Пара 1','Пара 2'],subset)])
        out.append('</section>')

    matches = []
    names = {r['run'] for r in rows}
    for m in records('matched.csv'):
        if not {m['base'],m['candidate']} <= names:
            raise ValueError('Unknown run in matched.csv')
        exact = all(m[k+'_lo']==m[k+'_hi'] for k in ('base','candidate'))
        matches.append([m['base'],m['candidate'],m['axis'],f"{float(m['cap']):.6g}",
                        'точки' if exact else 'интерполяция',f"{100*(float(m['ppl_ratio'])-1):+.3f}%"])
    section('Одинаковый бюджет', 'Сравнение с narrow в последней общей точке по числу целей, секундам обучения или расчётным FLOP. Между замерами линейно интерполируется dev NLL. Отрицательная Δ PPL означает преимущество кандидата.',
            ['База','Кандидат','Бюджет','Предел','Метод','Δ PPL'], matches)

    probes = []
    for run in sorted(names):
        path = runs/run/'probe.json'
        if path.exists():
            for item in read(path):
                probes.append([run,item['mode'],item['layer']+1,*(
                    round(item[k],5) if k in item else '—' for k in
                    ('mean','std','token_sd','saturation','scale_rms_delta','bias_rms'))])
    section('B · Модуляция по слоям','Первый батч dev. Для множителей показаны среднее, стандартное отклонение, среднее по группам отклонение по токенам и доля значений вне [0,02; 1,98]. Для аффинных преобразований показаны среднеквадратичные изменения масштаба и сдвиги.',
            ['Запуск','Режим','Слой','Среднее','σ','σ токенов','Доля','RMS Δ','RMS сдвига'], probes)

    def tying_records():
        paths = [runs/r['run']/'tying.jsonl' for r in rows
                 if r.get('variant','').startswith('tying:') and (runs/r['run']/'tying.jsonl').is_file()]
        if paths:
            from tying.summarize import rows as summarize
            for path in paths:
                yield from summarize(path)
        else:
            yield from records('tying.csv')

    events = list(tying_records())
    cosines = {x['role']:float(x['weight_cos']) for x in events
               if x['variant']=='c_clone' and x['source'].startswith('p_c_clone/') and int(x['step'])==1024}
    by_run = {r['run']:r['ppl'] for r in rows}
    if set(cosines)==set('GUD') and all('p_c_'+k in by_run for k in ['clone','g','u','d']):
        comparison = [[k, f'{cosines[k]:.3f}', f"{100*(by_run['p_c_'+k.lower()]/by_run['p_c_clone']-1):+.3f}%"]
                      for k in 'GUD']
        section('C · Расхождение свободных копий',
                'На шаге 1024 сильнее всего разошлись копии D. При этом связывание D повысило PPL меньше, чем связывание U. '
                'На этом seed степень расхождения копий не объясняет штраф за связывание. Косинусы усреднены по четырём парам слоёв.',
                ['Проекция','Косинус весов в c_clone','Δ PPL к c_clone при связывании'],comparison)
    gradients = [[r['source'],r['variant'],r['step'],r['role'],'да' if int(r['tied']) else 'нет',
                  r['pairs'],round(float(r['grad_cos']),5),r['negative'],round(float(r['weight_cos']),5)]
                 for r in events]
    section('C · Совпадение направлений градиентов','Средние косинусы по парам слоёв для каждой проекции. Отрицательный косинус означает противоположные составляющие градиентов в этом измерении.',
            ['Источник','Вариант','Шаг','Роль','Общие веса','Пар','cos градиентов','Из них < 0','cos весов'],gradients)

    timings = []
    smoke = []
    for path in sorted([*runs.glob('bench*.jsonl'), *runs.glob('bsmoke*.jsonl')]):
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            row = json.loads(line)
            if row['kind'] not in ('summary','excluded'):
                continue
            values = ['исключено','—','—','—','—']
            if row['kind']=='summary':
                mid,lo,hi = row['ratio']
                values = [row['blocks'] if row['complete'] else f"{row['blocks']} (часть)",
                          round(row['A'][0]),round(row['B'][0]),f'{mid:.3f}',f'{lo:.3f} … {hi:.3f}']
            if 'smoke' in path.stem or row.get('blocks') == 1:
                smoke.append([path.name,*(row[k] for k in ('mode','precision','batch','A_path','B_path')),*values[:-1]])
                continue
            timings.append([path.name,*(row[k] for k in ('mode','precision','batch','A_path','B_path')),*values])
    section('D · Скорость одного графа','Медианы пропускной способности и отношения B/A по блокам ABBA после прогрева. Интервал 95% получен повторной выборкой блоков. Порог ускорения на 20% соответствует B/A = 1,20.',
            ['Лог','Режим','Тип','Батч','A','B','Блоки','A ток/с','B ток/с','B/A','95%'],timings)
    section('D · Пробный запуск','Проверка работоспособности. Один блок ABBA не позволяет оценить разброс или подтвердить ускорение на 20%.',
            ['Лог','Режим','Тип','Батч','A','B','Блоки','A ток/с','B ток/с','B/A'],smoke)
    return ''.join(out)


def timed_pair(rows, root=None, runs=None):
    index = {r['run']:r for r in rows}
    if not {'n_420','m_420'} <= index.keys():
        return ''
    n,m = index['n_420'],index['m_420']
    for r,variant in [(n,'narrow'),(m,'bank:matrix_gate')]:
        if (r['variant'],r['seed'],r['lr'],r['budget'],r['tokens']) != (
                variant,170701,.00075,420,r['steps']*8192) or r['seconds']<420:
            raise ValueError('Invalid timed comparison')
    interval = ''
    if runs is not None:
        lo,hi = paired_dev_interval(runs,n['run'],m['run'])
        interval = (f'95% интервал по документам [{lo:+.4f}%, {hi:+.4f}%] получен из 10 000 парных '
                    'выборок 60 документов dev. Он не учитывает разброс между seed.')
    token_ratio = m['tokens']/n['tokens']
    flop_ratio = token_ratio*591544320/478224384
    if root is not None:
        path = root/'analysis/results/fixed_time_dev.csv'
        if path.exists() and path.stat().st_size:
            with path.open(encoding='utf-8-sig') as f:
                record, = csv.DictReader(f)
            expected = dict(seed=n['seed'],lr=n['lr'],target=420,base_s=n['seconds'],candidate_s=m['seconds'],
                            base_ppl=n['ppl'],candidate_ppl=m['ppl'],ppl_ratio=m['ppl']/n['ppl'],
                            token_ratio=token_ratio,flop_ratio=flop_ratio)
            if (record['base'],record['candidate'])!=('n_420','m_420') or not all(
                    math.isclose(float(record[k]),v,rel_tol=1e-10) for k,v in expected.items()):
                raise ValueError('Inconsistent fixed_time_dev.csv')
    return (f"""<section id="time"><h2>Две тренировки по 420 секунд</h2>
<p>При одинаковом бюджете обучения matrix_gate обработал на {100*(1-m['tokens']/n['tokens']):.2f}% меньше целей.
Суммарное расчётное число FLOP изменилось на {100*(flop_ratio-1):+.2f}%.
Изменение dev PPL относительно narrow составило <strong>{100*(m['ppl']/n['ppl']-1):+.3f}%</strong>.
Обе модели обучались с нуля на одном seed 170701 с пиковым LR 0,00075. {interval}</p>
<p>Расписание LR зависело от доли прошедшего времени. После каждого шага тренер синхронизировал GPU
и останавливался при достижении лимита. В таблице приведены конечные замеры без интерполяции.
В лимит входит обучение, итоговая оценка dev учитывается только в полном времени.</p>"""+
            table(['Вариант','Шаги','Цели','Обучение, с','Сверх лимита, мс','Всего, с','Dev PPL'],
                  ([r['variant'],r['steps'],r['tokens'],f"{r['seconds']:.4f}",
                    f"{1000*(r['seconds']-420):.2f}",f"{r['wall']:.3f}",f"{r['ppl']:.4f}"] for r in (n,m)))+
            '</section>')


def decomposition(rows, runs=None, root=None):
    arms = ('narrow','bank:matrix','bank:matrix_gate')
    by_seed = {}
    for r in rows:
        if (r['variant'] in arms and r['seed'] in (170701,170702,170703) and
            r['steps']==r['requested']==8192 and r['lr']==.00075 and
            not r['budget'] and r['tokens']==67108864):
            group = by_seed.setdefault(r['seed'],{})
            if r['variant'] in group:
                raise ValueError('Duplicate long-run arm')
            group[r['variant']] = r
    pairs = [(seed,*(g[k]['ppl'] for k in arms)) for seed,g in sorted(by_seed.items()) if all(k in g for k in arms)]
    if not pairs:
        return ''
    def line(label,n,m,mg):
        return [label,f'{n:.4f}',f'{m:.4f}',f'{mg:.4f}',
                *(f'{100*(v-1):+.3f}%' for v in (m/n,mg/m,mg/n))]
    data = [line(*p) for p in pairs]
    if len(pairs)>1:
        data.append(line('Среднее геом.',*(geometric_mean(col) for col in list(zip(*pairs))[1:])))
    extra = ''
    if runs is not None:
        values = [(seed,*matrix_budget(runs,by_seed[seed]['narrow'],by_seed[seed]['bank:matrix']))
                  for seed,*_ in pairs]
        means = [geometric_mean(v) for v in list(zip(*values))[1:]]
        path = root/'analysis/results/ungated_dev.csv'
        if path.exists() and path.stat().st_size:
            with path.open(encoding='utf-8-sig') as f:
                ratios = {r['axis']:float(r['ppl_ratio']) for r in csv.DictReader(f)}
            if any(not math.isclose(ratios[k],v,rel_tol=1e-10)
                   for k,v in zip(('tokens','seconds','flops'),means)):
                raise ValueError('Stale ungated_dev.csv')
        if len(values)>1:
            values.append(('Среднее геом.',*means))
        extra = ('<h3>Matrix против narrow без множителя</h3>'
                 '<p>Изменение dev PPL относительно narrow при трёх ограничениях. Время и FLOP сопоставлены '
                 'линейной интерполяцией NLL между соседними замерами matrix при исходном расписании LR. '
                 'Расчётная стоимость одной цели — 591 470 592 FLOP у matrix и 478 224 384 у narrow.</p>'+
                 table(['Seed','Равные цели','Равное время','Равные FLOP'],
                       ([seed,*(f'{100*(v-1):+.3f}%' for v in ratios)] for seed,*ratios in values)))
    return (f'<section><h2>Что даёт банк без множителя</h2><p>Число совпадающих seed — {len(pairs)}. '
            'После 8192 шагов при LR 0,00075 сначала сравниваем matrix и narrow без множителя, '
            'затем добавляем множитель к matrix. Отношения PPL на этих двух переходах перемножаются и дают '
            'отношение matrix_gate к narrow. Первый переход учитывает одновременно изменение ширины и разделение весов.</p>'+
            table(['Seed','Narrow','Matrix','Matrix_gate','Банк без gate','Gate в matrix','Итого к narrow'],data)+extra+'</section>')


def gate_dynamics(curves, root=None):
    curves = list(curves)
    if not curves:
        return ''
    out = ['<section id="gate"><h2>Что меняет множитель в ходе обучения</h2>',
           f'<p>Число seed с полным набором четырёх запусков — {len(curves)}. Сравниваем каждую архитектуру со своей версией без множителя при LR 0,00075. '
           'У самостоятельного пилота на 1024 шага и длинного запуска на 8192 шага разные расписания LR. На графике шаг 1024 — промежуточный замер длинного запуска. Пилот на этом шаге уже завершён.</p>']
    scale = [point for _,series in curves for point in series]
    if len(curves)>1:
        ends = [(seed,*series[-1][1:]) for seed,series in curves]
        means = [100*(geometric_mean(1+v/100 for v in col)-1) for col in list(zip(*ends))[1:]]
        if all(min(col)<0<max(col) for col in list(zip(*ends))[1:]):
            out.append('<p><strong>В обеих архитектурах знак эффекта к концу обучения зависит от seed.</strong> '
                       'Графики используют одну шкалу. В таблице приведены изменения PPL на шаге 8192.</p>')
        out.append(table(['Seed','Δ PPL narrow','Δ PPL matrix'],
                         ([seed,f'{a:+.3f}%',f'{b:+.3f}%'] for seed,a,b in ends+[('Среднее геом.',*means)])))
    if root and len(curves)==3 and (root/'bank/intervals.csv').exists():
        labels = {'narrow_gate_effect_pct':'Множитель в narrow','matrix_gate_effect_pct':'Множитель в matrix',
                  'matrix_vs_narrow_pct':'Matrix к narrow без множителя',
                  'matrix_gate_vs_narrow_gate_pct':'Matrix к narrow с множителем',
                  'gate_interaction_pct':'Взаимодействие'}
        with (root/'bank/intervals.csv').open(encoding='utf-8-sig') as stream:
            stats = {r['contrast']:r for r in csv.DictReader(stream)}
        for key,avg in zip(labels,means):
            if not math.isclose(float(stats[key]['pooled_pct']),avg,abs_tol=1e-9):
                raise ValueError('Inconsistent gate interval table')
        out.append('<p>На шаге 8192 оба интервала для эффекта множителя включают ноль. '
                   'Устойчивого улучшения на трёх seed не видно. Интервалы рассчитаны по 10 000 парных выборок '
                   'документов при фиксированных весах. Последняя колонка показывает разброс между seed.</p>')
        out.append(table(['Сравнение','Δ PPL','95% по документам','σ между seed, п. п.'],
                         ([label,f"{float(stats[key]['pooled_pct']):+.3f}%",
                           f"{float(stats[key]['low_pct']):+.3f}% … {float(stats[key]['high_pct']):+.3f}%",
                           f"{float(stats[key]['sd_seed_pp']):.3f}"] for key,label in labels.items())))
    for seed,points in curves:
        _,n,m = points[-1]
        out.append(f'<h3>Seed {seed}</h3>')
        if all(a<0 and b<0 for _,a,b in points[:3]) and all(a>0 and b>0 for _,a,b in points[3:]):
            out.append('<p>У обеих моделей знак эффекта сменился между замерами на шагах 3072 и 4096. '
                       f'На шаге 8192 множитель повысил dev PPL на {n:.3f}% у narrow и на {m:.3f}% у matrix.</p>')
        elif all(a<0 and b<0 for _,a,b in points):
            out.append('<p>На всех восьми замерах множитель снижал dev PPL у обеих моделей. '
                       f'На шаге 8192 снижение составило {-n:.3f}% у narrow и {-m:.3f}% у matrix.</p>')
        elif n*m<0:
            out.append(f'<p>На шаге 8192 эффекты различались по знаку. Изменение dev PPL у narrow '
                       f'составило {n:+.3f}%, у matrix {m:+.3f}%.</p>')
        out.extend([gate_chart(points,scale),'<details><summary>Значения по шагам</summary>',
                    table(['Шаг','Δ PPL narrow','Δ PPL matrix'],
                          ([s,f'{a:+.3f}%',f'{b:+.3f}%'] for s,a,b in points)),'</details>'])
    return ''.join(out)+'</section>'


def summary(pairs):
    if not pairs:
        return ''
    means = [geometric_mean(column) for column in list(zip(*pairs))[1:]]
    def fmt(label,n,m,*ratios):
        return [label,f'{n:.3f}',f'{m:.3f}',*(f'{100*(x-1):+.2f}%' for x in ratios)]
    data = [fmt(*p) for p in pairs]+[fmt('Среднее геом.',*means)]
    return f"""<section id="dev"><h2>Три пары на dev</h2>
<p>У matrix_gate при 67 108 864 целях изменение PPL относительно narrow составляет
<strong>{100*(means[2]-1):+.2f}%</strong>.
При равном времени обучения оценка меняется до <strong>{100*(means[3]-1):+.2f}%</strong>,
при равном числе расчётных FLOP до <strong>{100*(means[4]-1):+.2f}%</strong>.</p>"""+table(
        ['Seed','Narrow PPL','Matrix_gate PPL','Δ PPL · цели','Δ PPL · время','Δ PPL · FLOP','Δ времени · цели'],data)+"""
<p>Первые два значения PPL измерены после 8192 шагов. Для двух других бюджетов мы взяли конечную точку narrow
и линейно интерполировали dev NLL matrix_gate между шагами 6144 и 7168. Расписание LR осталось рассчитанным
на 8192 шага. Отдельные тренировки с ограничением времени отвечают на другой вопрос.
В последнем столбце сравнивается длительность обучения разных моделей. Скорость исполнения одного графа проверяется отдельно в D.</p></section>"""


def dev_intervals(path, pairs):
    if not path.exists() or not pairs:
        return ''
    expected = {str(p[0]):p[3] for p in pairs}
    expected['all'] = geometric_mean(expected.values())
    data = []
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if (r['split'],r['baseline'],r['candidate']) != ('dev','narrow','matrix+gate'):
                continue
            ratio = expected.pop(r['seed'])
            delta,lo,hi = (float(r[k]) for k in ('delta_pct','lo_pct','hi_pct'))
            if not (abs(delta-100*(ratio-1))<1e-8 and lo<=hi):
                raise ValueError('Inconsistent dev interval')
            sd = r['seed_sd_pct']
            data.append(['Все' if r['seed']=='all' else r['seed'],f'{delta:+.3f}%',
                         f'{lo:+.3f}% … {hi:+.3f}%',f'{float(sd):.3f}' if sd else '—'])
    if expected:
        raise ValueError('Missing primary dev interval')
    return ('<section><h2>Разброс оценок на dev</h2><p>При равном числе целей парные интервалы по 60 документам описывают неопределённость при фиксированных весах. Последний столбец показывает стандартное отклонение изменения PPL между тремя seed в процентных пунктах.</p>'+
            table(['Seed','Δ PPL','95% по документам','σ между seed, п. п.'],data)+'</section>')


def execution(runs):
    from report.abba import verify, PAIRS, LIMITS
    path = runs/'bench.jsonl'
    evidence = verify(path) if path.exists() else None
    if not evidence:
        return ''
    stats,maxima = evidence
    def change(mode,batch,precision):
        mid,lo,hi = stats[mode,batch,precision,*PAIRS[0]]
        return f'{100*(mid-1):+.3f}% [{100*(lo-1):+.3f}, {100*(hi-1):+.3f}]'
    verdict = 'достигнута' if stats['train',16,'bf16',*PAIRS[0]][0]>=1.20 else 'не достигнута'
    return (f"""<section id="gpu"><h2>D · Что даёт отказ от копирования матриц</h2>
<p>В основном сравнении при обучении BF16 с батчем 16 изменение скорости составило
<strong>{change('train',16,'bf16')}</strong>. Цель +20% {verdict}.
При батче 1 результат составил {change('train',1,'bf16')}.</p>
<p>Обе реализации matrix_gate используют CUDA Graph. В stock+graph слой собирает матрицы по индексам
и объединяет G и U в одно матричное умножение. В views+graph он обращается к тем же весам без копирования
и вычисляет G и U отдельно. Замеры проводились на синтетических токенах и одинаковых начальных весах.</p>
<p>Изменение скорости в процентах и 95% интервал по семи блокам ABBA. В каждом блоке
отношение средних скоростей B и A пересчитано из длительности и числа токенов. Интервалы характеризуют
разброс на одном GPU. Prefill обрабатывает 512 токенов, decode повторяет один шаг с префиксом из 511 токенов.</p>"""+
            table(['Режим','Батч','BF16','FP32'],
                  ([mode,batch,change(mode,batch,'bf16'),change(mode,batch,'fp32')]
                   for mode in ('train','prefill','decode') for batch in (16,1)))+
            """<details><summary>Проверка численной эквивалентности</summary>
<p>Все 72 проверки прошли. В таблице приведены максимальные относительные ошибки L2 и допуски.
Градиенты и изменение весов после шага AdamW проверялись только при обучении.
Согласие одного шага не гарантирует совпадения траекторий обучения.</p>"""+
            table(['Тип','Логиты','Градиенты','Изменение весов'],
                  ([p,*[f'{maxima[p,k]:.5g} / {lim:g}' for k,lim in zip(('logits','grad','delta'),limits)]]
                   for p,limits in LIMITS.items()))+'</details></section>')


def supplementary(runs):
    from report.abba import verify, PAIRS
    out = []
    def checked(path):
        lines = path.read_bytes().splitlines()
        if not lines or not lines[-1].rstrip().endswith(b'}') or json.loads(lines[-1]).get('kind')!='end':
            out.append(f'<p>Журнал {escape(path.stem)} исключён из таблицы. Нет завершённой записи end.</p>')
            return None
        events = [json.loads(line) for line in lines]
        partial = [r for r in events if r['kind']=='summary' and r['complete'] is False]
        if partial:
            planned = int(events[0]['args']['blocks'])
            for r in partial:
                fields = ('mode','precision','batch','A_path','B_path')
                observed = sum(e['kind']=='abba' and all(e[k]==r[k] for k in fields) for e in events)
                if not observed==r['blocks']<planned:
                    raise ValueError('Inconsistent partial benchmark')
                out.append(f'<p>Журнал {escape(path.stem)} исключён из таблицы. '
                           f'Неполная серия {escape(r["mode"])} {escape(r["precision"])} B{int(r["batch"])} '
                           f'содержит {observed} из {planned} блоков ABBA '
                           f'при лимите {int(events[0]["args"]["seconds"])} с (complete=false).</p>')
            return None
        return verify(path)

    repeat = runs/'repeat16.jsonl'
    result = checked(repeat) if repeat.exists() else None
    if result:
        mid,lo,hi = result[0]['train',16,'bf16',*PAIRS[0]]
        out.append(f'<p>В дополнительном повторе stock+graph → views+graph при обучении BF16 с батчем 16 '
                   f'по 21 блоку ABBA изменение скорости составило <strong>{100*(mid-1):+.3f}%</strong> '
                   f'с интервалом 95% [{100*(lo-1):+.3f}%, {100*(hi-1):+.3f}%]. '
                   'Повтор показан отдельно от семи исходных блоков.</p>')
    dispatch = runs/'dispatch.jsonl'
    if dispatch.exists():
        entries = [json.loads(line) for line in dispatch.read_text(encoding='utf-8-sig').splitlines()]
        expected = {(m,b,p) for m in ('train','prefill','decode') for b in (1,16) for p in ('bf16','fp32')}
        if len(entries)==12 and {(x['mode'],x['batch'],x['precision']) for x in entries}==expected:
            count = sum(x.get('choice')=='EFFICIENT_ATTENTION' for x in entries)
            def finite(backend, precision=None):
                return sum(x.get(backend)=='finite' for x in entries if precision is None or x['precision']==precision)
            unavailable = sum('No available kernel' in x.get('FLASH_ATTENTION','') for x in entries)
            out.append(f'<p>В диагностике SDPA селектор PyTorch указал EFFICIENT_ATTENTION в {count} из 12 конфигураций. '
                       f'При принудительном выборе конечные значения получены для EFFICIENT_ATTENTION в {finite("EFFICIENT_ATTENTION")} из 12 '
                       f'и для MATH в {finite("MATH")} из 12 конфигураций. Для cuDNN результат составил '
                       f'{finite("CUDNN_ATTENTION","bf16")} из 6 в BF16 и {finite("CUDNN_ATTENTION","fp32")} из 6 в FP32. '
                       f'Ядро FLASH_ATTENTION было недоступно в {unavailable} из 12 конфигураций. '
                       'Проверка воспроизводит формы и расположение тензоров в памяти. Время отдельных ядер не измерялось.</p>')
    supplemental,train16 = [],{}
    for path in sorted([*runs.glob('extra*.jsonl'),*runs.glob('repeat*.jsonl')]):
        if path==repeat:
            continue
        result = checked(path)
        if result:
            for (mode,batch,precision,a,b),(mid,lo,hi) in result[0].items():
                if path.stem.startswith('extra') and mode=='train' and batch==16 and a=='stock+graph' and b=='fusion+graph':
                    train16[precision] = mid
                supplemental.append([path.stem,mode,batch,precision,a,b,
                                     f'{100*(mid-1):+.3f}%',f'{100*(lo-1):+.3f}% … {100*(hi-1):+.3f}%'])
    if supplemental:
        out.append('<p>Дополнительные проверки CUDA Graph приведены по отдельным журналам. '
                   'В fusion+graph проекция множителя включена в матричное умножение G и U. '
                   'Каждая строка показывает медианное изменение скорости относительно указанной базы.</p>')
        if 'bf16' in train16 and 'fp32' in train16:
            out.append(f'<p>В серии extra при обучении с батчем 16 переход от stock+graph к fusion+graph изменил скорость '
                       f'на <strong>{100*(train16["bf16"]-1):+.3f}% в BF16</strong> и '
                       f'<strong>{100*(train16["fp32"]-1):+.3f}% в FP32</strong>. '
                       'В таблице для extra приведены результаты по семи блокам ABBA, для полных повторов repeat по 21. Повторы не объединялись.</p>')
        out.append('<details><summary>Дополнительные сравнения по журналам</summary>'+
                   table(['Лог','Режим','Батч','Тип','База','Кандидат','Изменение','95% по блокам'],supplemental)+
                   '</details>')
    return '<section><h2>D · Дополнительные проверки</h2>'+''.join(out)+'</section>' if out else ''


def final_section(path):
    if not path.exists():
        return ''
    with path.open(encoding='utf-8-sig') as stream:
        records = [r for r in csv.DictReader(stream) if r['split']=='sealed' and
                   (r['baseline'],r['candidate'])==('narrow','matrix+gate')]
    if not records:
        return ''
    seeds = ['170701','170702','170703','all']
    if sorted(r['seed'] for r in records)!=seeds:
        raise ValueError('Missing or repeated final seed')
    data = []
    values = []
    for r in sorted(records,key=lambda x:x['seed']):
        pooled = r['seed']=='all'
        n,m,delta,lo,hi = (float(r[k]) for k in ('ppl_base','ppl_candidate','delta_pct','lo_pct','hi_pct'))
        if (int(r['docs'])!=128 or int(r['tokens'])!=690241*(3 if pooled else 1) or
            not (n>=1 and m>=1 and math.isfinite(lo) and math.isfinite(hi) and lo<=hi and
                 math.isclose(delta,100*(m/n-1),abs_tol=1e-9))):
            raise ValueError('Invalid sealed comparison')
        if pooled:
            if any(not math.isclose(x,geometric_mean(col)) for x,col in zip((n,m),zip(*values))):
                raise ValueError('Inconsistent pooled PPL')
            sd = float(r['seed_sd_pct'])
        else:
            values.append((n,m))
        data.append(['Все' if pooled else r['seed'],f'{n:.4f}',f'{m:.4f}',f'{delta:+.3f}%',
                     f'{lo:+.3f}% … {hi:+.3f}%'])
    return (f'<section><h2>Повторная проверка на закрытой части XVI</h2>'
            f'<p>Для трёх основных пар при LR 0,00075 изменение PPL составило <strong>{delta:+.3f}%</strong>. '
            f'Стандартное отклонение между seed — {sd:.3f} п. п.</p>'
            '<p>Формальный критерий −5% означает снижение PPL относительно настроенного narrow при равном времени обучения. '
            'На закрытой части XVI сравнивали модели при равном числе целей и общем LR. '
            'Сравнение при равном времени с подобранными LR проведено только на dev.</p>'
            '<p>Эти 128 документов уже использовались в XVI. Каждая модель оценена по 690 241 цели. '
            'Общая PPL вычислена по сумме потерь и числу целей. Парные интервалы по документам '
            'характеризуют неопределённость при фиксированных обученных весах.</p>'+
            table(['Seed','Narrow','Matrix_gate','Δ PPL','95% по документам'],data)+'</section>')


def tuning_section(root, rows, runs):
    def load(name):
        path = root/'analysis/results'/name
        if not path.exists():
            return []
        with path.open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))
    return (learning_rates(rows,load('lr_grid.csv'),load('tuned_dev.csv'),runs)+
            followup(rows,runs,load('tuned_repeat_dev.csv'),load('tuned_time_dev.csv')))


def history(runs):
    path = runs/'timeline.csv'
    if not path.exists():
        return ''
    with path.open(encoding='utf-8-sig') as stream:
        events = list(csv.DictReader(stream))
    if not events:
        return ''
    out = ['<section><h2>Хронология и проверка результатов</h2>']
    if (runs/'stop.json').is_file():
        from datetime import datetime
        stop = read(runs/'stop.json')
        latest = max(datetime.fromisoformat(r['end']) for r in events)
        sent,observed = [datetime.fromisoformat(stop[k].replace('Z','+00:00')) for k in ('stopUtc','observedUtc')]
        if not latest<=sent<=observed or stop['liveExperimentPids']!=[] or not stop['latest']['idle']:
            raise ValueError('Inconsistent final process state')
        out.append(f'<p>Последний процесс эксперимента завершился в {latest:%H:%M:%S} UTC. '
                   f'Оператор отправил STOP в {sent:%H:%M:%S} UTC. При проверке в {observed:%H:%M:%S} UTC '
                   'активных процессов эксперимента не осталось.</p>')
    failures = {r['run'] for r in events if r['exit_code']!='0'}
    if {'n1','n2','n3'}<=failures:
        out.append('<p>Первые три запуска narrow завершились в конструкторе до начала обучения. '
                   'После исправления n1a, n2a и n3a обучили с нуля.</p>')
    if 'evalsmoke' in failures:
        out.append('<p>Первую передачу архивированных весов n1a через стандартный ввод остановили до оценки. '
                   'После переноса файла с проверкой SHA-256 повторная загрузка воспроизвела результат dev.</p>')
    if (runs/'sealed-started.json').is_file() and (runs/'freeze.json').is_file():
        sha = read(runs/'sealed-started.json')['manifest_sha256']
        if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Invalid freeze digest')
        out.append(f'<p>В одноразовом маркере оценки указан SHA-256 манифеста <code>{sha}</code>.</p>')
    out.append('<details><summary>Процессы в порядке запуска · время UTC</summary>')
    out.append(table(['Запуск','Начало','Конец','Процесс, с','Мин. свободно, ГиБ','Код выхода'],
                     ([r['run'],r['start'][:19].replace('T',' '),r['end'][:19].replace('T',' '),
                       r['process_s'],r['min_free_gib'],r['exit_code']] for r in events)))
    return ''.join(out)+'</details></section>'


def render(root, runs=None):
    runs = runs or root/'runs'
    rows = list(completed(runs))
    pairs = primary(runs, rows)
    final = final_section(root/'eval/paired.csv')
    body = ['<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>Neural Mosaic XVII</title><style>',STYLE,'</style><main>',
            '<header><small>NEURAL MOSAIC  /  XVII  ·  RTX 5070 Ti</small><h1>Общий банк матриц<br>и свой множитель<br>на каждом слое</h1>',
            '<p>Сохраняется ли преимущество индивидуальной модуляции после 67 миллионов целей обучения?</p></header>',
            '<nav aria-label="Разделы">'+''.join(f'<a href="#{k}">{label}</a>' for k,label in [
                ('dev','Основные пары'),('time','420 секунд'),('lr','Подбор LR'),('gate','Динамика'),
                ('gpu','Скорость GPU'),('bank','Схема FFN'),('joint','B × C'),('all','Все запуски')])+'</nav>' if final else '',
            final or '<p>Промежуточный срез. Выбор только по dev. Закрытая часть XVI уже использовалась в предыдущей работе.</p>',
            summary(pairs), dev_intervals(root/'eval/dev_train.csv', pairs), timed_pair(rows, root, runs), tuning_section(root, rows, runs), decomposition(rows, runs, root), gate_dynamics(gate_curves(runs, rows), root), execution(runs), supplementary(runs), physical(), pilots(rows), long_b(rows, runs), joint(rows, root), experiments(rows), diagnostics(root, rows, runs), history(runs)]
    return ''.join(body)+'</main></html>\n'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--runs', type=Path, help='External log mirror')
    p.add_argument('--out', type=Path, default=Path('REPORT-MOSAIC-17.html'))
    a = p.parse_args()
    a.out.write_text(render(a.root, a.runs), encoding='utf-8', newline='\n')
