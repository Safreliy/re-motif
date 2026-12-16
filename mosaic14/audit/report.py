"""Generate the self-contained Russian XIV report from verified logs."""
import argparse
import json
import math
from html import escape
from pathlib import Path

if __package__:
    from .campaign import audit_seal, campaign, registered_tuning, roster
    from .paired import read_run, paired, TRAIN_POSITIONS
    from .capacity import capacity_table
    from .probes import probe_section, dev_interventions
    from .state import state_section
    from .residuals import residual_section
    from .inference import kv_section
    from .extra import extra_wall, combo_section, reserve_pairs
    from .cohort import groups, compare, overview, sensitivity, seed_deltas, control_matrix, MAIN, best, tuned_index, ELIGIBLE
    from .stages import pilots, selection, cross
    from .curves import charts, training_charts, first_hits
    from .telemetry import section
    from .diagnostics import diagnostics, full_probe
else:
    from campaign import audit_seal, campaign, registered_tuning, roster
    from paired import read_run, paired, TRAIN_POSITIONS
    from capacity import capacity_table
    from probes import probe_section, dev_interventions
    from state import state_section
    from residuals import residual_section
    from inference import kv_section
    from extra import extra_wall, combo_section, reserve_pairs
    from cohort import groups, compare, overview, sensitivity, seed_deltas, control_matrix, MAIN, best, tuned_index, ELIGIBLE
    from stages import pilots, selection, cross
    from curves import charts, training_charts, first_hits
    from telemetry import section
    from diagnostics import diagnostics, full_probe

HERE = Path(__file__).resolve().parent
COLORS = ['#0e6870', '#9e4120', '#7252a0', '#7f315d', '#2561aa', '#475d23', '#894e16', '#35425d']


def table(header, rows):
    cells = ''.join(f'<th scope="col">{escape(h)}</th>' for h in header)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in row) + '</tr>'
                   for row in rows)
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


def graph(title, routes):
    def port(i):
        return f'<button data-id="{i}" aria-label="Примитив {i}" style="--ink:{COLORS[i]}">{i}</button>'
    result = f'<article><h3>{title}</h3><div class="graph"><small>слой</small><b>Пара A</b><i></i><b>Пара B</b>'
    for layer, (a, b, c, d) in enumerate(routes, 1):
        result += (f'<small>{layer}</small><div>{port(a)}{port(b)}</div>'
                   f'<i>→</i><div>{port(c)}{port(d)}</div>')
    return result + '</div></article>'


def runs(root):
    result = {}
    warnings = []
    events = root/'events.jsonl'
    statuses = {}
    if events.is_file():
        for row in map(json.loads,events.read_bytes().splitlines()):
            if row[1] in ('start','end'):
                statuses.setdefault(row[2],[]).append('start' if row[1]=='start' else row[3])
    for path in sorted(root.rglob('metrics.jsonl')):
        name = str(path.parent.relative_to(root))
        try:
            if events.is_file():
                rc = root/(name+'.rc')
                if statuses.get(name,[]) in ([],['start']) or not rc.is_file():
                    raise ValueError('в снимке нет подтверждения завершения от очереди')
                if statuses[name]!=['start',0] or rc.read_text().strip()!='0':
                    raise ValueError('сбой или нарушение порядка событий очереди')
            run = read_run(path)
            if run['data'] != 'f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1':
                raise ValueError('другой корпус')
            if sum(d['n_tokens'] for d in run['docs']) != 321863:
                raise ValueError('неполная dev')
            result[name] = run
        except (KeyError, ValueError, ZeroDivisionError, IndexError) as exc:
            warnings.append((name, str(exc)))
    return result, warnings


def wall_exposure(group):
    rows = []
    for name,members in sorted(group.items()):
        runs = list(members.values())
        if not runs:
            continue
        steps = [r['tokens']//8192 for r in runs]
        overrun = max(r['overrun_s'] for r in runs)
        repeats = sum(r['repeated'] for r in runs)
        rows.append([name,len(runs),min(steps),max(steps),
                     f'{100*min(steps)/4096:.2f}',f'{100*max(steps)/4096:.2f}',
                     sum(n>=4096 for n in steps),repeats,f'{1000*overrun:.3f}'])
    if not rows:
        return ''
    return ('<h4>Число шагов и доля основного бюджета</h4>'
            '<p>За 100% принят бюджет 4 096 шагов по 8 192 цели. Диапазон охватывает '
            'завершённые запуски модели. Повторные позиции суммируются внутри запусков. '
            'Одна и та же позиция у разных seed повтором не считается. '
            'В серии по времени меняются и число шагов, и расписание ставки обучения. '
            'Эффект каждого изменения в отдельности по этой таблице определить нельзя.</p>'
            + table(['Модель','Запусков','Мин. шагов','Макс. шагов','Мин. бюджета, %',
                     'Макс. бюджета, %','Достигли 4 096','Повторных целей','Макс. сверх 48 с, мс'],rows))


def wall_details(data):
    rows = []
    for name,r in sorted(data.items()):
        if r['wall']!=48:
            continue
        repeated = r['repeated']
        count = r['tokens']
        unique = min(count,TRAIN_POSITIONS)
        step = r['curve'][-1]['step']
        prior = r['prior_step_s']
        if count!=step*8192 or unique+repeated!=count or not prior<48<=r['seconds']:
            raise ValueError('wall clock or token accounting '+name)
        rows.append([name,step,count,unique,repeated,f'{100*repeated/count:.3f}',
                     f'{prior:.6f}',f"{r['seconds']:.6f}",
                     f"{(r['seconds']-prior)*1000:.3f}",f"{r['overrun_s']*1000:.3f}"])
    if not rows:
        return ''
    return """<details><summary>48 секунд · границы шагов и повторные цели</summary>
<p>Обучение заканчивается на первом синхронном шаге, завершённом не раньше 48 с.
Ставка зависит от времени на предыдущей границе. На первом шаге она равна нулю.
Проверены все границы шагов и ставки. Оценка dev выполняется один раз после остановки.</p>
<p>В циклическом потоке train 40 250 412 позиций. В каждом шаге 8 192 цели.
На шаге 4 914 впервые повторяются 5 076 позиций. В скорость входят все обработанные
цели. Уникальность определяется позицией в потоке. Строки extra_wall относятся
только к дополнительной проверке на dev.</p>""" + table(
        ['Запуск','Шаги','Цели','Разных позиций','Повторно','Повторно, %',
         'До шага, с','После, с','Шаг, мс','Сверх 48 с, мс'],rows)+'</details>'


def ledger(data, warnings):
    if not data and not warnings:
        return '<p>Журналы ещё не поступили на независимую сверку.</p>'
    rows = []
    for name, run in data.items():
        cfg = run['config']
        budget = run['budget']
        rows.append([name, run['seed'], cfg['lr'], f"{run['seq']}", run['tokens'],
                     f"{run['seconds']:.3f}", f"{run['ppl']:.3f}",
                     f"> {run['curve'][-1]['seconds']:.2f}" if run['target_s'] is None else f"{run['target_s']:.2f}",
                     f"{run['speed']/1000:.1f}", f"{run['peak']/2**20:.0f}",
                     budget['params'], budget['bytes'], budget['flops_per_token']])
    header = ['Запуск', 'Seed', 'LR', 'Окно', 'Токены', 'Секунды', 'Dev PPL', '≤50, с',
              'тыс. ток/с', 'MiB', 'Параметры', 'Байты', 'FLOP/ток.']
    html = table(header, rows)
    if warnings:
        html += '<h3>Исключены до сверки</h3>' + table(['Запуск', 'Причина'], warnings)
    return html


def progress(data, cohorts, winner):
    """Count only named runs whose actual settings match the selected model."""
    if not winner:
        return ''
    counts = {0:[],48:[], 'large':[]}
    for path,(model,seed,seconds) in roster(winner).items():
        phase = 'large' if model.startswith('large_') else seconds
        run = cohorts[phase].get(model.removeprefix('large_'),{}).get(seed)
        counts[phase].append(run is not None and run is data.get(path))
    labels = {0:'Равные токены',48:'48 секунд','large':'масштаб d384'}
    parts = [f'{labels[k]} — {sum(v)}/{len(v)}' for k,v in counts.items()]
    total = sum(map(sum,counts.values()))
    return (f'<p class="call">Проверены журналы dev для <b>{total} из 138</b> основных запусков. '
            + ' · '.join(parts) + '. В подсчёт входят только запуски с совпадающими именами и настройками.</p>')


def hierarchy_summary(rows):
    controls = [r for r in rows if r[0]=='hier_both']
    if not controls:
        return ''
    parts = []
    for label,description in [('ниже','PPL ниже'),('выше','PPL выше'),
                              ('неясно','Направление различия неясно')]:
        names = [f'{r[1]} ({r[2]}%)' for r in controls if r[6]==label]
        if names:
            parts.append(description+' при сравнении с '+', '.join(names)+'.')
    return '<p><b>hier_both.</b> '+' '.join(parts)+'</p>'


def threshold_summary(rows, wall):
    """Use the existing decisions so rounded display numbers never set a verdict."""
    tests = [(-2, '② Качество за 48 с')] if wall == 48 else [(-3, '① Размер к wide')]
    tests.append((-1, '③ Скорость обучения'))
    summary = []
    qualifier = 'Для ② учитываются только пары с одинаковым числом параметров. ' if wall == 48 else ''
    if wall == 'large':
        qualifier = 'Две пары seed дают только разведочную оценку. '
    for index, label in tests:
        eligible = [r for r in rows if r[index] in ('устойчиво','по точке','нет')]
        def matches(verdict):
            return ', '.join(f'{r[0]} / {r[1]}' for r in eligible if r[index]==verdict) or '—'
        summary.append([label, len(eligible), matches('устойчиво'), matches('по точке'),
                        sum(r[index]=='нет' for r in eligible)])
    return ('<h3>Итоги по порогам</h3>'
            '<p>В каждой паре сначала указан кандидат, затем контроль. '
            f'{qualifier}Скорость prefill и decode проверяется отдельно в разделе KV.</p>'
            + table(['Порог','Сравнений','Устойчиво','Только по точке','Не прошли'], summary))


def primary_groups(data, scored=None):
    tuning = {k:v for k,v in data.items() if registered_tuning(k)}
    primary = {k:v for k,v in data.items() if not k.startswith("extra_")}
    cohorts,other = groups(tuning, primary if scored is None else scored)
    return tuning, primary, cohorts, other


def hierarchy_budgets(cohorts):
    rows = []
    for seed in MAIN:
        runs = [cohorts[b].get(m,{}).get(seed)
                for b in (0,48) for m in ('hier_both','flat_both')]
        if any(r is None for r in runs):
            continue
        h,f,ht,ft = runs
        if len({r['data'] for r in runs})!=1:
            raise ValueError('mixed sources across budgets')
        def delta(a,b):
            return f"{100*math.expm1(a['nll']-b['nll']):+.3f}"
        rows.append([seed,delta(h,f),delta(ht,ft),ht['tokens']//8192,ft['tokens']//8192,
                     f"{(ht['tokens']-ft['tokens'])//8192:+d}"])
    if not rows:
        return ''
    return ('<h4>Как меняется сравнение hier_both и flat_both при смене бюджета</h4>'
            '<p>В обоих столбцах Δ положительное значение означает более высокую PPL '
            'у hier_both. Число шагов приведено для 48 секунд. В таблицу попадают только '
            'seed с результатами обеих моделей в обоих режимах.</p>'
            + table(['Seed','Δ 4 096 шагов, %','Δ 48 с, %','Шаги hier_both',
                     'Шаги flat_both','Разность шагов'],rows))


def group_tables(data, scored=None):
    tuning, primary, cohorts, other = primary_groups(data, scored)
    result = progress(primary, cohorts, best(tuned_index(tuning)[1])) if scored is None else ''
    for wall,group in cohorts.items():
        if not group:
            continue
        heading = '48 с обучения' if wall else '33 554 432 токена'
        seeds = MAIN
        if wall == 'large':
            seeds = MAIN[:2]
            heading = 'Разведочная серия d384 · окно 512 · 33 554 432 токена'
        result += f'<h3>{heading}</h3>'
        if wall==48 and scored is None:
            result += wall_exposure(group)
        if wall==48:
            result += hierarchy_budgets(cohorts)
        rows = compare(group,seeds)
        if len(group) == {0:14,48:7,'large':6}[wall] and all(set(v)==set(seeds) for v in group.values()):
            result += hierarchy_summary(rows) + threshold_summary(rows,wall)
        result += table(['Модель',*map(str,seeds),'PPL','с','тыс. ток/с','млн ток.'],overview(group,seeds))
        refs,matrix = control_matrix(group,seeds)
        if matrix:
            result += ('<h3>Разность PPL с каждой контрольной моделью, %</h3>'
                       '<p>Столбцы обозначают контроль. Минус означает меньшую PPL у модели в строке. '
                       'Преимущество над wide само по себе не показывает пользу повторов. '
                       'Для этого сравниваем hier_both с flat_both при одинаковых частотах адресов. '
                       'У двух моделей различается также состав параллельных пар.</p>')
            result += table(['Модель',*refs],matrix)
        if scored is None and all('curve' in r for members in group.values() for r in members.values()):
            result += first_hits(group,seeds,table,timed=wall==48)
            if wall != 48:
                result += training_charts(group,table,large=wall=='large')
        deltas = seed_deltas(group,seeds)
        if deltas:
            result += '<details><summary>Изменение PPL на каждом общем seed, %</summary>'
            result += '<p>Отрицательные значения выгодны кандидату. Прочерк означает отсутствие пары.</p>'
            result += table(['Кандидат','Контроль',*map(str,seeds)],deltas)+'</details>'
        if rows:
            result += table(['Модель','Контроль','Δ PPL, %','95% seed','95% статьи',
                             'Побед','PPL по обоим интервалам','Δ весов, %','Скорость ×','95% скорости','① Размер','② Время','③ Обучение'],rows)
        if scored is None and seeds == MAIN:
            checks = sensitivity(group)
            if checks:
                result += ('<details><summary>Как влияет исключение одного seed на dev PPL</summary>'
                           '<p>Для полных пар по очереди исключаем каждый seed и переводим среднюю '
                           'разность NLL на оставшихся пяти в проценты PPL. Показаны крайние значения '
                           'и seed, сильнее всего меняющий среднюю разность NLL при исключении. '
                           'Это дополнительная диагностика. Решения по порогам опираются на все шесть пар.</p>')
                result += table(['Модель','Контроль','Все 6, %','Мин. по 5, %','Макс. по 5, %',
                                 'Влиятельный seed','Оба знака'], checks) + '</details>'
    if scored is None:
        result += combo_section(data, cohorts[0], table)
    if other:
        result += '<details><summary>Вне сопоставленных серий</summary><p>' + escape(', '.join(other)) + '</p></details>'
    return result or '<p>Журналы подтверждения пока отсутствуют.</p>'


def sealed_section(data, scored, digest):
    if scored is None:
        return ('<p>Проверенные оценки пока не включены. В плане 84 запуска при одинаковом '
                'числе токенов, 42 за одинаковое время и 12 на d384. Дополнительные опыты '
                'оцениваются только на dev.</p>')
    if len(scored)!=138 or not digest:
        raise ValueError('incomplete sealed campaign')
    if not all(name in data and data[name]['sha256']==run['sha256'] for name,run in scored.items()):
        raise ValueError('training journals changed')
    return (f'<p>Проверены все {len(scored)} конечных состояний на одних и тех же 670 806 целях. '
            'Здесь PPL и интервалы по статьям рассчитаны на закрытом наборе. Время и скорость '
            'относятся к исходному обучению. Выбор ставок и состава выполнен до раскрытия.</p>'
            f'<p>SHA-256 списка фиксации · <code>{escape(digest)}</code></p>'
            +group_tables(data,scored))


def dev_minima(group, records=None):
    if any(set(members)!=set(MAIN) for members in group.values()):
        raise ValueError('incomplete seed set for restoration')
    selected = {}
    for name,members in group.items():
        seed = min(MAIN,key=lambda s: members[s]['nll'])
        selected[f'{name}_{seed}'] = members[seed]
    if records is not None:
        if len(records)!=len(selected) or {r['run'] for r in records}!=set(selected):
            raise ValueError('restoration roster mismatch')
        for row in records:
            run = selected[row['run']]
            for key in ('nll','ppl'):
                if not math.isclose(row['dev_'+key],run[key],abs_tol=1e-12,rel_tol=0):
                    raise ValueError('restoration score mismatch')
    return selected


def main_test(data, scored):
    if scored is None:
        return ''
    if len(scored)!=138:
        raise ValueError('incomplete sealed campaign')
    cohorts = primary_groups(data,scored)[2]
    rows = []
    for budget,label in [(0,'4 096 шагов'),(48,'48 секунд')]:
        models = ('hier_both','wide','flat_both','narrow','tied','two_stage')
        group = {name:cohorts[budget].get(name,{}) for name in models}
        if any(set(members)!=set(MAIN) for members in group.values()):
            raise ValueError('incomplete sealed control pairs')
        for row in compare(group):
            rows.append([label,row[1],row[2],row[3],row[4],row[5],row[8],*row[-3:]])
    token_rows = compare(cohorts[0])
    timed_rows = compare(cohorts[48])
    robust = [r[0] for r in token_rows if r[-3]=='устойчиво']
    eligible = [r for r in timed_rows if r[-2] in ('нет','устойчиво','по точке')]
    time_pass = sum(r[-2]!='нет' for r in eligible)
    train_pass = sum(r[-1]!='нет' for r in token_rows+timed_rows)
    wide = next(r for r in token_rows if r[:2]==['hier_both','wide'])
    flat = next(r for r in token_rows if r[:2]==['hier_both','flat_both'])
    narrow = next(r for r in timed_rows if r[:2]==['hier_both','narrow'])
    names = ', '.join(sorted(robust,key=lambda name:name!='hier_both')) or 'нет'
    return ('<h3>Закрытый тест · hier_both против пяти контролей</h3>'
            f'<div class="call">При равных токенах порог ① с учётом неопределённости прошли '
            f'<b>{names}</b>. У hier_both относительно wide изменение PPL '
            f'{wide[2]}% при 95% интервале по seed {wide[3]}%. '
            f'Относительно flat_both изменение {flat[2]}%, интервал {flat[3]}%. '
            'Экономия весов относительно wide сама по себе не доказывает пользу повторяемых цепочек.</div>'
            f'<p>За 48 секунд порог ② по средней оценке прошли {time_pass} из {len(eligible)} сравнений. '
            f'У hier_both к narrow изменение PPL {narrow[2]}%. '
            f'Для скорости обучения порог ③ по точке прошли {train_pass} из '
            f'{len(token_rows)+len(timed_rows)} сравнений d256 в двух режимах. '
            '<a href="#kv">Скорость с KV-кэшем</a> проверяется отдельно.</p>'
            '<p>Каждая строка охватывает шесть пар d256. Отрицательная разность PPL '
            'и скорость выше 1× выгодны hier_both. Пороги ①–③ проверены отдельно. '
            '<a href="#sealed">Полные сравнения на закрытом тесте</a> включают также '
            'ветви A–D и отдельную серию d384.</p>'
            + table(['Бюджет','Контроль','Δ PPL, %','95% seed','95% статьи','Побед',
                     'Скорость обучения ×','① Размер','② Время','③ Обучение'],rows))


def main_wall_dev(data, group, winner):
    if not winner:
        return ''
    runs = []
    for path,(model,seed,seconds) in roster(winner).items():
        if seconds!=48:
            continue
        run = group.get(model,{}).get(seed)
        if run is None or data.get(path) is not run:
            return ''
        runs.append(run)
    hits = sum(r['ppl']<=50 for r in runs)
    h,f = group['hier_both'],group['flat_both']
    more = sum(h[s]['tokens']>f[s]['tokens'] for s in MAIN)
    wins = [str(s) for s in MAIN if h[s]['nll']<f[s]['nll']]
    names = ' (seed '+', '.join(wins)+')' if wins else ''
    comp = paired(list(h.values()),list(f.values()))
    lo,hi = comp['seed_ci_pct']
    estimate = f"{comp['delta_pct']:+.3f}% [{lo:+.3f}%, {hi:+.3f}%]".replace('.',',')
    eligible = [row for row in compare(group) if row[-2] in ('нет','по точке','устойчиво')]
    passed = sum(row[-2]!='нет' for row in eligible)
    return (f'<h3>Dev · {len(runs)} запуска за 48 секунд каждый</h3>'
            f'<p>На последнем шаге PPL ≤50 зафиксирована в {hits} из {len(runs)} запусков. '
            'В этом режиме dev измеряли один раз, поэтому время первого пересечения порога неизвестно.</p>'
            f'<p>В сравнении с flat_both у hier_both больше шагов в {more} из 6 пар '
            f'и ниже PPL в {len(wins)} из 6 пар{names}. Изменение PPL по средней разности NLL '
            f'с 95% интервалом по seed составило <b>{estimate}</b>.</p>'
            f'<p>Порог ② по средней оценке прошли {passed} из {len(eligible)} сравнений '
            'при равном числе параметров. При переходе от 4 096 шагов к 48 секундам '
            'меняются и число обработанных токенов, и расписание ставки обучения.</p>')


def main_dev(data):
    tuning,primary,cohorts,_ = primary_groups(data)
    group = cohorts[0]
    if len(group)!=14 or any(len(rows)!=6 for rows in group.values()):
        return ''
    def contrast(name,ref):
        result = paired(list(group[name].values()),list(group[ref].values()))
        lo,hi = result['seed_ci_pct']
        return f'{result["delta_pct"]:+.3f}% [{lo:+.3f}%, {hi:+.3f}%]'.replace('.',',')
    rows = [run for members in group.values() for run in members.values()]
    hits = sum(r['target_s'] is not None for r in rows)
    minima = dev_minima(group)
    counts = {s:sum(r['seed']==s for r in minima.values()) for s in MAIN}
    mode = max(counts,key=counts.get)
    upper = paired(list(group['hier_both'].values()),list(group['wide'].values()))['seed_ci_pct'][1]
    relation = 'превышает' if upper>3 else 'не превышает'
    return (f'<h3>Dev · 84 запуска при равных токенах</h3>'
            f'<p>На шести парных seed изменение PPL у hier_both относительно wide составило '
            f'<b>{contrast("hier_both","wide")}</b>. Верхняя граница 95% интервала по seed '
            f'{relation} допустимые +3%. По отношению к flat_both изменение составило '
            f'{contrast("hier_both","flat_both")}, к tied — {contrast("hier_both","tied")}.</p>'
            f'<p>У c_slow относительно статического c_fixed изменение PPL составило '
            f'{contrast("c_slow","c_fixed")}. Из 84 запусков во всех ветвях {hits} достигли '
            f'PPL ≤50 на контрольных шагах. У остальных {84-hits} этот уровень не наблюдался.</p>'
            f'<p>У {counts[mode]} из 14 архитектур минимум dev PPL пришёлся на seed {mode}. '
            'Список лучших запусков служит для проверки восстановления весов. '
            'Парные сравнения учитывают все шесть seed.</p>'
            + main_wall_dev(primary,cohorts[48],best(tuned_index(tuning)[1])))


def render(root, seal=None, freeze=None, digest=None, history=None):
    ref = json.loads((HERE / 'reference.json').read_text())['results']
    data, warnings = runs(root)
    scored = None
    if any((seal,freeze,digest,history)):
        if not all((seal,freeze,digest)):
            raise ValueError('provide --seal, --freeze and --sha together')
        scored = campaign(root,audit_seal(seal),freeze,digest,history)
    page = (HERE / 'template.html').read_text(encoding='utf8')
    page = page.replace('@@main_test@@',main_test(data,scored))
    page = page.replace('@@main_dev@@',main_dev(data))
    replication = ''
    if {'hier_rep17','flat_rep17'} <= data.keys():
        a, b = data['hier_rep17'], data['flat_rep17']
        comp = paired([a], [b])
        lo, hi = comp['doc_ci_pct']
        replication = (f"<p>На 33 554 432 токенах hier_both достигла dev PPL {a['ppl']:.4f}, "
                       f"flat_both — {b['ppl']:.4f}. Разница {comp['delta_pct']:+.3f}% "
                       f"с интервалом от {lo:+.3f}% до {hi:+.3f}% по документам. "
                       "По одному seed нельзя оценить разброс между запусками.</p>")
        replication += charts({'hier_both': a['curve'], 'flat_both': b['curve']})
    pilot_rows = pilots(data)
    choices = selection({k:v for k,v in data.items() if registered_tuning(k)})
    _, candidates = tuned_index({k:v for k,v in data.items() if k.startswith(ELIGIBLE)})
    winner = best(candidates)
    decision = ''
    if winner:
        second = min(candidates[k]['ppl'] for k in ELIGIBLE if k!=winner)
        decision = (f'<p>Из четырёх кандидатов A/B/C в серии на 48 с и d384 проходит '
                    f'<b>{escape(winner)}</b>. Его PPL на настройке {candidates[winner]["ppl"]:.4f}, '
                    f'у ближайшего соперника {second:.4f}. На одном seed нельзя заключить, '
                    'что это преимущество воспроизводится. Для d384 ставки подбираются заново.</p>')
    if sum(row[0].startswith('large_') for row in choices)==6:
        decision += ('<p class="note">Для d384 выбор ставки совпал на Linux и Windows у всех шести моделей. '
                     'В двух файлах выбора для narrow различалась только последняя цифра производного '
                     'процента изменения PPL (21,796793936392383 и 21,79679393639238%). '
                     'Это соседние значения в формате float64. Исходные NLL, PPL и хеши журналов совпали.</p>')
    rebuild = f"""<details><summary>Как повторить проверку и собрать HTML</summary>
<p>В каталоге mosaic14 с Python и NumPy выполните команды по очереди.
Они читают сохранённые журналы и не запускают модель. Последняя команда пишет отдельную копию отчёта.</p>
<pre style="white-space:pre-wrap;overflow-wrap:anywhere">python audit/plan.py
python audit/reserve_plan.py ops/plans
python audit/reveal_log.py raw {digest}
python audit/report.py --raw raw --seal raw/seal --freeze raw/freeze.json --sha {digest} --history audit/training_hashes.json --out rebuilt.html</pre></details>""" if scored is not None else ''
    parts = {'rebuild':rebuild,'kv':kv_section(root,data,scored,table),'cross':cross(data),'capacity':capacity_table(data,table),'sealed':sealed_section(data,scored,digest),
             'status':'Промежуточный отчёт' if scored is None else 'Сверка закрытого теста',
             'diagnostics':diagnostics(root,data,table)+probe_section(root,data,table),'groups':group_tables(data)+extra_wall(root,data,table)+reserve_pairs(data,table)+residual_section(root,data,table,scored)+full_probe(root,data,table,scored)+dev_interventions(root,data,table),'replication': replication,
             'pilots': table(['Вариант','Контроль','PPL','PPL контр.','Δ, %','95% по статьям, %',
                              'Побед','Секунды','Сек. контр.'],pilot_rows),
             'tuning': table(['Архитектура','PPL при 0,0015','PPL при 0,003','Δ, %','Выбор'],choices)
                       + decision if choices else '<p>Проверенных пар пока нет.</p>', 'graphs': ''.join(graph(k + '_both', r['routes']) for k, r in ref.items()),
             'ledger': ledger(data, warnings) + wall_details(data) + state_section(root,data,table) + section(root,table), 'count': str(len(data))}
    for key, value in parts.items():
        page = page.replace('@@' + key + '@@', value)
    if '@@' in page:
        raise ValueError('unfilled template')
    return page


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, default=HERE.parent/'raw')
    p.add_argument('--out', type=Path, default=HERE.parent/'REPORT-MOSAIC-14.html')
    p.add_argument('--seal', type=Path)
    p.add_argument('--freeze', type=Path)
    p.add_argument('--sha')
    p.add_argument('--history',type=Path)
    a = p.parse_args()
    a.out.write_text(render(a.raw,a.seal,a.freeze,a.sha,a.history), encoding='utf8')
