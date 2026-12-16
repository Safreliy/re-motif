"""Generate a static HTML report from audited logs. All assets are inline."""
import argparse
import hashlib
from datetime import datetime, timezone
from html import escape
import json
import math
from statistics import fmean, geometric_mean
from pathlib import Path

if __package__:
    from .time_audit import account, dev_estimate, omit_measurements, timed_runs, timed_reserve, batch_admission
    from .probe_audit import probe_rows, match_gradients, learned_changes, batch_gradients
    from .figures import assembly, curves, paired_effects, port_triples
    from .audit import collect, main_series, compare, SEEDS, evolution_history, repeated_addresses, retrieval_logs, RETRIEVAL_KEYS, check_selection, extra_group, stage_interaction, reserve_pairs, motif_pairs, dev_subset, interrupted_training, bench_seed, load_jsonl, repeat_series, width_groups, paired, adaptive_comparisons, skip_checks, query_bootstrap, port_structure
else:
    from time_audit import account, dev_estimate, omit_measurements, timed_runs, timed_reserve, batch_admission
    from probe_audit import probe_rows, match_gradients, learned_changes, batch_gradients
    from figures import assembly, curves, paired_effects, port_triples
    from audit import collect, main_series, compare, SEEDS, evolution_history, repeated_addresses, retrieval_logs, RETRIEVAL_KEYS, check_selection, extra_group, stage_interaction, reserve_pairs, motif_pairs, dev_subset, interrupted_training, bench_seed, load_jsonl, repeat_series, width_groups, paired, adaptive_comparisons, skip_checks, query_bootstrap, port_structure

ROOT = Path(__file__).resolve().parent


def table(columns, rows):
    head = ''.join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    lines = []
    for row in rows:
        cells = ''.join(f'<td>{escape(str(v))}</td>' for v in row)
        lines.append(f'<tr>{cells}</tr>')
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>'


def calibration(runs):
    body = ['<h2>Один темп обучения для всех моделей</h2>']
    data = []
    for key in ['6', '10', '30']:
        a, b = (runs['tune'+name+key] for name in ['dense', 'shared'])
        assert a['config']['lr'] == b['config']['lr']
        data.append((a['config']['lr'], a['ppl'], b['ppl'], math.sqrt(a['ppl']*b['ppl'])))
    best = min(data, key=lambda x: x[3])
    body.append(f'<p>Выбран LR <b>{best[0]}</b>. Для каждой пары на шаге 1800 вычислено геометрическое среднее PPL по полному dev. Seed 131 отделён от основной серии.</p>')
    body.append(table(['Пиковый LR', 'Dense', 'A', 'Среднее'], [[lr, f'{a:.2f}', f'{b:.2f}', f'{m:.2f}'] for lr, a, b, m in data]))
    body.append('<h2>Профиль RTX 5070 Ti</h2><p>80 шагов по 8192 токена, включая первый шаг. Скорость рассчитана по полному интервалу обучения без валидации. Максимум выделенной памяти берётся по отметкам журнала обучения.</p>')
    rows = []
    for key in ('dense', 'narrow', 'tied', 'independent', 'shared', 'evo', 'hier', 'flat'):
        r = runs['p'+key]
        rows.append([key, r['budget']['params'], r['budget']['bytes'], f"{r['seconds']:.3f}",
                     round(r['speed']), f"{r['peak']/2**20:.0f}"])
    body.append(table(['Вариант','Параметры','Байты','Секунды','Токенов/с','Пик, МиБ'], rows))
    return ''.join(body)


def protocol():
    lines = ['<h2>Поправка к срокам</h2><p>После перерыва окно продлено до 322 минут от 05:16:41 UTC 16 декабря 2026 года. Базовый отчёт к 10:13 UTC, остановка GPU до 10:27:37 UTC, окончание в 10:38:41 UTC. Перерыв исключён из полезного времени. Дополнительные серии оцениваются по dev без повторного открытия test языковой модели. Ниже сохранён исходный протокол с первоначальными сроками.</p>']
    for line in (ROOT / "PROTOCOL.md").read_text(encoding="utf8").splitlines():
        if line:
            tag = "h2" if line.startswith("# ") else "h3" if line.startswith("## ") else "p"
            lines.append(f"<{tag}>{escape(line.lstrip('# '))}</{tag}>")
    return '\n'.join(lines)


def threshold(comp, limit):
    if not comp or len(comp['by_seed']) < 3:
        return 'мало пар'
    lo, hi = comp['ci95']
    if lo <= limit < hi:
        return 'неустойчиво'
    return 'да' if comp['ratio'] <= limit else 'нет'


def decisions(comp, a, b):
    saving = any(5*a[k] <= 4*b[k] for k in ('params','bytes'))
    speed = comp['speed_ratio']
    quality = threshold(comp,1.03)
    return [quality if saving else 'нет',
            threshold(comp.get('timed'),.97) if a['params']==b['params'] else '—',
            quality if speed >= 1.2 else 'нет', f'{(1/speed-1)*100:+.1f}%']


def repeat_results(runs):
    repeat = repeat_series(runs)
    n = sum(map(len,repeat.values()))
    if not n:
        return ''
    cohort = main_series(runs)
    rows, effects, totals = [], {}, []
    for a,b in [('shared','dense'),('shared','independent'),('shared','narrow'),('shared','tied'),
                ('evo','shared'),('evo','evo_random'),('hier','flat'),('hier','shared')]:
        new = compare(repeat[a],repeat[b])
        if not new:
            continue
        original = compare(cohort[a],cohort[b])
        combined = None
        if len(new['by_seed']) == len(original['by_seed']) == 3:
            combined = compare(cohort[a]|repeat[a],cohort[b]|repeat[b])
            effects[f'{a} / {b}'] = combined
            lower, upper = combined['ci95']
            totals.append([f'{a} / {b}', f"{combined['ratio']:.4f}", f'{lower:.4f}–{upper:.4f}',
                           sum(v<1 for v in combined['by_seed'].values()),
                           f"{combined['time_ratio']:.4f}" if 'timed' in combined else '—',
                           f"{combined['speed_ratio']:.4f}"])
        lo,hi = new['ci95']
        rows.append([f'{a} / {b}',f"{original['ratio']:.4f}",
                     *(f"{new['by_seed'][s]:.4f}" if s in new['by_seed'] else '—' for s in (61,73,89)),
                     f"{new['ratio']:.4f}",f'{lo:.4f}–{hi:.4f}',
                     f"{combined['ratio']:.4f}" if combined else '—',
                     f"{combined['sd_log']:.4f}" if combined else '—'])
    header = (f'<h2>Повтор основной серии · dev</h2><p>Проверено {n} из 30 запусков, включая авто-C. '
              'Показаны отношения PPL при равных токенах. Первый столбец результатов относится к seed 17, 29 и 43. '
              'Интервал по документам относится только к новым парам. Итог по шести seed появляется после обеих полных троек. '
              'Для B и C использованы те же запуски shared. Один и тот же flat служит контролем для C и авто-C.</p>')
    values = [[kind, *(f"{group[s]['ppl']:.3f}" if s in group else '—' for s in (61,73,89)),
               f"{geometric_mean(r['ppl'] for r in group.values()):.3f}" if len(group)==3 else '—']
              for kind,group in repeat.items() if group]
    header += '<details><summary>Абсолютные PPL на всех 60 документах dev</summary><p>Для авто-C основная оценка на 52 документах приведена отдельно.</p>'
    header += table(['Модель','61','73','89','Среднее геом.'], values) + '</details>'
    if len(effects)==8:
        header += '<h3>Все шесть seed · dev</h3><p>Для каждого сравнения показаны шесть пар и общий интервал по документам. Три новых seed не участвовали в исходной проверке порогов.</p>'
        header += paired_effects(effects,'Парные эффекты на шести seed · dev')
        header += '<p>Победа означает меньшую PPL при равных токенах. В столбце общего времени использована интерполяция NLL до меньшего времени обучения внутри каждой пары. Скорость выражена отношением токенов в секунду.</p>'
        header += table(['Пара','PPL по токенам','95% по документам','Побед из 6','PPL по времени','Скорость'], totals)
    header += '<h3>Сопоставление исходной и новой троек</h3>'
    return header + (table(['Пара','Исходные','61','73','89','Повтор','95% повтора','Все шесть','SD log шести'],rows) if rows else '')


def dev_summary(groups):
    means = {k:geometric_mean(r['ppl'] for r in group.values()) for k,group in groups.items()}
    def delta(a,b):
        return f'{100*(means[a]/means[b]-1):+.2f}%'
    saving = 100*(1-groups['shared'][17]['budget']['params']/groups['dense'][17]['budget']['params'])
    return (f'<h2>Что показали три исходных seed на dev</h2>'
            f'<p><strong>Вывод об экономии зависит от контроля.</strong> A использует на {saving:.2f}% меньше параметров, '
            f'чем широкий dense, при изменении PPL на {delta("shared","dense")}. Это укладывается в допуск +3%. '
            f'В сравнении с independent при той же активной ширине и той же реализации банка изменение составляет '
            f'{delta("shared","independent")} и выходит за пределы допуска.</p>'
            f'<p>При том же числе параметров узкий dense получил PPL {means["narrow"]:.2f} против {means["shared"]:.2f} у A. '
            f'По сравнению со связыванием целых FFN изменение PPL у A составило {delta("shared","tied")}. '
            'Это сравнения на одинаковом числе токенов. Оценки при равном времени приведены отдельно.</p>'
            f'<p>У B изменение PPL относительно A составило {delta("evo","shared")}, относительно случайного контроля '
            f'{delta("evo","evo_random")}. У C относительно flat оно составило {delta("hier","flat")}, '
            f'относительно A {delta("hier","shared")}. Ни B, ни C на этих трёх seed не улучшили среднюю PPL относительно A.</p>')


def time_summary(root,runs):
    if not (root/'queue.jsonl').exists():
        return ''
    info = account(root,runs)
    def utc(t):
        return datetime.fromtimestamp(t,timezone.utc).strftime('%H:%M:%S')
    def count(n):
        return f'{n:,}'.replace(',',' ')
    rows = []
    totals = info['totals']
    for name in ('Профили','Настройка LR','Основная серия','Дополнительные серии','Прямой контроль 48 с','Поиск продолжения'):
        if name in totals:
            n,s,t = totals[name]
            rows.append([name,n,count(t),f'{s:.3f}',count(round(t/s))])
    sections = ['<h2>Учёт времени</h2>',
                f"<p>Срез журналов с {utc(info['first'])} до {utc(info['last'])} UTC. В таблице только завершённые запуски. Время языковых моделей пересчитано из числа токенов и скорости каждого интервала. Время поиска включает перемешивание и шаги обучения. Оценки качества и сохранение весов вынесены за пределы таймера обучения.</p>",
                table(['Серия','Запусков','Токенов','Обучение, с','Токенов/с'],rows)]
    lm = [v for k,v in totals.items() if k!='Поиск продолжения']
    sections.append(f'<p>Языковые модели суммарно обработали {count(sum(v[2] for v in lm))} целевых токенов за {math.fsum(v[1] for v in lm):.3f} с обучения. '
                    f'Измеренные проходы prefill и decode для batch 1 заняли {info["bench"]:.3f} с без прогрева.</p>')
    for batch,seconds in info['batched'].items():
        if seconds:
            sections.append(f'<p>Для batch {batch} измеренные проходы prefill и decode без прогрева заняли {seconds:.3f} с.</p>')
    sections.append(f'<p>Объединение интервалов зарегистрированных заданий заняло {info["covered"]:.3f} с. '
                    'Сюда уже входят обучение, проверка, сохранение, накладные расходы и прерванная попытка. '
                    f'Между заданиями осталось {info["gaps"]:.3f} с, самый длинный промежуток составил {info["longest"]:.3f} с. '
                    'Он заканчивается при запуске задания, до записи resume внутри тренера. '
                    'По этим данным нельзя восстановить непрерывную загрузку GPU.</p>')
    if info['long_b']:
        worst,required = info['long_b']
        latest = datetime(2026,12,16,10,27,tzinfo=timezone.utc).timestamp()-required
        sections.append(f'<p>По 21 заданию B, случайного контроля, matched и alt максимальная длительность составила {worst:.3f} с. '
                        f'Для допуска длинной серии B требовалось минимум {required} с до автостопа. '
                        f'Последний допустимый момент принятия решения — {utc(latest)} UTC. '
                        'Время начала первого задания может быть позже из-за запуска процесса.</p>')
        if info['long_gate']:
            when,left,count = info['long_gate']
            sections.append(f'<p>По журналу оператора в {utc(when)} UTC до остановки очереди оставалось '
                            f'{left:.3f} с. В очереди зарегистрировано {count} из 6 заданий длинной серии B.</p>')
    d = info['device']
    if d:
        memory,temp,power = d['peaks']
        sections.append(f'<h3>Замеры всей видеокарты</h3><p>С {utc(d["first"])} до {utc(d["last"])} UTC число замеров составило {d["count"]}. '
                        f'В интервалы заданий попало {d["inside"]}. ')
        if d['inside']:
            sections.append(f'Медиана загрузки GPU в этих точках составила {d["utilization"]:g}%. ')
        if d['gap'] is not None:
            sections.append(f'Максимальный шаг между замерами составил {d["gap"]:.3f} с. ')
        sections.append(f'Максимумы по всем точкам составили {memory} МиБ занятой памяти, {temp:g} °C и {power:.2f} Вт. '
                        'Показания относятся ко всему устройству. Они охватывают только часть эксперимента и не позволяют оценить длительность простоя во время разрыва связи.</p>')
        if d['after']:
            sections.append(f'<p>После завершения последнего задания в {utc(info["last"])} UTC собрано ещё '
                            f'{d["after"]} показаний. Максимальная загрузка GPU в этих точках составила '
                            f'{d["after_peak"]:g}%. Время дальнейшего наблюдения не включено в длительность заданий '
                            'или интервалы между ними.</p>')
        completion = root/'operator/completion.json'
        if completion.exists():
            record = json.loads(completion.read_bytes())
            def stamp(field):
                return datetime.fromisoformat(record[field]).timestamp()
            confirmed = stamp('sampler_exit_confirmed_by_utc')
            inspection = record['final_worker_inspection']
            if not (abs(stamp('last_job_end_utc')-info['last'])<1e-5
                    and abs(stamp('sampler_last_sample_utc')-d['last'])<1e-5
                    and info['last']<=stamp('batch_worker_exit_confirmed_utc')<=stamp('workers_checked_utc')
                    <=datetime.fromisoformat(inspection['utc']).timestamp()<=confirmed
                    and d['last']<=confirmed<=datetime(2026,12,16,10,27,37,tzinfo=timezone.utc).timestamp()
                    and inspection['workers']==record['workers_at_first_check']==record['remaining_monitored_operator_processes']==0):
                raise ValueError('inconsistent completion record')
            sections.append(f'<p>Завершение последнего задания подтверждено в {utc(stamp("batch_worker_exit_confirmed_utc"))} UTC. '
                            f'Обе проверки оператора не обнаружили работающих заданий. К {utc(confirmed)} UTC '
                            'завершение сборщика телеметрии также подтверждено. Точная отметка его выхода отсутствует.</p>')
        for (a,b),jobs in zip(d['breaks'],d['training']):
            stamp = lambda t: datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='milliseconds')[11:23]
            sections.append(f'<h4>Пропуск наблюдений с {stamp(a)} до {stamp(b)} UTC</h4>'
                            f'<p>Между соседними замерами прошло {b-a:.3f} с при обычном шаге около 15 с. Отдельно показаны разрывы свыше 30 с. Загрузка GPU внутри пропуска неизвестна. Пропущенные значения оставлены пустыми.</p>')
            if jobs:
                sections.append(table(['Задание','От шага','До шага','Обучение, с'],
                                      [[key,left,right,f'{duration:.3f}'] for key,left,right,duration in jobs]))
                sections.append(f'<p>Внутри пропуска подтверждено минимум {math.fsum(r[3] for r in jobs):.3f} с обучения. '
                                'Учтена разность train_s между записями внутри пропуска и соответствующего задания queue.jsonl. Пересекающие границы шаги исключены из этой нижней оценки. В общем времени обучения все успешные шаги учтены один раз.</p>')
    return ''.join(sections)


def sensitivity(groups):
    rows = []
    for control in ('dense','independent','narrow','tied'):
        intervals, left, right, widths = [], [], [], []
        linear, quadratic = [], []
        for seed in SEEDS:
            a,b = groups['shared'][seed],groups[control][seed]
            slow,fast = sorted((a,b),key=lambda run:run['seconds'],reverse=True)
            t = fast['seconds']
            window = next(((l,r) for l,r in zip(slow['curve'],slow['curve'][1:])
                           if l['train_s']<=t<=r['train_s']),None)
            if not window:
                break
            l,r = window
            for points, values in ((window,linear),(slow['curve'][-3:],quadratic)):
                y = dev_estimate(points,t) - math.log(fast['ppl'])
                values.append(math.exp(y if slow is a else -y))
            intervals.append(f"{l['step']}–{r['step']}")
            widths.append(r['train_s']-l['train_s'])
            for point,values in ((l,left),(r,right)):
                values.append(point['ppl']/fast['ppl'] if slow is a else fast['ppl']/point['ppl'])
        if len(widths)==3:
            rows.append([control,', '.join(dict.fromkeys(intervals)),
                         f'{min(widths):.2f}–{max(widths):.2f}',
                         f'{100*(geometric_mean(linear)-1):+.3f}%',
                         f'{100*(geometric_mean(quadratic)-1):+.3f}%',
                         f'{100*(geometric_mean(left)-1):+.2f}%',
                         f'{100*(geometric_mean(right)-1):+.2f}%'])
    omitted = [[step,n,f'{med:.2%}',f'{high:.2%}'] for step,n,med,high in omit_measurements(groups)]
    return ('<h3>Чувствительность зарегистрированной интерполяции</h3><p>Основная оценка использует линейную интерполяцию средней NLL по времени. Для проверки чувствительности через последние три замера проведена парабола. Обе оценки используют одно и то же время в каждой паре. Более быстрая модель уже закончила обучение. Для более медленной вместо интерполяции взяты две соседние фактические оценки dev. Таблица показывает изменение PPL A относительно контроля. Время обучения у соседних оценок различается. Эти числа иллюстрируют чувствительность к выбору точки и не задают доверительного интервала. Расписание темпа обучения привязано к шагам, поэтому при равном времени модели могут находиться в разных фазах обучения.</p>'
            +table(['Контроль','Шаги медленной','Интервал, с','По протоколу','Парабола','Левая точка','Правая точка'],rows)
            +'<p>При замене прямой параболой знак сравнения с tied меняется. Для проверки ошибки пропускали по одному внутреннему замеру и восстанавливали PPL линейной интерполяцией NLL по соседним точкам. Ниже абсолютная относительная ошибка. Окно в 1024 шага вдвое шире основного, поэтому переносить ошибки на основной результат или трактовать их как доверительные границы нельзя.</p>'
            +table(['Пропущенный шаг','Траекторий','Медиана ошибки','Максимум'],omitted))


def direct_time(root,runs):
    records = timed_runs(root,runs)
    original = sum(r['seed'] in SEEDS for r in records)
    parts = [f'<h2>Дополнительный прямой контроль · 48 секунд</h2><p>Проверено {original} из 12 исходных запусков dev. Каждый стартует с нуля. Темп обучения растёт до 0,003 за первые 2,4 секунды и затем убывает по косинусу. Время измеряется с синхронизацией каждого шага. Обучение завершается сразу после первого пересечения 48 секунд. Оценка PPL проводится после остановки без интерполяции. Число токенов может различаться. Эта серия не участвует в расчёте исходных порогов.</p>']
    if (root/'timed_queue.jsonl').is_file():
        queue = load_jsonl(root/'timed_queue.jsonl')
        if len(queue)>=12 and all(r['ok'] for r in queue[:12]):
            path = root/'timed_decision.json'
            decision = json.loads(path.read_bytes()) if path.is_file() else None
            training = load_jsonl(root/'queue.jsonl') if (root/'queue.jsonl').is_file() else []
            p,required = timed_reserve(queue,decision,training)
            parts.append(f'<p>По первым 12 заданиям максимум длительностей и интервалов между соседними стартами или завершениями составил {p:.3f} с. Для допуска дополнительных шести запусков нужно не менее {required} с до 10:27:00 UTC. Порог равен большему из 370 с и шести таких интервалов с запасом 40 с, округлённых вверх.</p>')
            if decision is not None:
                outcome = 'разрешена' if decision['go'] else 'пропущена'
                stamp = datetime.fromisoformat(decision['utc']).astimezone(timezone.utc)
                parts.append(f"<p>В {stamp:%H:%M:%S} UTC на момент решения оставалось {decision['remaining']:.2f} с. Дополнительная серия {outcome}.</p>")
    if len(records)>original:
        parts.append(f'<p>Дополнительно проверено {len(records)-original} из 6 запусков shared и dense на seed 61, 73, 89. Сводная строка появляется только при наличии всех шести пар.</p>')
    if records:
        matched = sum('process_s' in r for r in records)
        parts.append(f'<p>С журналом очереди сопоставлено {matched} из {len(records)} трасс. '
                     'Время задания включает подготовку и оценку dev внутри процесса. '
                     'Пик показывает максимальный объём памяти CUDA, выделенной PyTorch в этом процессе, включая оценку. '
                     'Прочерк означает отсутствие записи очереди.</p>')
        parts.append(table(['Запуск','Шаги','Токены','Обучение, с','Сверх лимита, мс','Задание, с','Пик, МиБ','PPL'],
                            [[r['job'],r['step'],r['tokens'],f"{r['train_s']:.5f}",
                              f"{1000*r['overshoot_s']:.3f}",
                              f"{r['process_s']:.3f}" if 'process_s' in r else '—',
                              f"{r['peak_bytes']/2**20:.1f}" if 'peak_bytes' in r else '—',
                              f"{r['ppl']:.4f}"] for r in records]))
        if original==12:
            initial = [r for r in records if r['seed'] in SEEDS]
            warm = []
            for kind in ('shared','dense','tied','narrow'):
                traces = [r['trace'] for r in initial if r['kind']==kind]
                warm.append([kind,*(sum(t<=2.4 for t,_ in trace) for trace in traces),
                             ' / '.join(f'{trace[1][1]:.8f}' for trace in traces)])
            parts.append('<h3>Начало обучения за 48 секунд</h3><p>В таблице указано число завершённых шагов к 2,4 с. '
                         'Скорость обучения задаётся по времени в начале шага. Поэтому шаг, пересекающий 2,4 с, '
                         'ещё относится к линейному разогреву. На первом шаге скорость равна нулю, на втором она зависит '
                         'от длительности первого шага. В основной серии разогрев занимает 204 шага и на втором шаге '
                         'скорость равна 0,00002941.</p>')
            parts.append(table(['Модель','17','29','43','Скорость на шаге 2 · 17 / 29 / 43'],warm))
    rows, budgets = [], []
    cohorts = [(control,SEEDS) for control in ('dense','tied','narrow')]
    cohorts.extend([('dense',(61,73,89)),('dense',(*SEEDS,61,73,89))])
    for control,cohort in cohorts:
        a,b = ({r['seed']:r for r in records if r['kind']==k and r['seed'] in cohort}
               for k in ('shared',control))
        seeds = sorted(a.keys() & b.keys())
        if len(cohort)==6 and len(seeds)!=6:
            continue
        if seeds:
            comp = paired({s:a[s] for s in seeds},{s:b[s] for s in seeds})
            lo,hi = comp['ci95']
            tokens = geometric_mean(a[s]['tokens']/b[s]['tokens'] for s in seeds)
            if control=='dense' and len(seeds)==len(cohort):
                ratios = comp['by_seed']
                omitted = [geometric_mean(v for s,v in ratios.items() if s!=drop) for drop in seeds]
                first = sum(a[s]['order']<b[s]['order'] for s in seeds)
                parts.append(f"<p><strong>Shared относительно dense за 48 с · {', '.join(map(str,seeds))}</strong>. "
                             f"Изменение PPL {comp['ratio']-1:+.3%}, числа обработанных токенов {tokens-1:+.3%}. "
                             f"При исключении одной пары по очереди разрыв PPL составляет от {min(omitted)-1:+.3%} "
                             f"до {max(omitted)-1:+.3%}. Это проверка чувствительности к выбору seed. "
                             f"Shared запускалась раньше dense в {first} из {len(seeds)} пар.</p>")
            if runs:
                x,y = ({s:runs[f'{kind}_{s}'] for s in seeds} for kind in ('shared',control))
                seconds = [min(x[s]['seconds'],y[s]['seconds']) for s in seeds]
                estimate = compare(x,y)
                if 'time_ratio' in estimate:
                    budgets.append([control,', '.join(map(str,seeds)),
                                    f"{comp['ratio']-1:+.3%}",f"{tokens-1:+.3%}",
                                    ' / '.join(f'{v:.2f}' for v in seconds),
                                    f"{estimate['time_ratio']-1:+.3%}"])
            rows.append([control,', '.join(map(str,seeds)),f"{comp['ratio']:.5f}",
                         ' / '.join(f"{comp['by_seed'][s]-1:+.2%}" for s in seeds),
                         f'{lo:.5f}–{hi:.5f}', '—' if len(seeds)<2 else f"{comp['sd_log']:.5f}"])
    if rows:
        parts.append(table(['Контроль','Парные seed','PPL A / контроль','Δ PPL по seed','95% по документам','SD log'],rows))
    if budgets:
        parts.append('<h3>Прямой замер и оценка по кривой обучения</h3>'
                     '<p>Для каждой пары приведено изменение показателя A относительно контроля. '
                     'В прямом замере расписание скорости обучения привязано к 48 секундам, синхронизация выполняется на каждом шаге. '
                     'В сериях на 4096 шагов расписание привязано к номеру шага. Для каждого seed NLL интерполируется '
                     'на меньшем из двух времён обучения. Эти бюджеты указаны в порядке seed. '
                     'Различие результатов отражает также смену расписания и числа шагов, поэтому само по себе не измеряет ошибку интерполяции.</p>')
        parts.append(table(['Контроль','Seed','Δ PPL за 48 с','Δ токенов за 48 с','Бюджеты пар, с','Δ PPL по кривой'],budgets))
    return ''.join(parts)


def replication_summary(groups, repeat):
    if any(len(repeat[k])!=3 for k in ('shared','dense')):
        return ''
    rows = []
    for title, cohort in [('Исходные 17, 29, 43',groups),('Повторы 61, 73, 89',repeat),
                          ('Все шесть',{k:groups[k]|repeat[k] for k in ('shared','dense')})]:
        comp = compare(cohort['shared'],cohort['dense'])
        values = comp['by_seed'].values()
        def pct(x):
            return f'{100*(x-1):+.3f}%'
        rows.append([title,pct(comp['ratio']),pct(comp['time_ratio']),
                     f'{pct(min(values))} … {pct(max(values))}',f"{comp['sd_log']:.5f}",
                     ' … '.join(map(pct,comp['ci95']))])
    ratios = comp['by_seed']
    omitted = {s:geometric_mean(v for seed,v in ratios.items() if seed!=s) for s in ratios}
    low,high = min(omitted,key=omitted.get),max(omitted,key=omitted.get)
    verdict = 'превысило' if comp['ratio']>1.03 else 'не превысило'
    return ('<h2>Насколько устойчив результат A против dense на dev</h2>'
            f'<p><strong>По шести парам изменение PPL при равных токенах {verdict} допуск +3%.</strong> '
            'Положительные значения означают более высокую PPL у A. Сравнение по времени использует интерполяцию NLL. '
            'Дополнительные запуски проверяют устойчивость вывода на dev. Исходную матрицу для однократной оценки test сохранили без изменений.</p>'
            +table(['Seed','Δ по токенам','Δ по времени','Диапазон по seed','SD log по seed','95% по документам'],rows)
            +f'<p>При исключении одной пары по очереди изменение PPL по оставшимся пяти лежит между {pct(omitted[low])} без seed {low} и {pct(omitted[high])} без seed {high}. Это проверка чувствительности к отдельным запускам.</p>'
            +'<p>Диапазон и стандартное отклонение логарифма отношения PPL описывают разброс пар при одинаковом числе токенов. '
            'Для последнего столбца повторно выбирали документы при фиксированном наборе seed. Этот интервал не учитывает вариацию между обучениями.</p>')


def primary(runs):
    groups = main_series(runs)
    count = sum(map(len, groups.values()))
    parts = [f'<header>Основная серия · проверено {count} из 27 запусков.</header>']
    if not count:
        return ''.join(parts)
    if count==27:
        parts.append(replication_summary(groups,repeat_series(runs)))
        if all(r['test'] for group in groups.values() for r in group.values()):
            means = {k:geometric_mean(r['test']['ppl'] for r in group.values()) for k,group in groups.items()}
            def difference(a,b):
                return f'{means[a]/means[b]-1:+.3%}'
            parts.append('<h2>Основной результат · закрытый test</h2>'
                         f'<p>При экономии 38,28% параметров у A изменение PPL к широкому dense составило '
                         f'<strong>{difference("shared","dense")}</strong> в среднем по трём seed. Допуск +3% выполнен '
                         'в среднем, но превышен на seed 29. По сравнению с independent изменение составило '
                         f'{difference("shared","independent")}. Узкий dense с тем же числом параметров, что у A, '
                         f'получил PPL {means["narrow"]:.3f} против {means["shared"]:.3f} у A.</p>'
                         f'<p>Относительно широкого dense изменение PPL у B составило {difference("evo","dense")}, '
                         f'у C {difference("hier","dense")}. B уступает случайному контролю на '
                         f'{difference("evo","evo_random")}. Изменение PPL у C относительно flat составило '
                         f'{difference("hier","flat")}. Сравнения на test относятся к равному числу токенов.</p>')
        parts.append(dev_summary(groups))
    parts.append('<h2>Основная серия · dev</h2><p>Для каждого варианта приведены PPL по seed при равных токенах и средние времена завершённых запусков. Показан максимальный пик выделенной памяти. Время до PPL 200 дано в порядке seed, × означает, что цель не достигнута.</p>')
    summary = []
    for name, group in groups.items():
        if not group:
            continue
        values = list(group.values())
        scores = [f"{group[s]['ppl']:.2f}" if s in group else '—' for s in SEEDS]
        goals = ' / '.join(('×' if group[s]['goal'] is None else f"{group[s]['goal']:.1f}")
                          if s in group else '—' for s in SEEDS)
        sec = fmean(r['seconds'] for r in values)
        summary.append([name,*scores,f'{sec:.2f}',round(values[0]['tokens']/sec),
                        round(max(r['peak'] for r in values)/2**20),goals])
    parts.append(table(['Вариант', '17','29','43','Время, с','Токенов/с','МиБ','До цели, с'], summary))
    for split in ['dev','test']:
        if split=='test' and any(r['test'] for group in groups.values() for r in group.values()):
            scores = []
            for name,group in groups.items():
                values = [group[s]['test']['ppl'] for s in SEEDS]
                scores.append([name,*(f'{v:.4f}' for v in values),f'{geometric_mean(values):.4f}'])
            parts.append('<h2>Закрытая оценка языка · test</h2><p>Все 27 заранее зафиксированных моделей оценены однократно на одинаковых документах после завершения 4096 шагов. На test доступны сравнения при равных токенах. Для экономии и ускорения отдельно показано, выполнен ли допуск по качеству (+3% PPL). Метка «неустойчиво» означает, что интервал по документам пересекает порог. Размеры и скорость обучения остаются теми же, что в основной таблице. Оценки при равном времени получены только на dev.</p>')
            parts.append(table(['Модель','17','29','43','Геометрическое среднее PPL'],scores))
        rows, criteria, effects = [], [], {}
        for a,b in [('shared','dense'), ('shared','narrow'), ('shared','tied'),
                    ('shared','independent'), ('independent','dense'), ('evo','shared'), ('evo','evo_random'),
                    ('hier','shared'), ('hier','flat'), ('evo','dense'), ('hier','dense'), ('tied','dense')]:
            comp = compare(groups[a], groups[b], split)
            if comp is None:
                continue
            if len(comp['by_seed'])==3 and a in ('shared','evo','hier') and not (a!='shared' and b=='dense'):
                effects[f'{a} / {b}'] = comp
            lo,hi = comp['ci95']
            sd = comp['sd_log']
            item = [f'{a} / {b}', len(comp['by_seed']), f"{comp['ratio']:.4f}",
                    f'{lo:.4f}–{hi:.4f}', '—' if sd is None else f'{sd:.4f}']
            if split=='dev':
                item += [f"{comp['time_ratio']:.4f}" if 'time_ratio' in comp else '—',
                         f"{comp['speed_ratio']:.3f}"]
                limits = comp.get('timed',{}).get('ci95')
                item.append('–'.join(f'{x:.4f}' for x in limits) if limits else '—')
                if len(comp['by_seed']) == 3:
                    criteria.append([item[0],*decisions(comp,groups[a][17]['budget'],groups[b][17]['budget'])])
            else:
                item.append(threshold(comp,1.03))
            item.append(' / '.join(f"{comp['by_seed'][s]:.4f}" if s in comp['by_seed'] else '—' for s in SEEDS))
            rows.append(item)
        if len(effects)==8:
            parts.append(f'<h3>Разброс по seed · {split}</h3><p>Слева от нуля PPL первой модели ниже. Точки показывают отдельные пары при равных токенах, ромб — геометрическое среднее отношений в процентах относительно единицы. Отрезок отражает разброс при повторной выборке документов с фиксированными seed. Он не описывает разброс между обучениями.</p>')
            parts.append(paired_effects(effects,f'Парные изменения PPL · {split}'))
        if rows:
            parts.append(f'<h3>Парные сравнения · {split}</h3><p>Отношение PPL ниже единицы означает преимущество первой модели. Интервал учитывает документы, SD показывает разброс логарифма отношения между seed. Неполные пары предварительны.</p>')
            columns = ['Пара','Seed','PPL','95% по док.','SD log']
            if split=='dev':
                columns += ['PPL при равном времени','Скорость ×','95% при равном времени']
            else:
                columns.append('PPL ≤ ×1,03')
            columns.append('PPL × по seed 17 / 29 / 43')
            parts.append(table(columns, rows))
            if criteria:
                parts.append('<h3>Пороговые проверки · dev</h3><p>Только полные тройки. Экономия ≥20% и ускорение обучения ≥20% требуют отношения PPL ≤1,03 на равных токенах. Для улучшения PPL ≥3% нужны равные параметры и время. Прочерк означает разное число параметров. Если интервал по документам пересекает порог качества, вывод неустойчив. Последняя колонка показывает изменение времени на одинаковое число токенов.</p>')
                parts.append(table(['Пара','Экономия','Улучшение','Ускорение','Δ времени'], criteria))
    if count == 27:
        parts.append(sensitivity(groups))
    for names in (('dense','narrow','shared','tied'), ('shared','evo','evo_random','hier','flat')):
        shared = sorted(set.intersection(*(set(groups[k]) for k in names)))
        if shared:
            data = {k: [groups[k][s] for s in shared] for k in names}
            parts.append('<h3>Кривые dev · seed '+', '.join(map(str,shared))+'</h3><p>Геометрическое среднее PPL на логарифмической оси. По времени показаны средние секунды на каждой отметке.</p>')
            parts.extend([curves(data),curves(data,True)])
    return ''.join(parts)


def duplicate_summary(runs):
    rows, differences = [], []
    totals = [0,0]
    for seed in (*SEEDS,61,73,89):
        pair = [runs.get(f'{k}_{seed}') for k in ('evo','evo_random')]
        if not all(pair):
            continue
        stats = [repeated_addresses(run) for run in pair]
        for j,(weighted,_,_) in enumerate(stats):
            totals[j] += weighted
        rows.append([seed,*(' '.join(map(str,m[1])) for m in stats),
                     *(f'{m[0]/(4096*24):.3%}' for m in stats),
                     f"{pair[0]['ppl']/pair[1]['ppl']-1:+.3%}"])
        for step,a,b in zip((409,819,1228,1638,2048,2457),stats[0][2],stats[1][2]):
            if a!=b:
                differences.append([seed,step,' '.join(map(str,a)),' '.join(map(str,b))])
    if not rows:
        return ''
    n = len(rows)*4096*24
    return ('<h3>Повторные адреса внутри слоя</h3>'
            '<p>В каждом слое из четырёх вызовов вычитаем число разных адресов. Начальная карта без повторов. '
            'В таблице приведено число повторов по всей сети после шагов 409, 819, 1228, 1638, 2048 и 2457. '
            'Для долей взвешиваем каждую карту по числу шагов до следующего изменения. Все 24 вызова выполняются.</p>'
            +table(['Seed','B после операций','Random после операций','Доля B','Доля random','Δ PPL B / random'],rows)
            +f'<p>На {n} вызовов в каждом варианте пришлось {totals[0]} повторов у B ({totals[0]/n:.3%}) и {totals[1]} у random ({totals[1]/n:.3%}). '
            'Обе схемы использовали 6 → 7 → 8 → 7 → 8 → 7 → 8 активных блоков. Одновременно менялись веса и маршруты, поэтому приписать разницу PPL одним повторам нельзя.</p>'
            +f'<details><summary>Различия по слоям в {len(differences)} из {6*len(rows)} состояний после операций</summary>'
            +table(['Seed','Шаг','Уникальных по слоям B','Уникальных по слоям random'],differences)+'</details>')


def history(runs):
    selected = [r for seed in SEEDS for key in ('evo', 'evo_random')
                if (r := runs.get(f'{key}_{seed}'))]
    if not selected:
        selected = [runs['pevo']]
    parts = ['<h2>B · Происхождение блоков</h2><p>Из восьми физических мест вначале занято шесть. В основной серии время и тип операции заданы заранее. Медиана косинусов по трём соседним шагам определяет выбор пары для разделения в направленном варианте. Операция происходит даже при положительной медиане. Случайный контроль повторяет расписание.</p>']
    summary = []
    for run in selected:
        events = evolution_history(run)
        medians = [e['median'] for e in events if e['op']=='split']
        counts = [sum(run['rows'][-1]['routes'], []).count(i) for i in range(8)]
        routes = [sorted(r) for r in run['rows'][-1]['routes']]
        matches = [f'{i} и {j}' for j,row in enumerate(routes) for i in range(j) if row==routes[i]]
        summary.append([run['name'], ', '.join(matches) or '—', sum(x<0 for x in medians), sum(len(e['moved']) for e in events),
                        ' · '.join(map(str,counts)), f'{100*max(counts)/sum(counts):.1f}%'])
    parts.append(table(['Запуск','Совпавшие слои без учёта порядка портов','Отрицательных из 4','Переназначения','Вызовы блоков 0–7','Макс. доля'], summary))
    parts.append('<p>История первого запуска в таблице. Индекс ₀ означает исходный блок, @ обозначает шаг создания новой версии. Адрес — номер слоя и порта с нуля. При удалении вызовы переводятся на сохранившийся блок.</p>')
    lines = []
    for e in evolution_history(selected[0]):
        source = e['source']
        if e['op']=='merge':
            source += ' + '+e['target']
        sites = ', '.join(f'{i//4}.{i%4}' for i in e['moved'])
        action = {'split':'Разделение', 'merge':'Слияние','prune':'Удаление'}[e['op']]
        lines.append([e['step'],action,source,e['result'],sites,e['active'],
                      '—' if e['median'] is None else f"{e['median']:+.4f}"])
    parts.append(table(['Шаг','Операция','Откуда','Куда','Адреса','Активны','Медиана cos'],lines))
    parts.append(assembly(selected[0]))
    parts.append(duplicate_summary(runs))
    return ''.join(parts)


def graphs(runs):
    parts = ['<h2>Карта общей библиотеки</h2><p>Цвет и номер обозначают один и тот же набор весов внутри одной модели. Число после × показывает количество вызовов за прямой проход. Слои читаются сверху вниз, ∥ означает параллельные ветви.</p>']
    for variant, caption in [('shared','A · Параллельные вызовы'), ('hier','C · Две стадии')]:
        run = runs.get(variant+'_17') or runs['p'+variant]
        parts += [f'<h3>{caption}</h3><p>Финальный граф из <code>{escape(run["name"])}</code>.</p>', assembly(run)]
    if runs.get('shared_17'):
        routes = runs['shared_17']['rows'][-1]['routes']
        count = len({tuple(sorted(row)) for row in routes})
        pairs = [f'{i} и {j}' for j in range(8) for i in range(j)
                 if all(row.count(i)==row.count(j) for row in routes)]
        parts.append(f'<p>В A при seed 17 после сортировки портов остаётся {count} различных наборов блоков на шесть слоёв. Блоки с одинаковой частотой в каждом слое образуют пары {", ".join(pairs) or "—"}. Причина разрыва PPL между dense и independent пока не установлена.</p>')
    parts.append('<p>В C пары блоков вызываются вместе. Слои 0 и 2 повторяют цепочку, как и слои 1 и 3. Слои 4 и 5 соединяют первую стадию одной цепочки со второй стадией другой. Граф задан до обучения. Масштаб инициализации выходных весов C и flat одинаков, но в √12 раз больше, чем у A. Сопоставление C и A одновременно меняет этот масштаб и архитектуру. У A, independent и широкого dense масштаб одинаков. На CPU при seed 17 после переноса весов dense в independent логиты совпали в FP64. После одного шага AdamW максимальная абсолютная разность логитов составила 4,28·10⁻¹⁴. Это проверка переноса весов. При независимой инициализации траектории могут расходиться.</p><p>В дополнительном контроле stage_scale=dense стандартное отклонение выходных весов C и flat снижено до 0,01042. Измеренный на CPU среднеквадратичный выход FFN при seed 17 составил 0,123 у обеих моделей против 0,174 у A. Во второй стадии C используется половина ширины FFN. Выравнивание масштаба весов сохраняет различие амплитуд выхода.</p>')
    return ''.join(parts)


def retrieval(root):
    logs = retrieval_logs(root)
    missing = sorted(RETRIEVAL_KEYS - logs.keys())
    status = f'<h2>Поиск продолжения статьи · test</h2><p>Проверено {len(logs)} из 12 уникальных запусков.'
    if missing:
        status += ' Ожидаются ' + ', '.join(f'{k} {s}' for k,s in missing) + '.'
    status += '</p>'
    if not logs:
        return status
    rows = []
    for kind in ('dense','narrow','tied','shared'):
        group = [logs[kind,s] for s in SEEDS if (kind,s) in logs]
        if not group:
            continue
        diff = [100*(logs['shared',s]['r1']-logs[kind,s]['r1'])
                if (kind,s) in logs and ('shared',s) in logs else None for s in SEEDS]
        rows.append([kind,len(group),group[0]['params'],f"{fmean(r['train_s'] for r in group):.2f}",
                     *(f"{fmean(r[k] for r in group):.4f}" for k in ('r1','r10','mrr')),
                     ' / '.join('—' if d is None or kind=='shared' else f'{d:+.2f}' for d in diff)])
    contrasts = ''
    if not missing:
        intervals = []
        for control in ('dense','narrow','tied'):
            diff,lo,hi = query_bootstrap(logs,control)
            intervals.append([control,f'{diff:+.3f}',f'{lo:+.3f} … {hi:+.3f}'])
        contrasts = ('<p>Дополнительная оценка неопределённости использует 2000 повторных выборок из 512 запросов с возвращением. Для всех моделей и seed в каждом повторе взяты одни и те же запросы. Набор ответов и обученные веса фиксированы. Интервалы не учитывают повторное обучение или замену набора ответов.</p>'
                     +table(['Контроль','Средняя Δ Recall@1, п.п.','95% по запросам, п.п.'],intervals))
    return (status +
            '<p>Отдельное обучение с нуля на 5851 паре WikiText-103. Для каждого из 512 запросов '
            'выбирается продолжение среди 512 ответов. При равенстве оценок взят последний ранг. '
            'Случайный Recall@1 равен 0,00195. Метрики пересчитаны из рангов после восьми эпох '
            'и усреднены по завершённым запускам. Разность Recall@1 дана в процентных пунктах '
            'для shared минус указанная модель по seed 17, 29, 43.</p>'
            +table(['Модель','N','Параметры','Секунды','Recall@1','Recall@10','MRR','Δ по seed'],rows)+contrasts)


def mechanism_checks(runs):
    parts = []
    details, fixed, replay = adaptive_comparisons(runs)
    if details:
        parts.append('<h3>Адаптивная эволюция · dev</h3><p>В шести заданных точках модель может отказаться от изменения. Под банк выделено восемь мест. У фиксированного контроля число блоков равно итоговому числу активных мест. При меньшем банке он физически компактнее. Случайный контроль повторяет шаги и типы принятых операций, меняя выбор блоков.</p>')
        parts.append(table(['Seed','Разделения','Слияния','Удаления','Отказы','Итог K','Контроль K','Повтор проверен'],details))
        rows = []
        shared = compare(extra_group(runs,'ad'),main_series(runs)['shared'])
        for name,comp in [('A8',shared),('Фиксированный K',fixed),('Случайный повтор',replay)]:
            if comp:
                lo,hi = comp['ci95']
                rows.append([name,', '.join(map(str,comp['by_seed'])),f"{comp['ratio']:.4f}",
                             f'{lo:.4f}–{hi:.4f}',f"{comp['speed_ratio']:.3f}",
                             f"{comp['time_ratio']:.4f}" if 'timed' in comp else '—',
                             '–'.join(f'{v:.4f}' for v in comp['timed']['ci95']) if 'timed' in comp else '—'])
        if rows:
            parts.append(table(['Контроль','Seed','PPL ad / контроль','95% по док.','Скорость ×','PPL × при равном времени','95% по времени'],rows))
        if fixed and replay and len(fixed['by_seed'])==len(replay['by_seed'])==3:
            parts.append(f'<p>При равных токенах изменение PPL адаптивной B относительно фиксированного банка конечной ёмкости составило {100*(fixed["ratio"]-1):+.2f}%, а относительно случайного повтора тех же операций {100*(replay["ratio"]-1):+.2f}%. Размер фиксированного банка выбирался по итогу каждой траектории. Вывод о выборе блоков опирается на сравнение со случайным повтором.</p>')
    checks = skip_checks(runs)
    if checks:
        trigger = checks[0]['hier_skip','hier']['ratio']
        parts.append(f'<h3>Дополнительный путь в C · dev</h3><p>На исходных трёх seed отношение PPL hier_skip к hier составило {trigger:.4f}. Порог для повтора на seed 61, 73 и 89 равен 0,97. Условие {"выполнено" if trigger<=.97 else "не выполнено"}.</p>')
        if len(checks)==2:
            rows = []
            wins = {}
            for (a,b),comp in checks[1].items():
                lo,hi = comp['ci95']
                passed = max(comp['by_seed'].values())<1 and comp['ratio']<=.97 and hi<1
                wins[b] = passed and comp['time_ratio']<=.97
                rows.append([f'{a} / {b}',*(f'{v:.4f}' for v in comp['by_seed'].values()),
                             f"{comp['ratio']:.4f}",f'{lo:.4f}–{hi:.4f}',f"{comp['time_ratio']:.4f}",
                             'да' if passed else 'нет'])
            parts.append('<p>На новых seed при равных токенах нужны три отношения ниже единицы, геометрическое среднее не выше 0,97 и верхняя граница интервала ниже единицы. Преимущество иерархии требует выполнения критерия относительно flat_skip и shared, а также отношения не выше 0,97 при равном времени в обоих сравнениях.</p>')
            parts.append(table(['Пара','61','73','89','PPL ×','95% по док.','При равном времени','Критерий по токенам'],rows))
            parts.append('<p>Преимущество иерархии по совместному критерию '+('подтверждено' if wins['flat_skip'] and wins['shared'] else 'не подтверждено')+'.</p>')
    return ''.join(parts)


def regime_summary(groups):
    """Compare shared against each within-regime control on the same three seeds."""
    controls = ('dense','independent','tied','narrow')
    regimes = (('', '256 · 4096'), ('long_', '256 · 8192'), ('large_', '384 · 4096'))
    if not all(set(groups.get(prefix+k,{}))==set(SEEDS)
               for prefix,_ in regimes for k in ('shared',*controls)):
        return ''
    rows = []
    for control in controls:
        for prefix,label in regimes:
            left,right = groups[prefix+'shared'],groups[prefix+control]
            ratios = {s:left[s]['ppl']/right[s]['ppl'] for s in SEEDS}
            omitted = [geometric_mean(v for s,v in ratios.items() if s!=drop) for drop in SEEDS]
            rows.append([control,label,*(f'{v-1:+.2%}' for v in ratios.values()),
                         f'{geometric_mean(ratios.values())-1:+.2%}',
                         f'{min(omitted)-1:+.2%} … {max(omitted)-1:+.2%}'])
    return ('<h3>Как меняется результат A при удвоении обучения и увеличении модели</h3>'
            '<p>В каждой строке у shared и контроля совпадают ширина представления, глубина и число шагов. В таблице указано изменение dev PPL при равных токенах. Минус означает преимущество shared. '
            'В последнем столбце поочерёдно исключали один seed и брали минимум и максимум геометрических средних '
            'отношений по двум оставшимся парам. Это проверка чувствительности к составу тройки. '
            'В основной серии здесь используются только исходные seed, повторы 61, 73 и 89 рассмотрены отдельно.</p>'
            +table(['Контроль','Ширина · шаги','17','29','43','Все три','Без одной пары'],rows))


def extra_series(runs):
    groups = main_series(runs)
    groups.update(width_groups(runs))
    pairs = [(k,'shared') for k in ('nearby','random_unique','local','shared_mean','learned','k6','ad')]
    pairs.extend((k,'shared') for k in ('ports2','ports8','ports16','shared12'))
    pairs += [('balanced16','ports16'),('balanced16','shared')]
    pairs.extend(('shared12',k) for k in ('tied12','narrow384','dense','independent'))
    pairs += [('local','tied'),('ad','evo'),('ad','evo_random')]
    pairs.append(('hier_both','shared'))
    pairs.extend(('hier_both',k) for k in ('dense','independent','tied','narrow'))
    pairs.append(('flat_both','dense'))
    for suffix in ('_scale','_skip','_both'):
        pairs.extend([('hier'+suffix,'flat'+suffix),('hier'+suffix,'hier'),('flat'+suffix,'flat')])
    for prefix in ('long_','large_','lowlr_'):
        pairs.extend((prefix+'shared',prefix+b) for b in ('dense','independent','tied','narrow'))
    pairs.extend(('long_evo','long_'+b) for b in ('evo_random','shared','dense'))
    scale_rows, scale = [], {}
    rows = []
    for a,b in pairs:
        for name in (a,b):
            if name not in groups:
                groups[name] = extra_group(runs,name)
        comp = compare(groups[a],groups[b])
        if not comp:
            continue
        seeds = sorted(comp['by_seed'])
        if a=='large_shared':
            control = b.removeprefix('large_')
            scale[control] = comp
            base = compare(groups['shared'],groups[control])
            for seed in seeds:
                timed = comp.get('timed',{}).get('by_seed',{}).get(seed)
                scale_rows.append([control,seed,
                                   f"{base['by_seed'][seed]-1:+.3%}",f"{comp['by_seed'][seed]-1:+.3%}",
                                   f"{base['timed']['by_seed'][seed]-1:+.3%}",
                                   f"{timed-1:+.3%}" if timed else '—',
                                   f"{min(groups['shared'][seed]['seconds'],groups[control][seed]['seconds']):.2f}",
                                   f"{min(groups[a][seed]['seconds'],groups[b][seed]['seconds']):.2f}"])
        lo,hi = comp['ci95']
        rows.append([f'{a} / {b}', ', '.join(map(str,seeds)),
                     ' / '.join(f"{groups[a][s]['ppl']:.3f}" for s in seeds),
                     ' / '.join(f"{groups[b][s]['ppl']:.3f}" for s in seeds),
                     f"{comp['ratio']:.4f}", f'{lo:.4f}–{hi:.4f}',
                     f"{comp['speed_ratio']:.3f}",groups[a][seeds[0]]['budget']['params'],
                     f"{comp['time_ratio']:.4f}" if 'timed' in comp else '—'])
    sections = []
    if rows:
        sections.append('<h2>Дополнительные проверки · dev</h2><p>Разведочные серии. Каждая строка включает только совпадающие seed. Отношение PPL первой модели ко второй агрегировано геометрически на равных токенах. Интервал получен повторной выборкой документов. Скорость измерена при обучении.</p>'
                        '<p>nearby меняет порядок слоёв, random_unique случайно меняет адреса без повторов внутри слоя, local разделяет банк между половинами сети. shared_mean делит градиенты на число обращений, learned обучает адреса, k6 уменьшает банк до шести блоков. ad меняет правила эволюции. Суффиксы scale и skip означают выравнивание масштаба выходных весов и дополнительную остаточную связь соответственно. </p><p>За 4096 шагов модель видит 33 554 432 разные целевые позиции, или 83,36% потока. В серии long за 8192 шага из 67 108 864 показов целей 40 250 412 приходятся на первый проход и 26 858 452 (40,02%) на повторный. Дважды показаны 66,73% позиций потока. Переход через начало происходит внутри шага 4914. При повторе позиция в окне длины 256 сдвигается на 44, поэтому контекст может измениться. Считаются позиции в потоке, а не разные слова или элементы словаря.</p><p>В плане large восемь слоёв ширины 384 и 4096 шагов. В shared каждый из 16 блоков используется дважды. В tied дважды используется каждая из четырёх полных FFN. У shared, tied и narrow по 11 606 400 параметров, на 31,38% меньше, чем у dense и independent (16 914 816). Оценка операций на токен у narrow составляет 24 778 752, у остальных 35 395 584. По сравнению с основной серией изменились также глубина и число обращений к блоку, поэтому влияние одной лишь ширины здесь выделить нельзя.</p>')
        if any(groups[k] for k in ('ports2','ports8','ports16','shared12','tied12','narrow384')):
            sections.append('<p>В серии ports число параллельных вызовов равно 2, 8 или 16 вместо 4. Банк содержит вдвое больше блоков, чем портов. При фиксированных 768 активных каналах сохраняются число параметров и матричные операции. В отдельной серии shared12 сравнивается с тремя связанными FFN и узкой сетью ширины 384 при одинаковом числе параметров.</p>')
        sections.append(table(['Пара','Seed','PPL первой','PPL второй','PPL ×','95% по док.','Скорость ×','Параметры первой','PPL × при равном времени'],rows))
    sections.append(regime_summary(groups))
    if scale_rows:
        sections.append('<h3>Ширина 256 и 384 · сравнение по отдельным seed</h3>'
                        '<p>Знак плюс означает более высокую PPL у shared. Каждый запуск проходит 4096 шагов. '
                        'Для каждой ширины отдельно берётся меньшее время обучения в паре и интерполируется dev NLL. '
                        'Этот бюджет зависит от моделей и отличается от фиксированного окна в 48 секунд.</p>')
        if len(scale_rows)==12:
            budgets = []
            for prefix,width in [('',256),('large_',384)]:
                shared = groups[prefix+'shared'][17]
                dense = groups[prefix+'dense'][17]
                a,b = shared['budget']['params'],dense['budget']['params']
                routes = shared['rows'][0]['routes']
                slots = sum(routes,[])
                budgets.append([width,len(routes),len(set(slots)),len(slots)//len(set(slots)),
                                f"{1-a/b:.2%}",f"{shared['tokens']/a:.3f}",f"{dense['tokens']/b:.3f}"])
            sections.append('<p>При одинаковых 33 554 432 обучающих токенах с ростом модели уменьшается число токенов на параметр. '
                            'Сравнение также меняет глубину и число вызовов каждого блока за проход.</p>')
            sections.append(table(['Ширина','Слоёв','Блоков A','Вызовов на блок','Экономия A','Токенов/параметр A','Токенов/параметр dense'],budgets))
            dense,ind = scale['dense'],scale['independent']
            low,high = ind['ci95']
            sections.append(f"<p>При экономии 31,38% параметров изменение PPL shared на равных токенах составляет "
                            f"{dense['ratio']-1:+.3%} относительно dense и {ind['ratio']-1:+.3%} относительно independent. "
                            f"Для independent интервал по документам при фиксированных seed составляет "
                            f"от {low-1:+.3%} до {high-1:+.3%}. "
                            + ("Он пересекает границу +3%, поэтому вывод о соблюдении допуска неустойчив. "
                               if low<=1.03<high else "")
                            + f"При равных параметрах и времени изменение PPL относительно tied составляет "
                            f"{scale['tied']['time_ratio']-1:+.3%}, относительно narrow {scale['narrow']['time_ratio']-1:+.3%}. "
                            "Серия оценивается только по dev.</p>")
        else:
            sections.append('<p>Пока нет трёх пар с каждым контролем, результаты предварительные.</p>')
        sections.append(table(['Контроль','Seed','Токены · 256','Токены · 384','Время · 256','Время · 384','Бюджет 256, с','Бюджет 384, с'],scale_rows))
    controls = ('dense','shared','tied','narrow','independent')
    for prefix,title in [('long_', '8192 шага'),('large_', 'Ширина 384')]:
        seeds = sorted(set.intersection(*(set(groups[prefix+k]) for k in controls)))
        if not seeds:
            continue
        data = {k:[groups[prefix+k][seed] for seed in seeds] for k in controls}
        sections.append(f'<h3>{title} · dev · seed {", ".join(map(str,seeds))}</h3>'
                        '<p>Геометрическое среднее PPL по общим для всех пяти моделей seed. Шкала PPL логарифмическая.</p>')
        sections.append(curves(data,repeat_at=40250412 if prefix=='long_' else None))
        if prefix=='long_':
            def gap(step):
                def loss(run):
                    point = next(r for r in run['curve'] if r['step']==step)
                    return point['nll_sum']/point['n_tokens']
                return math.expm1(fmean(loss(a)-loss(b) for a,b in zip(data['shared'],data['dense'])))
            sections.append(f'<p>Разница PPL shared относительно dense на шаге 4096 составляет {gap(4096):+.2%}, '
                            f'на шаге 5120 {gap(5120):+.2%}, на шаге 8192 {gap(8192):+.2%}. '
                            'Пунктир отмечает начало повторного прохода. Между двумя соседними оценками продолжается обучение, '
                            'поэтому разницу между ними нельзя приписать только повтору целей.</p>')
    long_b = []
    for seed in sorted(groups['long_evo'].keys() & groups['long_evo_random'].keys()):
        stats = [repeated_addresses(groups[k][seed]) for k in ('long_evo','long_evo_random')]
        long_b.append([seed,*(f'{r[0] / (8192*24):.3%}' for r in stats),
                       sum(a!=b for a,b in zip(stats[0][2],stats[1][2]))])
    if long_b:
        sections.append('<h3>Эволюция за 8192 шага</h3><p>Разведочная проверка B и случайного выбора с одинаковым расписанием. После шагов 819, 1638, 2457, 3276, 4096 и 4915 число активных блоков меняется с 6 до 7, 8, 7, 8, 7 и 8. Окно последнего разделения 4913–4915 пересекает начало повторного прохода на шаге 4914. Результаты этой серии анализируются отдельно от основных B. В таблице показана доля вызовов, повторяющих адрес внутри слоя, с учётом длительности каждого состояния. В последнем столбце подсчитаны состояния после изменений, где число уникальных адресов хотя бы в одном слое различается между моделями.</p>')
        sections.append(table(['Seed','B','Случайный выбор','Различий из 6'],long_b))
        if len(long_b)==3:
            diagnostics = []
            for kind,label in [('evo','B'),('evo_random','Случайный выбор')]:
                same = 0
                windows = []
                for seed in SEEDS:
                    short,extended = [[row['events'][0] for row in run['rows'] if row['event']=='evolution']
                                      for run in (runs[f'{kind}_{seed}'],groups['long_'+kind][seed])]
                    same += sum(a['after']==b['after'] for a,b in zip(short,extended,strict=True))
                    windows.extend(e['cosines'] for e in extended if e['op']=='split')
                if len(windows)!=12 or any(len(w)!=3 for w in windows):
                    raise ValueError('incomplete long split diagnostics')
                diagnostics.append([label,same,sum(sorted(w)[1]<0 for w in windows),sum(max(w)<0 for w in windows)])
            sections.append('<p>Сопоставили карты адресов после каждой из шести операций с картами коротких запусков '
                            'на тех же seed. Для каждого разделения в длинной серии проверили косинусы градиентов '
                            'выбранной пары за три шага. Отрицательные значения указывают на конфликт направлений. '
                            'Частота таких конфликтов описывает выбор пары и сама по себе не доказывает улучшения PPL.</p>')
            sections.append(table(['Модель','Совпадений карт из 18','Медиана < 0 из 12','Все три < 0 из 12'],diagnostics))
            outcomes = []
            for control,label in [('evo_random','Случайный выбор'),('shared','A'),('dense','Dense')]:
                effect = compare(groups['long_evo'],groups['long_'+control])
                if not effect or len(effect['by_seed'])!=3:
                    continue
                ratios = effect['by_seed']
                omitted = [geometric_mean(v for s,v in ratios.items() if s!=drop) for drop in SEEDS]
                outcomes.append([label,*(f'{ratios[s]-1:+.3%}' for s in SEEDS),
                                 f"{effect['ratio']-1:+.3%}",f"{effect['time_ratio']-1:+.3%}",
                                 f'{min(omitted)-1:+.3%} … {max(omitted)-1:+.3%}'])
            sections.append('<p>Изменение dev PPL у B относительно каждого контроля. Столбцы отдельных seed и диапазон '
                            'при исключении одной пары рассчитаны на равных токенах. Отрицательное значение означает '
                            'меньшую PPL у B.</p>')
            sections.append(table(['Контроль','17','29','43','По токенам','По времени','Без одной пары'],outcomes))
    rates = []
    for name in ('dense','shared','tied','narrow','independent'):
        lower = groups['lowlr_'+name]
        if lower:
            change = compare(lower,groups[name])
            rates.append([name,*(f'{change["by_seed"][s]-1:+.3%}' if s in lower else '—' for s in SEEDS),
                          f'{change["ratio"]-1:+.3%}' if len(lower)==3 else '—'])
    if rates:
        sections.append('<h3>Чувствительность к темпу обучения · dev</h3>'
                        '<p>В серии lowlr пиковый LR уменьшен с 0,003 до 0,0015. Для каждой модели показано изменение PPL к её исходному запуску на шаге 4096. Отрицательный знак означает меньшую PPL при сниженном LR. Основной выбор LR сохранён.</p>')
        sections.append(table(['Модель','17','29','43','По трём парам'],rates))
        low = compare(groups['lowlr_shared'],groups['lowlr_dense'])
        if low and len(low['by_seed'])==3 and 'time_ratio' in low:
            base = compare(groups['shared'],groups['dense'])
            outside = sum(value>1.03 for value in low['by_seed'].values())
            sections.append(f'<p>При исходном LR изменение dev PPL у A относительно dense составило {base["ratio"]-1:+.3%} '
                            f'на равных токенах. При LR 0,0015 оно составило {low["ratio"]-1:+.3%} на равных токенах '
                            f'и {low["time_ratio"]-1:+.3%} при равном времени. При сниженном LR допуск +3% на равных токенах '
                            f'превышен в {outside} из 3 пар. Эта проверка показывает чувствительность вывода об экономии к выбору LR.</p>')
    if any(groups[k] for k in ('ports2','ports8','ports16','balanced16')):
        info, maps = [], []
        for key in ('ports2','shared','ports8','ports16','balanced16'):
            for seed,run in groups[key].items():
                ports = run['config']['model'].get('ports',4)
                signatures,rank,largest = port_structure(run['rows'][-1]['routes'],ports)
                routes = run['rows'][-1]['routes']
                if key=='balanced16' or not any(name==key for name,_ in maps):
                    maps.append((f'{key} · {seed}' if key=='balanced16' else key,routes))
                info.append([key,seed,ports,ports*2,signatures,rank,largest])
        sections.append('<h3>Совместные вызовы блоков</h3><p>Каждый блок вызывается в трёх из шести слоёв. Возможны 20 троек глубин. Максимальная группа показывает, сколько блоков всегда вызываются вместе. Ранг вычислен по двоичной матрице вызовов «слой × блок». Сравнение ports16 и balanced16 сохраняет размеры и частоты вызовов, меняя распределение совместных вызовов.</p>')
        sections.append(table(['Модель','Seed','Порты','Блоки','Троек из 20','Ранг','Макс. группа'],info))
        sections.append('<p>Столбец 135 означает вызов блока в слоях 1, 3 и 5. Числа в ячейках показывают количество блоков, '
                        'цвет темнее при большей доле банка. Пустая ячейка означает ноль. Для фиксированных карт показана одна строка, '
                        'для случайных карт — отдельная строка на каждый seed.</p>')
        sections.append(port_triples(maps))
        if groups['ports16']:
            sections.append('<p>В ports16 по 14 блоков вызываются в слоях 1, 3, 5 и в слоях 2, 4, 6. '
                            'На эти две тройки приходится 28 из 32 блоков (87,5%). '
                            'У shared с четырьмя портами на них приходится 4 из 8 блоков (50%). '
                            'Число разных троек в обоих случаях равно шести.</p>')
    sections.append(mechanism_checks(runs))
    if groups['hier_both'] or groups['flat_both']:
        rows = []
        for kind in ('hier','flat'):
            values = stage_interaction(groups,kind)
            rows.append([kind,*(f'{values[s]:+.5f}' if s in values else '—' for s in SEEDS),
                         f'{math.fsum(values.values())/3:+.5f}' if len(values)==3 else '—'])
        sections.append('<h3>Взаимодействие масштаба весов и прямого пути · dev</h3>'
                        '<p>В серии both применены обе модификации. На шаге 4096 для каждого seed из суммы NLL обеих модификаций вместе и исходной модели вычитаем NLL вариантов scale и skip. Все величины даны в натах на токен по 60 документам. Отрицательное значение означает усиление суммарного эффекта, положительное означает ослабление. Это разведочная серия на исходных seed 17, 29 и 43. Сравнения both с dense, independent, tied и narrow добавлены после получения результатов. Вклад иерархии оценивается по паре hier_both и flat_both, где обе модификации совпадают.</p>')
        sections.append(table(['Схема','17','29','43','Среднее'],rows))
    motifs = motif_pairs(runs)
    available = []
    for seed in (61,73,89):
        pair = [runs.get(f'{kind}_{seed}') for kind in ('auto','flat')]
        if all(pair):
            auto,flat = [dev_subset(run['curve'][-1],8)['ppl'] for run in pair]
            available.append([seed,f'{auto:.4f}',f'{flat:.4f}',f'{auto/flat:.5f}'])
    if available:
        sections.append('<h2>Автоматический выбор цепочки · dev</h2><p>Маршрут выбрали по отключениям на документах 0–7 модели flat_17. На слоях 1 и 2 повторяется цепочка (0+5) → RMS → (6+7). Обмен вторых пар между слоями 2 и 5 сохранил частоту вызовов каждого блока. Веса обучали с нуля.</p>')
        sections.append(f'<p>Проверено пар {len(available)} из 3. Для основной оценки оставили документы 8–59, всего 282 176 целевых токенов. PPL рассчитана по суммарной NLL на этих позициях.</p>')
        sections.append(table(['Seed','Авто-C','Flat','Авто-C / flat'],available))
    if motifs:
        main = motifs[8]
        wins = sum(v<1 for v in main['by_seed'].values())
        sections.append(f'<p>На 52 документах изменение PPL авто-C относительно flat составило {100*(main["ratio"]-1):+.3f}%. Число пар с меньшей PPL у авто-C составило {wins} из 3.</p>')
        sections.append('<p>Полный dev включает документы отбора и служит дополнительной проверкой. Интервалы пересчитаны независимо по общему протоколу.</p>')
        rows = []
        for start, comp in motifs.items():
            lo,hi = comp['ci95']
            rows.append([f'{start}–59',comp['tokens'],*(f'{v:.4f}' for v in comp['by_seed'].values()),
                         f"{comp['ratio']:.4f}", f"{comp['sd_log']:.4f}",f'{lo:.4f}–{hi:.4f}'])
        sections.append(table(['ID','Токены','61','73','89','PPL ×','SD log','95% по док.'],rows))
    reserve = reserve_pairs(runs)
    if reserve:
        sections.append('<h3>Дополнительные парные контроли · dev</h3>')
        if ('B / matched',0) in reserve:
            sections.append('<p>Для matched меняли только генератор случайных операций. Из 10 000 кандидатов на seed выбрали первый с тем же числом разных адресов в каждом слое после каждой из шести операций B. Частоты отдельных адресов, состав пар и переназначенные порты могут различаться. Исходный random оценён отдельно.</p>')
        if ('auto / alt',8) in reserve:
            sections.append('<p>У альтернативной цепочки alt адреса на слоях 1 и 2 совпадают, как у auto. Изменены направление переноса и слой донора с 5 на 3. Вывод ограничен этими двумя картами. Основное сравнение исключает документы отбора 0–7.</p>')
        rows = []
        for (name,start),c in reserve.items():
            for mode,m in [('Токены',c),('Время',c['timed'])]:
                rows.append([name,f'{start}–59',mode,', '.join(map(str,m['by_seed'])),
                             ' / '.join(f'{v:.4f}' for v in m['by_seed'].values()),
                             f"{m['ratio']:.5f}",f"{m['sd_log']:.5f}" if m['sd_log'] is not None else '—',
                             '–'.join(f'{v:.5f}' for v in m['ci95'])])
        sections.append(table(['Пара','ID','Бюджет','Seed','PPL × по seed','Среднее','SD log','95% по док.'],rows))
    return ''.join(sections)


def inference(root,runs):
    sections = []
    discarded = interrupted_training(root,runs)
    if discarded is not None:
        note = ('Исходный журнал ещё не сверён.' if discarded=='pending' else
                f'По исходному журналу исключено {discarded[0]:.6f} с повторно выполненной работы. Между последней исходной записью и возобновлением прошло {discarded[1]:.3f} с. Длительность фактического простоя GPU неизвестна.')
        sections.append('<h3>Возобновление narrow_43</h3><p>По сообщению пользователя, ноутбук находился в режиме сна с 05:50 до 07:12 UTC. По журналам нельзя установить момент и причину остановки удалённого процесса. Обучение возобновилось с контрольной точки шага 512. Интервалы 513–640 и 641–768 засчитаны один раз по журналу после восстановления. '+note+' Пауза между наблюдениями исключена из времени обучения.</p>')
    sections.append('<h2>Скорость вывода · BF16</h2><p>В каждой последовательности из dev 128 входных токенов и 32 заданных продолжения по одному с KV-кэшем. Логиты только последней позиции. Два раунда прогрева, затем десять с чередованием порядка моделей. В каждом раунде восемь повторов prefill. Повторы измеряют одну и ту же модель. Для каждого seed взята медиана времени, затем геометрическое среднее скоростей по seed. За единицу принят dense.</p>'
                    '<p>Скорость суммируется по всей группе. Задержка шага decode равна времени 32 шагов, делённому на 32. За один шаг каждая последовательность получает один токен. Для проверки KV вычисляется отношение нормы разности логитов к норме логитов полного прохода совместно по всей группе и двум позициям (127 и 159, нумерация с нуля). Порог для этого отношения — строго меньше 0,05. В таблице указан максимум по seed. Отдельные промежуточные позиции эта проверка не охватывает.</p>')
    if (root/'batch_decision.json').is_file():
        decision = json.loads((root/'batch_decision.json').read_bytes())
        extra = json.loads((root/'timed_decision.json').read_bytes())
        completed = batch_admission(decision,extra,load_jsonl(root/'timed_queue.jsonl'),
                                    load_jsonl(root/'runs/measurement.jsonl'))
        outcome = f'разрешена, завершено заданий {completed} из 6' if decision['go'] else 'пропущена'
        sections.append(f"<p>До автостопа оставалось {decision['remaining']:.2f} с при пороге 210 с. "
                        f"Серия для групп 16 и 64 {outcome}.</p>")
    for batch in (1,16,64):
        by_seed = {}
        for seed in SEEDS:
            path = (root/'runs'/f'bench_{seed}.jsonl' if batch==1 else
                    root/'batched'/f'b{batch}_{seed}.jsonl')
            if path.is_file():
                record = bench_seed(load_jsonl(path),seed,batch=batch)
                if record:
                    by_seed[seed] = record
        if not by_seed:
            continue
        rows = []
        for kind in next(iter(by_seed.values())):
            row = [kind]
            for phase in ('prefill','decode'):
                vals = [b[kind][phase] for b in by_seed.values()]
                ratios = [b[kind][phase]/b['dense'][phase] for b in by_seed.values()]
                row.extend([round(geometric_mean(vals)),f'{geometric_mean(ratios):.3f}'])
            row.extend([f"{geometric_mean(b[kind]['step_ms'] for b in by_seed.values()):.3f}",
                        f"{max(b[kind]['error'] for b in by_seed.values()):.5f}"])
            rows.append(row)
        sections.append(f'<h3>Batch {batch} · seed {", ".join(map(str,by_seed))} · KV {batch*1.5:g} МиБ на модель</h3>')
        sections.append(table(['Модель','Prefill, ток/с','× dense','Decode, ток/с','× dense','Шаг decode, мс','Ошибка KV'],rows))
    return ''.join(sections)


def routing_diagnostics(root,runs):
    parts = []
    paths = [root/'runs'/name/'diagnose.json' for name in ('shared_17','nearby_17')]
    groups = main_series(runs)
    if all(path.exists() for path in paths):
        from statistics import median
        med,changes = match_gradients(*(json.loads(path.read_bytes()) for path in paths))
        rows = []
        for code,label in [('closer','Сократилось'),('same','Сохранилось'),('farther','Выросло')]:
            values = changes[code]
            rows.append([label,len(values),sum(v>0 for v in values),sum(v<0 for v in values),
                         f'{median(values):+.4f}'])
        parts.append('<h3>Расстояние между вызовами одного блока</h3>'
                     '<p>В nearby строки графа A переставлены в порядке 0, 2, 4, 1, 3, 5. Сопоставлены 24 пары вызовов по адресу блока, исходному набору портов и позиции внутри него. '
                     f'На одном пакете из 2048 позиций dev для seed 17 медиана косинуса между градиентами выходных весов изменилась с {med[0]:.3f} до {med[1]:.3f}.</p>')
        parts.append(table(['Расстояние','Пар','Косинус вырос','Косинус снизился','Медиана Δ'],rows))
        cmp = compare(extra_group(runs,'nearby'),groups['shared'])
        if cmp and len(cmp['by_seed'])==3:
            parts.append(f'<p>На полном dev по трём seed изменение PPL nearby относительно A составило {100*(cmp["ratio"]-1):+.3f}% при равных токенах и {100*(cmp["time_ratio"]-1):+.3f}% при равном времени. Большая согласованность градиентов на этом пакете не сопровождалась улучшением качества.</p>')
    batches = batch_gradients(root,runs)
    if batches:
        from statistics import median,stdev
        held = [r['delta'] for r in batches[1:]]
        parts.append('<h3>Проверка на других документах</h3><p>Группа 0–7 воспроизводит исходный замер. Остальные шесть групп не пересекаются. Из каждой статьи взято до 256 прогнозов. Для каждого пакета показана разность медиан nearby минус shared. Последние столбцы показывают долю пар с тем же знаком изменения, что в исходной группе. Пары одного пакета зависимы.</p>')
        rows = []
        for r in batches:
            rows.append([f"{r['ids'][0]}–{r['ids'][-1]}",r['tokens'],*(f'{x:.4f}' for x in r['med']),
                         f"{r['delta']:+.4f}",*(f"{r[k][0]}/{r[k][1]}" if rows else '—'
                                              for k in ('closer','farther','same'))])
        parts.append(table(['ID dev','Токены','A','nearby','Δ медиан','Сблизились','Разошлись','Без сдвига'],rows))
        parts.append(f'<p>На шести новых пакетах разность медиан положительна в {sum(x>0 for x in held)} случаях. Медиана разностей {median(held):+.4f}, диапазон от {min(held):+.4f} до {max(held):+.4f}, выборочное стандартное отклонение {stdev(held):.4f}. Все измерения относятся к одной паре моделей seed 17.</p>')
    learned = extra_group(runs,'learned')
    if len(learned)==3:
        counts = ', '.join(str(learned_changes(learned[s])) for s in SEEDS)
        cmp = compare(learned,groups['shared'])
        parts.append(f'<h3>Обучаемые адреса</h3><p>В каждом слое выбирались четыре блока из восьми. По журналам за 4096 шагов число замен адресов для seed 17, 29 и 43 составило соответственно {counts}. Считается каждый вошедший в набор адрес. При равных токенах изменение PPL относительно A составило {100*(cmp["ratio"]-1):+.2f}%.</p>')
    return ''.join(parts)


def interventions(root,runs):
    blocks, specialization, hierarchy = probe_rows(root,runs)
    if not (blocks or specialization or hierarchy):
        return ''
    parts = ['<h2>Что меняется при отключении блоков</h2><p>Проверки выполнены после обучения, без обновления весов. Все изменения NLL приведены в натах на токен относительно нетронутой модели. Положительное число означает ухудшение. Разные выборки и точность вычислений ограничивают сравнение между таблицами.</p>']
    if blocks:
        parts.append('<h3>Использование банка</h3><p>На 2048 токенах из начала восьми документов dev при FP32 поочерёдно обнуляли выход каждого блока во всех местах его вызова. Отдельно сдвигали строки карты на один слой либо увеличивали каждый адрес на один по модулю восемь. Эффективное число блоков равно экспоненте энтропии частот вызовов. Оно достигает восьми при равномерной нагрузке.</p>')
        parts.append(table(['Модель','Эфф. блоков','Ухудшений из 8','Мин. Δ','Макс. Δ','Сдвиг слоёв','Сдвиг адресов'],blocks))
    parts.append(routing_diagnostics(root,runs))
    if specialization:
        parts.append('<h3>Специализация после разделения</h3><p>На первых восьми полных документах dev (39 687 токенов, FP32) проверяли пары, обе ветви которых сохранились до конца обучения. Ветви меняли местами либо сводили к одной, выбирая лучшую из двух замен. Минимум взят по парам внутри запуска.</p>')
        parts.append(table(['Модель','Пар','Хуже при обмене','Хуже при связывании','Мин. Δ обмена','Мин. Δ связывания'],specialization))
        n = sum(row[1] for row in specialization)
        if len(specialization)==6 and all(row[1]==row[2]==row[3] for row in specialization):
            parts.append(f'<p>Все {n} пар пострадали при обоих вмешательствах. Роли разошлись и при случайном выборе разделений. Этот результат не устанавливает преимущества градиентного критерия.</p>')
    if hierarchy:
        parts.append('<h3>Зависимость между стадиями</h3><p>На тех же восьми документах с автоматическим выбором точности отключали выходы FFN двух слоёв отдельно и вместе. Взаимодействие равно совместному изменению за вычетом суммы отдельных. Последний столбец показывает единую для модели перестановку вторых стадий между слоями 0 и 3, 2 и 1. В flat отключались те же позиции.</p>')
        parts.append(table(['Модель','Слои','Сумма Δ','Вместе Δ','Взаимодействие','Обмен стадий Δ'],hierarchy))
        parts.append('<p>Чувствительность к перестановке показывает, что обученные стадии зависят от своих партнёров. Преимущество повторяющихся цепочек по качеству проверяется отдельно в парном сравнении C и flat.</p>')
    return ''.join(parts)


def navigation(content):
    links = []
    for anchor,label,title in (
        ('test','Test','Закрытая оценка языка · test'),
        ('stability','Устойчивость dev','Насколько устойчив результат A против dense на dev'),
        ('criteria','Пороги','Пороговые проверки · dev'),
        ('timed','48 секунд','Дополнительный прямой контроль · 48 секунд'),
        ('speed','Скорость вывода','Скорость вывода · BF16'),
        ('time','Учёт времени','Учёт времени'),
        ('extra','Контроли','Дополнительные проверки · dev'),
        ('a','A · Банк','A · Параллельные вызовы'),
        ('b','B · Эволюция','B · Происхождение блоков'),
        ('c','C · Стадии','C · Две стадии'),
        ('transfer','Перенос','Поиск продолжения статьи · test'),
        ('protocol','Протокол','Neural Mosaic XIII · Предрегистрация'),
    ):
        for tag in ('h2','h3'):
            heading = f'<{tag}>{title}</{tag}>'
            if heading in content:
                content = content.replace(heading,f'<{tag} id="{anchor}">{title}</{tag}>',1)
                links.append(f'<a href="#{anchor}">{label}</a>')
                break
    return ('<nav aria-label="Оглавление">'+''.join(links)+'</nav>' if links else '')+content


def build(root, *, with_lm_test=False):
    runs = collect(root,read_test=with_lm_test)
    meta = json.loads((root/'data/data.json').read_bytes())
    seal = check_selection(root,runs)
    if with_lm_test and (not seal or seal['tested']!=27):
        raise ValueError('LM test release requires the full sealed 27-run cohort')
    if with_lm_test:
        files = sorted((root/'runs').glob('*/test.jsonl'),key=lambda p:p.parent.name)
        manifest = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.parent.name}\n' for p in files)
        if hashlib.sha256(manifest.encode()).hexdigest() != 'f292f18f3206e626938144f71011e8b40894c4ce22a6f86e2648b1614ce85867':
            raise ValueError('LM test files differ from original release ae4449b')
    selection = ''
    if seal:
        selection = (f"<h2>Выбор по dev</h2><p>Лучший отдельный запуск {seal['best']} с PPL {seal['best_ppl']:.5f}. "
                     f"Минимальное геометрическое среднее PPL по трём seed у {seal['family']} ({seal['family_ppl']:.5f}). "
                     f"При повторной загрузке у {seal['exact']} из 27 моделей результаты всех документов "
                     "совпали точно. Для каждой модели изменение средней NLL не превысило 10⁻⁶. "
                     "Сверены SHA-256 в журналах оператора и списке выбора. Файлы весов остались на GPU-сервере. "
                     + ("Все 27 журналов test совпали по SHA-256 с исходной выгрузкой ae4449b.</p>" if with_lm_test
                        else "Закрытые оценки языковой модели в эту версию не включены.</p>"))
        if seal['retained']:
            saved = seal['retained']
            size = f"{saved['bytes']:,}".replace(',', ' ')
            selection += (f"<p>Для {seal['best']} оператор повторно проверил файл last.pt на сервере "
                          f"в {datetime.fromisoformat(saved['utc']).astimezone(timezone.utc):%H:%M:%S} UTC. "
                          f"Размер файла {size} байт совпал с записью загрузки. "
                          f"SHA-256 <code style='overflow-wrap:anywhere'>{saved['sha256']}</code> "
                          "совпал с журналом загрузки и списком выбора. Для аудита использованы метаданные оператора. "
                          "Размер файла отличается от объёма тензоров модели в таблицах.</p>")
    body = [primary(runs), selection, direct_time(root,runs), inference(root,runs), time_summary(root,runs), repeat_results(runs), extra_series(runs), retrieval(root),
            '<h2>Корпус WikiText-103</h2><p>Общий BPE на 4096 токенов. При оценке первый токен каждого документа служит контекстом. Остальные предсказываются один раз.</p>',
            table(['Разбиение', 'Документы', 'Токены', 'Цели оценки'],
                  [[k,v['docs'],v['tokens'],v['tokens']-v['docs'] if k!='train' else '—']
                   for k,v in meta['splits'].items()]), graphs(runs), history(runs), interventions(root,runs), calibration(runs), protocol()]
    return """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neural Mosaic XIII · Композиция с нуля</title>
<style>
body{background:#f5f5ef;color:#182937;margin:0 auto;padding:5vw;max-width:1040px;
font:18px/1.58 system-ui,sans-serif}h1,h2,h3{line-height:1.15;letter-spacing:-.035em}
h1{font-size:clamp(32px,5vw,54px)}h2{margin-top:2em;color:#11695e}
nav{display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin:1rem 0 1.5rem;font-size:16px}
nav a{color:#105f56;text-underline-offset:.2em;padding:.2em 0}nav a:focus-visible{outline:2px solid #11695e}
:target{scroll-margin-top:1em;background:#ffedbe}
header{padding:1rem;border-left:6px solid #edac45;background:white}
svg{display:block;min-width:720px;width:100%;background:white}p{max-width:78ch}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white;
font-size:16px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.6em .9em;
border-bottom:1px solid #dde4dc;white-space:nowrap}td:first-child,th:first-child{text-align:left}
th{background:#183948;color:white}tbody tr:hover{background:#eef7f4}
</style><body><small>RE-MOTIF &nbsp; / &nbsp; 16 ДЕКАБРЯ 2026</small>
<h1>Neural Mosaic XIII<br>Общие блоки с первого шага</h1>
""" + navigation("\n".join(body)) + "</body></html>\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, nargs='?', default=ROOT/'raw')
    parser.add_argument('--out', type=Path, default=ROOT/'REPORT-MOSAIC-13.html')
    parser.add_argument('--with-lm-test',action='store_true',
                        help='Include all 27 sealed LM test results in the final release')
    args = parser.parse_args()
    args.out.write_text(build(args.raw,with_lm_test=args.with_lm_test), encoding='utf8', newline='\n')
