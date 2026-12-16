"""Independent audit of the serial queue and sampled device, with separate clocks."""
import csv
import json
import math
from datetime import datetime, timezone

START = datetime.fromisoformat('2026-12-16T10:57:22.324252+00:00').timestamp()
STOP = 1797432600


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime('%H:%M:%S')


def integrate(rows):
    previous = None
    covered = busy = energy = peak = count = 0
    for t, util, mem, watts, temp in rows:
        if not all(map(math.isfinite, (t, util, mem, watts, temp))) or not (
                0 <= util <= 100 and mem >= 0 and watts >= 0):
            raise ValueError('invalid sample')
        if previous is None:
            first = t
        else:
            dt = t - previous[0]
            if dt <= 0:
                raise ValueError('sample order')
            if dt <= 5:
                covered += dt
                busy += dt * (previous[1] + util) / 200
                energy += dt * (previous[2] + watts) / 7200
        peak = max(peak, mem)
        previous = t, util, watts
        count += 1
    if not covered:
        raise ValueError('no telemetry coverage')
    return dict(first=first,last=t,count=count,covered=covered,busy=busy,energy=energy,peak=peak)


def queue(events):
    active = None
    end = START
    ok = failed = seconds = lost = 0
    for t, kind, *args in events:
        if kind == 'boot' and args[0] != STOP:
            raise ValueError('deadline changed')
        if kind == 'start':
            if active or not end <= t < STOP:
                raise ValueError('invalid start')
            active = args[0], t
        if kind == 'end':
            if not active or active[0] != args[0] or not t >= active[1]:
                raise ValueError('invalid end')
            elapsed = t - active[1]
            if args[1] == 0:
                ok += 1
                seconds += elapsed
            else:
                failed += 1
                lost += elapsed
            active = None
            end = t
    return dict(end=end,ok=ok,seconds=seconds,failed=failed,lost=lost,pending=bool(active))


def queue_breakdown(root,events,table):
    path = root/'queue_spans.json'
    if not path.is_file():
        return ''
    spans = json.loads(path.read_bytes())
    groups = spans['groups']
    gaps = []
    last = None
    for row in events:
        if row[1]=='end':
            last = row[0]
        elif row[1]=='start' and last is not None and row[0]-last>=1:
            gaps.append((last,row[0],row[2]))
    logged = spans['between_ge_1s']
    if len(gaps)!=len(logged) or any(
            key!=item['next'] or abs(b-a-item['seconds'])>1e-6
            or abs(datetime.fromisoformat(item['start']).timestamp()-a)>.001
            or abs(datetime.fromisoformat(item['end']).timestamp()-b)>.001
            for (a,b,key),item in zip(gaps,logged)):
        raise ValueError('queue spans differ from events')
    gap_table = table(['Конец процесса, UTC','Следующий старт, UTC','Следующее задание','Пауза, с'],
                      [[v['start'][11:23],v['end'][11:23],v['next'],f"{v['seconds']:.3f}"]
                       for v in logged]) if gaps else ''
    if any(key=='extra_combo_101' for _,_,key in gaps):
        gap_table += ('<p>Промежуток от последнего замера FP32 до первого запуска резерва '
                      'включает время до и во время смены оператора. Журнал не позволяет '
                      'приписать всю паузу передаче роли.</p>')
    labels = {'startup':'До первого запуска','success':'Успешные процессы',
              'failure':'Процессы с ошибкой','between':'Между процессами',
              'ongoing':'Текущий процесс','tail':'После последнего процесса'}
    rows = [[label,groups[k]['count'],f"{groups[k]['elapsed_s']:.3f}"] for k,label in labels.items()]
    return (f"<h3>Интервалы очереди до {spans['through']}</h3>"
            "<p>Время процессов с ошибкой учтено отдельно от простоя между процессами. "
            f"Промежутков между процессами длительностью от секунды — {len(spans['between_ge_1s'])}. "
            "Границы определены по событиям очереди, загрузка GPU измеряется отдельно.</p>"
            +table(['Интервал','Число','Секунды'],rows)+gap_table)


def section(root,table):
    if not all((root / name).exists() for name in ('gpu.csv','events.jsonl')):
        return ''
    with (root / 'gpu.csv').open() as f:
        samples = [tuple(map(float,row)) for row in csv.reader(f) if row]
        g = integrate(samples)
    with (root / 'events.jsonl').open() as f:
        events = [json.loads(line) for line in f if line.strip()]
        q = queue(events)
    return (f"""<h3>Очередь и загрузка GPU</h3>
<p>К {utc(q['end'])} UTC успешно завершено заданий — {q['ok']} за {q['seconds']:.1f} с
вместе с запуском процессов и оценкой. Неуспешных — {q['failed']} за {q['lost']:.1f} с.
Учтены только пары start/end. Таймер обучения приведён отдельно в таблице.</p>
<p>С {utc(g['first'])} до {utc(g['last'])} UTC получено {g['count']} отсчётов.
За {g['covered']:.1f} с покрытия средняя загрузка составила {100*g['busy']/g['covered']:.1f}%,
оценка энергии GPU — {g['energy']:.2f} Вт·ч, пик занятой памяти — {g['peak']:.0f} МиБ.
Интегрируем трапециями с учётом длительности интервалов. Пропуски более 5 с и время
вне границ записи исключены. Пропуски синхронизации не позволяют судить о простое GPU. Измерения относятся ко всей видеокарте.</p>""") + queue_breakdown(root,events,table) + phase_table(phases(samples,events),table) + recovery(root,samples,events)


def category(name):
    if name in ('a_probe','evo_probe'):
        return 'diagnostics'
    for prefix,label in [('kv_pilot_','kv_pilot'),('kv_','kv'),('b_probe_','diagnostics'),('profile_','diagnostics'),
                         ('restore','diagnostics'),('extra_wall_','extra_wall'),('wall_','wall'),
                         ('extra_combo_197_','reserve_lr'),('extra_','reserve'),
                         ('freeze','sealed'),('reveal','sealed')]:
        if name.startswith(prefix):
            return label
    if name.startswith('large_'):
        return 'large_lr' if '_197_' in name else 'large'
    if name.endswith('_rep17'):
        return 'replica'
    if name.endswith('_223'):
        return 'pilots'
    if '_197_' in name:
        return 'lr'
    if name.endswith(('_101','_113','_127','_139','_151','_163')):
        return 'main'
    return 'additional'


def phases(samples,events):
    from bisect import bisect_right
    queue(events)
    times = [s[0] for s in samples]
    totals = {}
    intervals = []
    cursor = times[0]
    begin = None
    for stamp,event,*args in events:
        if event == 'start':
            if cursor < min(stamp, times[-1]):
                intervals.append(('outside', cursor, min(stamp, times[-1])))
            begin = stamp
        elif event == 'end':
            intervals.append(('failed' if args[1] else category(args[0]), begin, stamp))
            cursor = max(times[0], stamp)
            begin = None
    if begin is not None:
        if begin < times[-1]:
            intervals.append(('pending', begin, times[-1]))
    elif cursor < times[-1]:
        intervals.append(('outside', cursor, times[-1]))
    for label,begin,stamp in intervals:
        group = totals.setdefault(label,dict(jobs=0,wall=0,covered=0,busy=0,energy=0))
        group['jobs'] += 1
        group['wall'] += stamp-begin
        for j in range(max(1,bisect_right(times,begin)),min(len(times),bisect_right(times,stamp)+1)):
            a,b = samples[j-1],samples[j]
            gap = b[0]-a[0]
            if gap>5:
                continue
            left = max(0,begin-a[0])
            right = min(gap,stamp-a[0])
            if left>=right:
                continue
            group['covered'] += right-left
            for key,index,scale in [('busy',1,100),('energy',3,3600)]:
                slope = (b[index]-a[index])/gap
                area = a[index]*(right-left)+slope*(right**2-left**2)/2
                group[key] += area/scale
    device = integrate(samples)
    for key in ('covered', 'busy', 'energy'):
        if not math.isclose(math.fsum(g[key] for g in totals.values()), device[key],
                            rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError('telemetry phase mismatch ' + key)
    return totals


def phase_table(groups,table):
    labels = dict(outside='Вне заданий', pending='Открытое задание', failed='Сбои',
                  replica='Повтор XIII',pilots='Пилоты',lr='Подбор d256',main='Равные токены',
                  diagnostics='Диагностика',wall='48 с',extra_wall='Доп. 48 с',
                  kv_pilot='Пилоты KV',kv='Основные измерения KV',
                  reserve_lr='Подбор LR резерва на dev',reserve='Резерв на dev',
                  large_lr='Подбор d384',large='Масштаб',sealed='Закрытый тест',additional='Прочее')
    rows = []
    for label,g in groups.items():
        rows.append([labels[label],g['jobs'] if label != 'outside' else '—',f"{g['wall']:.1f}",f"{g['covered']:.1f}",
                     f"{100*g['covered']/g['wall']:.1f}" if g['wall'] else '—',
                     f"{g['busy']:.1f}" if g['covered'] else '—',
                     f"{g['energy']:.2f}" if g['covered'] else '—'])
    return """<h3>Расход энергии по этапам</h3>
<p>Время заданий включает запуск процессов и оценку. Сбои и открытое задание выделены отдельно.
Для открытого задания учтено время до последнего отсчёта. Строка «Вне заданий» охватывает промежутки
между отсчётами, для которых в журнале очереди нет активного задания.
Мощность и загрузка на границах рассчитаны линейной интерполяцией между отсчётами.
Эквивалент занятости — интеграл доли загрузки по времени. Энергия указана только
для покрытых интервалов. До округления суммы покрытия, занятости и энергии сверены с интегралом по всей записи.</p>""" + table(
        ['Этап','Заданий','Всего, с','Покрыто, с','Покрытие, %','Занято, с','Вт·ч'],rows)


# Exact byte prefixes of append-only logs archived before the relay outage (#3981).
SNAPSHOT = {
    'gpu.csv': (109609, 'd68927d1cdb26f3e5d3c250ca6fd5dfcbb9791c6b87040a91570c2d4a32a545f'),
    'events.jsonl': (29664, '897299d7db886120b645223738158418c4d95083af8355c95a3ca5b6caecd5d1'),
    'two_stage_151/metrics.jsonl': (17350, 'ef5289d24b3d56332fce0980de6f237e7692fa035fcebb530af48441f937f36b'),
}
LAST_SAMPLE = 1797424922.7951028


def verify_prefixes(root, snapshot=SNAPSHOT):
    from hashlib import sha256
    for name,(size,digest) in snapshot.items():
        with (root/name).open('rb') as stream:
            prefix = stream.read(size)
        if len(prefix)!=size or sha256(prefix).hexdigest()!=digest:
            raise ValueError('snapshot #3981 prefix changed '+name)


def recovery(root,samples,events):
    if not (root/'two_stage_151/metrics.jsonl').is_file() or samples[-1][0]<LAST_SAMPLE:
        return ''
    verify_prefixes(root)
    html = '<h3>Проверка после потери связи</h3><p>Снимок на 12:42:02 UTC содержит 68 завершённых основных запусков. Сверены исходные байты журналов GPU, очереди и начатого two_stage_151.</p>'
    evidence = root/'reconnected.json'
    if not evidence.exists():
        return html+'<p>Время восстановления связи пока не подтверждено.</p>'
    stamp = datetime.fromisoformat(json.loads(evidence.read_bytes())['utc'])
    if stamp.tzinfo is None or stamp.timestamp()<=LAST_SAMPLE:
        raise ValueError('invalid reconnection timestamp')
    end = stamp.timestamp()
    if samples[-1][0]<end:
        return html+'<p>Выгрузка телеметрии пока не охватывает момент восстановления связи.</p>'
    times = [s[0] for s in samples if LAST_SAMPLE<=s[0]<=end]
    if not times or times[0]!=LAST_SAMPLE:
        raise ValueError('missing snapshot boundary')
    # Interpolate the boundary only when the original sampling interval is short.
    clipped = [s for s in samples if LAST_SAMPLE<=s[0]<=end]
    if clipped[-1][0]<end:
        a = clipped[-1]
        b = next(s for s in samples if s[0]>end)
        if b[0]-a[0]<=5:
            fraction = (end-a[0])/(b[0]-a[0])
            clipped.append((end,) + tuple(x+(y-x)*fraction for x,y in zip(a[1:],b[1:])))
    measured = integrate(clipped) if any(b[0]-a[0]<=5 for a,b in zip(clipped,clipped[1:])) else None
    detail = ''
    if measured:
        detail = (f' С учётом линейной интерполяции границы покрыто {measured["covered"]:.3f} с, '
                  f'интеграл загрузки GPU равен {measured["busy"]:.2f} с, '
                  f'потребление по датчику карты — {measured["energy"]:.2f} Вт·ч.')

    gaps = [b-a for a,b in zip(times,times[1:])]
    covered = math.fsum(dt for dt in gaps if dt<=5)
    longest = max([*gaps,end-times[-1]])
    markers = [e for e in events if LAST_SAMPLE<e[0]<=end]
    ok = sum(e[1]=='end' and e[3]==0 for e in markers)
    failed = sum(e[1]=='end' and e[3]!=0 for e in markers)
    boots = sum(e[1]=='boot' for e in markers)
    pauses = [b[0]-a[0] for a,b in zip(markers,markers[1:]) if a[1]=='end' and b[1]=='start']
    if pauses:
        detail += f' Максимальная пауза между завершением задания и стартом следующего — {max(pauses)*1000:.1f} мс.'
    return html+(f'<p>От последнего снимка до восстановления связи в {utc(end)} UTC прошло {end-LAST_SAMPLE:.3f} с. '
                 f'Полные интервалы между отсчётами до 5 с покрывают {covered:.1f} с. '
                 f'Наибольший промежуток без отсчётов равен {longest:.2f} с. '
                 f'Успешных завершений за период — {ok}, '
                 f'сбоев — {failed}, повторных запусков очереди — {boots}.{detail}</p>')
