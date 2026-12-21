"""Generate the standalone Russian XXI report from compact machine-readable results."""

import argparse
import hashlib
from html import escape
import json
import math
from pathlib import Path


DOMAINS = {'sql': 'SQL', 'python': 'Python', 'documents': 'Документы'}
STATES = {'proved': 'доказано', 'not_confirmed': 'не подтверждено', 'insufficient': 'данных мало'}
ARMS = {'shared2001': 'J30 shared 2001', 'dp6': 'DP6', 'frozen2001': 'Frozen 2001',
        'private2001': 'Private 2001', 'owner2001': 'Owner 2001', 'shared2002': 'J30 shared 2002',
        'shared2003': 'J30 shared 2003', 'teacher': 'Qwen4 FP8'}


def percent(value, signed=False):
    return format(value*100, '+.2f' if signed else '.2f').replace('.', ',')


def interval(bounds):
    return '[' + ' … '.join(percent(p, True) for p in bounds) + ']'


def table(headers, rows, caption):
    head = ''.join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = ''.join(
        '<tr><th scope="row">' + escape(str(row[0])) + '</th>'
        + ''.join('<td>' + escape(str(x)) + '</td>' for x in row[1:]) + '</tr>' for row in rows
    )
    return f'<div class="scroll"><table><caption>{escape(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def quality_block(quality):
    if not quality or 'domains' not in quality:
        if quality:
            return f'<p>Получено пар {quality.get("paired", 0)} из {quality.get("expected", 0)}. Итоговое сравнение требует полного покрытия.</p>'
        return '<p>Нет допущенной полной пары результатов свободной генерации.</p>'
    rows, graph = [], []
    for key, name in (*DOMAINS.items(), ('macro', 'Макро')):
        row = quality['macro'] if key == 'macro' else quality['domains'][key]
        rows.append((name, row.get('tasks', '—'), row.get('sources', '—'), percent(row['a_rate']),
                     percent(row['b_rate']), percent(row['difference'], True), interval(row['ci95'])))
        graph.append(f'<div class="barrow"><strong>{escape(name)}</strong><div><meter min="0" max="1" value="{row["a_rate"]:.7f}"></meter> {percent(row["a_rate"])}%</div>'
                     f'<div><meter class="control" min="0" max="1" value="{row["b_rate"]:.7f}"></meter> {percent(row["b_rate"])}%</div></div>')
    return table(['Домен', 'Пар', 'Источников', 'J30, %', 'DP6, %', 'Δ, п.п.', '95% ДИ, п.п.'], rows,
                 'Свободные greedy-ответы, одно испытание на задачу') + (
        '<p>Макро-доля даёт равный вес SQL, Python и документам. Двусторонний 95% ДИ построен по '
        '20 000 парным bootstrap-выборкам целых семейств внутри каждого домена. В каждой выборке '
        'использованы одни и те же семейства для J30 и DP6. Порог H1 выполнен, если нижняя граница '
        'макро-интервала строго выше нуля.</p>'
        '<div class="chart" role="group" aria-label="Доли правильных ответов по доменам">'
        '<div class="barrow"><strong>Домен</strong><strong>J30</strong><strong>DP6</strong></div>'
        + ''.join(graph) + '</div>'
    )


def pilot_block(pilot):
    if not pilot:
        return '<p>Нет открытого прикладного пилота.</p>'
    rows = []
    for arm, domains in pilot['open_generation_format'].items():
        for key, domain in DOMAINS.items():
            data = domains[key]
            def rate(field):
                return f'{data[field]}/{data["tasks"]} ({percent(data[field]/data["tasks"])}%)'
            rows.append((arm+' · '+domain, rate('eos'), rate('cap'), rate('empty'), rate('unparseable'),
                         rate('correct'), rate('correct_first_line_but_full_failed')))
    table_html = table(['Модель и домен', 'EOS', 'Предел токенов', 'Пусто', 'Неразбираемые', 'Верные',
                        'Верная первая строка при неверном полном ответе'], rows,
                       'Открытый пилот, по 12 задач на модель и домен')
    caps = sum(data['cap'] for domains in pilot['open_generation_format'].values() for data in domains.values())
    stops = sum(data['stopping_inconsistent'] for domains in pilot['open_generation_format'].values()
                for data in domains.values())
    total = sum(data['tasks'] for domains in pilot['open_generation_format'].values() for data in domains.values())
    return (table_html
            + f'<p>Предел токенов достигнут в {caps} из {total} ответов. Расхождений EOS и числа токенов '
            + f'с правилами остановки выявлено {stops}. Проверка первой строки выполнена дополнительно после пилота. '
            + 'В официальном подсчёте учтён полный ответ по закреплённому скорингу.</p>')


def mechanism_pairs_block(comparisons):
    sections = []
    for pair in comparisons:
        name = f'{ARMS.get(pair["a"], pair["a"])} / {ARMS.get(pair["b"], pair["b"])}'
        if 'domains' not in pair:
            sections.append(f'<p>{escape(name)} · получено пар {pair["paired"]} из {pair["expected"]}.</p>')
            continue
        rows = []
        for key, domain in (*DOMAINS.items(), ('macro', 'Макро')):
            row = pair['macro'] if key == 'macro' else pair['domains'][key]
            count = sum(x['tasks'] for x in pair['domains'].values()) if key == 'macro' else row['tasks']
            rows.append((domain, count, percent(row['a_rate']), percent(row['b_rate']),
                         percent(row['difference'], True), interval(row['ci95'])))
        sections.append(table(['Домен', 'Пар', 'Первая модель, %', 'Контроль, %', 'Δ, п.п.', '95% ДИ, п.п.'],
                              rows, name + ' · полные ответы'))
    return ''.join(sections)


def bank_census_block(integrity):
    if not integrity:
        return ''
    rows = [(ARMS[arm], result['blocks'], result['zero'], result['one'], result['multi'], result['edges'])
            for arm, result in integrity['census'].items()]
    return (table(['Модель', 'Блоки', '0 экспертов', '1 эксперт', '≥2 экспертов', 'Связи блок–эксперт'],
                  rows, 'Структура упакованных банков в слоях 24–39, 30 блоков на слой')
            + '<p>Эксперта учитывали в блоке при модуле упакованного коэффициента больше 0,01. '
              'Подсчёт описывает связи в весах. Частоты маршрутизации, величины вкладов в предсказание '
              'и раздельные градиенты экспертов в финальных слоях этими данными не измерены. '
              'Пробы градиентов отдельных экспертов в AUD-13 относятся к предыдущему этапу обучения.</p>')


def fit_block(fit):
    if not fit:
        return ''
    rows = [(ARMS[arm], data['selected'], data['executed'], data['parameters'])
            for arm, data in fit['steps_l24_l39'].items()]
    return ('<p>' + escape(fit['scope']) + '</p>'
            + table(['Модель', 'Шаг выбранного checkpoint', 'Выполнено шагов', 'Параметры обучения'], rows,
                    'Совместная подгонка L24–39, seed 2001')
            + '<p>' + escape(fit['stopping']) + '</p>')


def format_block(diagnostic):
    if not diagnostic:
        return '<p>Диагностика первой строки выполняется после фиксации полного первичного результата.</p>'
    rows = []
    for arm in diagnostic['arms']:
        outcomes = arm['domains']
        totals = {field:sum(row[field] for row in outcomes.values()) for field in outcomes['sql']}
        for key,name in (*DOMAINS.items(), ('total','Всего')):
            outcome = totals if key=='total' else outcomes[key]
            rows.append((arm['arm']+' · '+name, outcome['tasks'], outcome['full_answer_correct'],
                         outcome['first_line_correct'], outcome['first_line_only_correct'],
                         outcome['full_answer_only_correct'], outcome['unparseable_full'], outcome['eos'],
                         outcome['cap'], outcome['empty'], outcome['timeout'], outcome['errors']))
    shared, dp6 = (next(arm['rows'] for arm in diagnostic['arms'] if arm['arm'] == name)
                   for name in ('shared2001', 'dp6'))
    unique_full = {'J30': [0, 0], 'DP6': [0, 0]}
    for left, right in zip(shared, dp6, strict=True):
        if left['id'] != right['id']:
            raise ValueError('format diagnostics contain different tasks')
        if left['full_answer_correct'] != right['full_answer_correct']:
            counts = unique_full['J30' if left['full_answer_correct'] else 'DP6']
            counts[0] += 1
            counts[1] += left['first_line_correct'] == right['first_line_correct'] == 1
    crosses = [(arm, total, both) for arm, (total, both) in unique_full.items()]
    return (table(['Модель и домен', 'Задач', 'Верные полные ответы', 'Верные первые строки',
                   'Верна только первая строка', 'Верен только полный ответ', 'Неразбираемые полные ответы',
                   'EOS', 'Предел токенов', 'Пустые', 'Таймауты', 'Ошибки'], rows,
                  'Отдельная диагностика формы ответа')
            + table(['Модель', 'Верный полный ответ только у этой модели', 'Среди них первая строка верна у обеих'],
                    crosses, 'Переход между оценками на тех же 300 задачах')
            + '<p>Для каждого сохранённого ответа показаны две отдельные оценки. При таймауте или ошибке '
            + 'обе оценки равны нулю. Первичный H1 вычислен по полным ответам.</p>')


def raw_examples_block(examples):
    if not examples:
        return ''
    output = ['<p>Показана первая подходящая задача в порядке манифеста для каждого случая. Ответы '
              'воспроизведены из строк с проверенными SHA.</p>']
    for case in examples['examples']:
        output.append(f'<details><summary>{escape(case["label"])} · {escape(case["id"])}</summary>')
        for response in case['answers']:
            title = f'{response["arm"]} · полный балл {response["full_score"]} · первая строка {response["first_line_score"]}'
            output.append(f'<h3>{escape(title)}</h3><pre>{escape(response["text"])}</pre>')
        output.append('</details>')
    return ''.join(output)


def continuity_block(integrity):
    if not integrity:
        return ''
    labels = {'shared2001':'J30', 'dp6':'DP6'}
    rows = [(labels[arm], values['rows'], ' + '.join(str(s['rows']) for s in values['segments']))
            for arm,values in integrity['arms'].items()]
    checkpoints = [(labels[record['arm']], record['incident_utc'], record['rows'],
                    record['ledger_sha256']) for record in integrity['retained_checkpoints']]
    return (table(['Модель','Уникальных ответов','Записи по попыткам'],rows,'Итоговые коммиты по журналу')
            + table(['Модель','Разрыв UTC','Сохранённых строк','SHA ведомости'],checkpoints,'Хеши сохранённых ответов')
            + '<p>Watchdog трижды остановил вычисления при отказе чтения heartbeat XX. '
              'Сверены байты сохранённых ответов и ровно одна итоговая запись для каждого ID. '
              'Первую ведомость SHA для J30 сняли после возобновления. Времена и события записи этих '
              '244 ответов предшествовали разрыву. Ведомости DP6 сняли до продолжения.</p>')


def speed_block(speed):
    if not speed or not any(row['effects'] for row in speed['by_length']):
        return '<p>Нет полной серии парных замеров скорости.</p>'
    rows = []
    for row in speed['by_length']:
        stats = row['effects']
        if not stats:
            continue
        decode, ttft = stats['decode_tps'], stats['ttft_s']
        rows.append((row['length'], row['complete_sources'], percent(decode['change'], True),
                     interval(decode['ci95']), percent(ttft['change'], True), interval(ttft['ci95'])))
    plot = []
    effects = [row for row in speed['by_length'] if row['effects']]
    scale = max(.10,max(abs(row['effects']['decode_tps']['change']) for row in effects))
    for row in effects:
        value = row['effects']['decode_tps']['change']
        width = abs(value)/scale*45
        left = 50-width if value < 0 else 50
        plot.append(f'<div class="speed-row"><strong>{row["length"]}</strong><div class="speed-track">'
                    f'<span style="left:{left:.3f}%;width:{width:.3f}%"></span></div>'
                    f'<span>{percent(value,True)}%</span></div>')
    explanations = []
    for row in effects:
        length = row['length']
        ordinary = speed.get('fixed_descriptive_medians',{}).get(str(length))
        if not ordinary:
            continue
        a = ordinary['shared2001']['median_decode_tps']
        b = ordinary['dp6']['median_decode_tps']
        paired = row['effects']['decode_tps']['change']
        if (a-b)*paired < 0:
            lower = sum(source['effects']['decode_tps'] < 0 for source in row['raw_blocks'])
            total = len(row['raw_blocks'])
            explanations.append(
                f'<p>При {length} токенах медианы всех прогонов по моделям составили {a:.3f} и {b:.3f} ток/с '
                f'для J30 и DP6. Парная оценка {percent(paired,True)}% получена усреднением отношений медиан '
                f'внутри источников. В {lower} из {total} источников это отношение было ниже единицы.</p>'
            )
    return (table(['Контекст', 'Источников', 'Δ decode, %', '95% ДИ', 'Δ TTFT, %', '95% ДИ'], rows,
                  'Парное изменение J30 относительно DP6, 256 шагов после первого токена')
            + '<p>Единица пересчёта — целый префикс на данной длине. После прогрева выполняли '
              'прогоны в порядке ABBA или BAAB. Для каждого префикса вычисляли отношение медиан двух моделей '
              'и вычитали единицу. Оценка усредняет эти изменения. 20 000 выборок целых блоков префиксов '
              'дали парные 95% интервалы отдельно для каждой длины.</p>'
              '<p>Практический порог требует прироста decode ≥10%, нижней 95% границы прироста &gt;0 '
              'и верхней 95% границы изменения TTFT ≤+5% на каждой длине. Нижняя 95% граница разницы '
              'качества должна быть ≥−2 п.п. Сопоставимость требует одного движка, batch 1, одинаковых '
              'контекстов, токенов, размера чанка и бюджета памяти, с независимой проверкой полной '
              'физической CUDA-резидентности. Загрузка и прогрев отделены от измеряемых фаз.</p>'
            + '<div class="chart" role="group" aria-label="Парные изменения скорости декодирования по контексту">'
            + ''.join(plot) + '</div>' + ''.join(explanations))


def speed_diagnostics_block(speed):
    if not speed:
        return ''
    output = ''
    if speed.get('fixed_descriptive_medians'):
        rows = []
        for length, profiles in sorted(speed['fixed_descriptive_medians'].items(),key=lambda x:int(x[0])):
            for arm, r in profiles.items():
                rows.append((length, arm, f'{r["median_decode_tps"]:.3f}', f'{r["median_prefill_s"]:.3f}',
                             f'{r["median_ttft_s"]:.3f}', f'{r["median_p50_step_ms"]:.1f}', f'{r["median_p95_step_ms"]:.1f}'))
        output += table(['Контекст','Модель','Декодирование, ток/с','Prefill, с','TTFT, с','p50 шага, мс','p95 шага, мс'],
                        rows, 'Медианы по прогонам каждого профиля')
    if speed.get('observed_weight_storage'):
        rows = [(arm, data['weight_storage'], data['routed'], data['ple_cuda'], data['ple_cpu_mmap'],
                 f'{speed["assembly_median_s"][arm]:.2f}')
                for arm, data in speed['observed_weight_storage'].items()]
        output += table(['Модель','Загруженные веса, Б','Routed, Б','PLE CUDA, Б','PLE CPU, Б','Медиана сборки, с'],
                        rows,'Байты тензоров и измеренное время сборки профиля')
    if speed.get('coverage'):
        rows = [(length, row.get('fixed_decode',0), row.get('real_generation',0),
                 row.get('eos',0), row.get('token_limit',0), row.get('wddm_before_and_after',0))
                for length,row in sorted(speed['coverage'].items(),key=lambda x:int(x[0]))]
        output += table(['Контекст','Фиксированные прогоны','Свободные прогоны','EOS','Предел токенов',
                         'Снимки WDDM до и после'], rows, 'Покрытие отдельных замеров')
    if speed.get('real_generation'):
        rows = [(row['context'], row['arm'], row['stop'], row['observations'],
                 f'{row["median_elapsed_s"]:.3f}', f'{row["median_output_tokens"]:g}')
                for row in speed['real_generation']]
        output += table(['Контекст','Модель','Остановка','Прогонов','Медиана, с','Медиана токенов'], rows,
                        'Медианное время свободной greedy-генерации')
    if speed.get('wddm_snapshots'):
        rows = [(row['context'], row['arm'], row['observations'], f'{row["max_dedicated_bytes"]/2**20:.1f}',
                 f'{row["max_shared_bytes"]/2**20:.1f}') for row in speed['wddm_snapshots']]
        output += table(['Контекст','Модель','Снимков','Макс. dedicated, МиБ','Макс. shared, МиБ'], rows,
                        'Память процесса в снимках WDDM до и после прогона')
    telemetry = speed.get('external_telemetry',{})
    phases = telemetry.get('by_phase',[])
    rows = [(phase['context'], '256 шагов' if phase['phase']=='fixed_256' else 'Свободная генерация',
             phase['gpu_samples'], f'{phase["gpu_min_free_mib"]:.0f}', f'{phase["shared_peak_bytes"]/2**20:.1f}',
             f'{phase["sampled_gpu_energy_j"]/1000:.2f}', percent(phase['energy_covered_seconds']/phase['seconds']))
            for phase in phases if phase['phase'] in ('fixed_256','real_eos') and phase['gpu_min_free_mib'] is not None]
    if rows:
        output += table(['Контекст','Фаза','Замеров GPU','Мин. свободно, МиБ','Пик shared, МиБ',
                         'Энергия, кДж','Временное покрытие, %'], rows,
                        'Пробы мощности устройства и памяти во временных окнах')
    return output


def storage_block(storage):
    if not storage:
        return ''
    disk = storage['on_disk']
    rows = [('33 общих шарда', disk['teacher_shards_bytes']),
            ('Модель с метаданными', disk['teacher_model_folder_bytes']),
            ('40 файлов банка J30', disk['shared_bank_file_bytes']),
            ('Рецепты A и DP6', disk['recipes_bytes']),
            ('План и вспомогательные файлы', disk['assembly_aux_bytes']),
            ('Все уникальные файлы сборки пары', disk['distinct_pair_assembly_files_bytes'])]
    components = [('Gate', 'gate'),('Up', 'up'),('Down', 'down'),('Коэффициенты', 'coeff'),
                  ('Индексы', 'idx'),('Владельцы', 'owners')]
    logical = [(name, storage['bank_components_bytes'][key]) for name,key in components]
    logical.append(('Всего, 40 слоёв', storage['logical_bank_cuda_bytes']))
    return (table(['Файлы','Байты'],rows,'Размер файлов на диске')
            + table(['Компонент банка J30','Байты'],logical,'Размер тензоров банка в профиле CUDA')
            + '<p>Объём шардов взят из ведомости оператора. Размер тензоров сверён с формами и журналом загрузки.</p>')


def diagnostic_pairs_block(pairs):
    if not pairs:
        return '<p>Нет принятых парных результатов B1 и NLL/PPL.</p>'
    output = ''
    for pair in pairs:
        if pair.get('state') != 'measured':
            rows = [(arm, coverage['expected'], sum(coverage['verified'].values()), len(coverage['missing']))
                    for arm,coverage in pair['coverage'].items()]
            output += table(['Модель','Предусмотрено','Проверено','Пропущено'], rows,
                            'Покрытие вспомогательной пары')
            continue
        a,b = [ARMS.get(arm, arm) for arm in pair['arms']]
        for kind,name in (('B1','B1, правильные ответы'),('NLL','NLL на токен и PPL')):
            rows = []
            for key,domain in DOMAINS.items():
                values = pair['by_kind'][kind][key]
                n = values['tasks']
                display = [f'{round(values[arm]*n)}/{n} ({percent(values[arm])}%)' if kind == 'B1'
                           else f'{math.log(values[arm]):.4f} / {values[arm]:.4f}' for arm in ('a', 'b')]
                rows.append((domain,n,values['sources'],*display,
                             percent(values['delta'],True),interval(values['ci95'])))
            unit = 'п.п.' if kind=='B1' else '%'
            delta = f'Δ, {unit}' if kind=='B1' else 'Δ PPL, %'
            output += table(['Домен','Пар','Источников',a,b,delta,f'95% ДИ, {unit}'],rows,
                            f'{name} · {a} относительно {b}')
    return output


def documents_block(quality, format_audit, diagnostics):
    if not quality or 'domains' not in quality or not format_audit:
        return ''
    doc = quality['domains']['documents']
    models = ('shared2001', 'dp6')
    first = {arm['arm']:arm['domains']['documents'] for arm in format_audit['arms']}
    rows = [('Полный свободный ответ', 'Вопросы H1', f'{doc["a_correct"]}/{doc["tasks"]}',
             f'{doc["b_correct"]}/{doc["tasks"]}')]
    rows.append(('Первая непустая строка', 'Те же ответы H1, описательная оценка',
                 *(f'{first[arm]["first_line_correct"]}/{first[arm]["tasks"]}' for arm in models)))
    pair = next((p for p in diagnostics if p.get('state') == 'measured' and p['arms'] == list(models)), None)
    if pair is not None:
        b1 = pair['by_kind']['B1']['documents']
        nll = pair['by_kind']['NLL']['documents']
        rows.append(('B1, выбор из четырёх вариантов', 'Отдельный набор B1',
                     *(f'{round(b1[arm]*b1["tasks"])}/{b1["tasks"]}' for arm in ('a', 'b'))))
        rows.append(('PPL', f'Отдельные тексты, {nll["tasks"]} источников', f'{nll["a"]:.2f}', f'{nll["b"]:.2f}'))
    explanation = ('Оценки B1 и PPL относятся к отдельным заданиям и текстам. Прикладную пригодность '
                   'в этом домене проверяют свободные ответы.') if pair else ''
    if doc['a_correct'] == doc['b_correct'] == 0:
        explanation = ('В полных ответах ни одна модель не набрала балла. Повторный отбор тех же '
                       'семейств сохраняет нулевую разницу, поэтому ДИ равен [0, 0]. Этот результат '
                       'не устанавливает эквивалентность на других задачах. ' + explanation)
    return (table(['Оценка','Данные','J30 shared 2001','DP6'], rows, 'Документный домен по правилам оценки')
            + f'<p>{escape(explanation)}</p>')


def schedule_block(schedule):
    if not schedule:
        return ''
    names = {'primary':'J30 / DP6', 'negative':'Frozen', 'mechanism':'Private / owner',
             'diagnostics_dd5':'Диагностика dd5', 'diagnostics_teacher':'Диагностика учителя',
             'teacher_subset':'Свободные ответы учителя'}
    rows = []
    for job in schedule['ordered_admitted']:
        rows.append((names[job['package']], f'{job["seconds"]/3600:.2f}',
                     f'{job["seconds_with_reserve"]/3600:.2f}', job['finish_utc']))
    output = table(['Пакет','Оценка, ч','Оценка с запасом, ч','Ожидаемое завершение UTC'], rows,
                   'Прогноз до открытия основного теста')
    teacher = schedule['teacher_open_calibration']
    caps = teacher['p90_cap_seconds_by_domain']
    output += ('<p>Для оценки времени учитель обработал шесть открытых задач по три токена за '
               + f'{teacher["receipt_seconds"]:.1f} с. Прогноз достижения полного токенного бюджета '
               + f'по доменам составляет {min(caps.values()):.0f}–{max(caps.values()):.0f} с на задачу '
               + 'при лимите 180 с. Калибровка оценивала время поточного выполнения.</p>')
    return output


def teacher_profile_block(profile):
    if not profile:
        return ''
    phases = profile['phases']
    done = phases['done']
    values = [('Всего по журналу очереди', f'{profile["receipt_seconds"]:.1f} с'),
              ('Preflight', f'{phases["preflight"]["elapsed_s"]:.2f} с'),
              ('Инициализация', f'{phases["teacher_init"]["elapsed_s"]:.3f} с'),
              ('Загрузка mixer и head', f'{phases["mixer_and_head_load"]["elapsed_s"]:.3f} с'),
              ('Сумма времени загрузки 40 слоёв', f'{sum(profile["layer_load_s"]):.2f} с'),
              ('Пик выделенной памяти CUDA', f'{done["cuda_peak_allocated"]/2**30:.2f} ГиБ'),
              ('Пик зарезервированной памяти CUDA', f'{done["cuda_peak_reserved"]/2**30:.2f} ГиБ'),
              ('Пик рабочего набора CPU', f'{done["cpu_peak_working_set_bytes"]/2**30:.2f} ГиБ')]
    return ('<p>Учитель Qwen4 FP8 обработал 150 диагностических входов. На CUDA размещался один слой '
            'за раз. Шарды и точный PLE через mmap оставались на CPU. Время загрузки слоёв включает '
            'чтение, перенос и деквантизацию. Пропускная способность переноса отдельно не измерялась.</p>'
            + table(['Измерение','Значение'], values, 'Отдельный профиль учителя, B1/NLL'))


def teacher_generation_block(generation, pairs):
    if not generation:
        return ''
    total = generation['total']
    rows = []
    for domain,label in (*DOMAINS.items(), ('total', 'Всего')):
        stats = generation['domains'][domain] if domain!='total' else total
        elapsed, emitted = stats['elapsed_s'], stats['output_token_ids']
        rows.append((label, stats['count'], stats['stops'].get('timeout',0), stats['stops'].get('eos',0),
                     stats['stops'].get('token_limit',0), stats['statuses'].get('error',0),
                     f'{elapsed["median"]:.3f}', f'{elapsed["p95"]:.3f}',
                     f'{emitted["min"]} / {emitted["median"]:g} / {emitted["max"]}',
                     stats['tokens_without_terminal_eos']['total']))
    run_inputs = table(['Домен','Задач','Таймаут','EOS','Предел токенов','Ошибка','p50, с','p95, с',
                        'Мин. / медиана / макс. ID','Токены без EOS'], rows,
                       'Свободная генерация FP8 при лимите 180 с')
    ranges = total['elapsed_s']
    count_text = ' '.join(f'{ARMS[pair["a"]]} {sum(d["a_correct"] for d in pair["domains"].values())}/{total["count"]}.'
                          for pair in pairs)
    n_teacher = sum(d['b_correct'] for d in pairs[0]['domains'].values())
    transfer = generation['nominal_transfer_bytes']
    cuda = generation['memory_peaks_bytes']
    return (run_inputs
            + f'<p>От {ranges["min"]:.3f} до {ranges["max"]:.3f} с на задачу. p95 — значение элемента с рангом '
              f'ceil(0,95 × N). Сохранено {total["output_token_ids"]["total"]} ID, из них '
              f'{total["tokens_without_terminal_eos"]["total"]} без терминального EOS. Пустых ответов '
              f'{total["empty_decoded_text"]}. Пик выделенной и зарезервированной CUDA-памяти '
              f'{cuda["cuda_peak_allocated"]/2**30:.2f} и {cuda["cuda_peak_reserved"]/2**30:.2f} ГиБ. '
              f'Пик рабочего набора CPU {cuda["cpu_peak_working_set_bytes"]/2**30:.2f} ГиБ.</p>'
            + f'<p>По выполненным слоям рассчитано {transfer["nominal_routed_h2d_bytes"]:,} Б передачи routed-весов '
              f'на GPU, {transfer["nominal_activation_h2d_bytes"]:,} Б активаций на GPU и '
              f'{transfer["nominal_activation_d2h_bytes"]:,} Б обратно. Это номинальные объёмы. '
              'Dense, PLE, начальный embedding, финальный head и расходы аллокатора в них не включены.</p>'
            + f'<p>На первых {total["count"]} задачах общего списка Qwen4 FP8 получил '
              f'{n_teacher}/{total["count"]}. {escape(count_text)} Таймауты дают ноль. '
              'Парные оценки ниже относятся к потоковой генерации с отсечением. '
              'Для сравнения с полноценно завершёнными ответами учителя данных мало.</p>'
            + mechanism_pairs_block(pairs))


def decision_rows(quality, speed, mechanism, teacher, independent):
    quality_state = quality.get('state', 'insufficient') if quality else 'insufficient'
    complete_speed = speed and speed.get('state') == 'measured'
    if complete_speed:
        bars = [row['effects'] for row in speed['by_length']]
        measured_decode = all(x['decode_tps']['change'] >= .10 and x['decode_tps']['ci95'][0] > 0 for x in bars)
        comparable = (speed.get('residency_verified') and quality and 'macro' in quality
                      and quality['macro']['ci95'][0] >= -.02 and all(x['ttft_s']['ci95'][1] <= .05 for x in bars))
        decode_state = 'proved' if measured_decode else 'not_confirmed'
        speed_state = decode_state if comparable else 'insufficient'
    else:
        decode_state = speed_state = 'insufficient'
    return table(['Проверка', 'Решение', 'Независимая сверка'], [
        ('Точность свободных ответов J30 относительно DP6', STATES[quality_state], independent.get('quality', 'нет заключения')),
        ('Цель decode ≥10% в измеренном профиле', STATES[decode_state], independent.get('speed', 'нет заключения')),
        ('Практическое ускорение при полной резидентности', STATES[speed_state], independent.get('speed', 'нет заключения')),
        ('Вклад совместного обучения общей композиции', STATES[mechanism.get('state', 'insufficient')], independent.get('mechanism', 'нет заключения')),
        ('Ответы относительно учителя, нижняя 95% граница >−2 п.п.',
         STATES[teacher.get('answers_state', 'insufficient')], independent.get('teacher_answers', 'нет заключения')),
        ('PPL относительно учителя, верхняя 95% граница ≤+3% в каждом домене',
         STATES[teacher.get('ppl_state', 'insufficient')], independent.get('teacher_ppl', 'нет заключения')),
    ], 'Решения по зафиксированным порогам')


def artifact(path):
    if not path:
        return None, None
    content = path.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def generate(args):
    quality, q_sha = artifact(args.quality)
    speed, s_sha = artifact(args.speed)
    storage, st_sha = artifact(args.storage)
    schedule, eta_sha = artifact(args.schedule)
    pilot, p_sha = artifact(args.pilot)
    format_audit, f_sha = artifact(args.format_audit)
    examples, ex_sha = artifact(args.examples)
    integrity, in_sha = artifact(args.primary_integrity)
    if examples and examples['format_sha256'] != f_sha:
        raise ValueError('example source does not match the descriptive format result')
    if integrity and quality and integrity['seal_sha256'] != quality.get('manifest_sha256'):
        raise ValueError('integrity evidence differs from the primary comparison')
    detail, d_sha = artifact(args.details)
    diagnostics = [artifact(path) for path in args.diagnostics]
    teacher_profile, tp_sha = artifact(args.teacher_profile)
    teacher_generation, tg_sha = artifact(args.teacher_generation)
    teacher_answer_pairs = [artifact(path) for path in args.teacher_answer_pairs]
    if teacher_generation and (not teacher_answer_pairs or any(
        pair['manifest_sha256'] != teacher_generation['seal_sha256'] for pair,_ in teacher_answer_pairs
    )):
        raise ValueError('teacher generation evidence differs from the scored subsets')
    mechanism_pairs = [artifact(path) for path in args.mechanism_pair]
    mechanism_integrity, mi_sha = artifact(args.mechanism_integrity)
    if mechanism_integrity:
        paired_seals = {pair['manifest_sha256'] for pair, _ in mechanism_pairs}
        if mechanism_integrity['seal_sha256'] not in paired_seals:
            raise ValueError('mechanism integrity evidence differs from the paired subsets')
    detail = detail or {}
    audit = detail.get('independent', {})
    mechanism = detail.get('mechanism', {})
    teacher = dict(detail.get('teacher', {}))
    teacher_pair = next((pair for pair,_ in diagnostics if pair.get('state') == 'measured'
                         and pair['arms'] == ['shared2001', 'teacher']), None)
    if teacher_pair:
        if not teacher_profile or teacher_profile['seal_sha256'] != teacher_pair['manifest_sha256']:
            raise ValueError('teacher runtime profile is not bound to the diagnostics')
        teacher['ppl_state'] = ('proved' if all(row['ci95'][1] <= .03 for row in teacher_pair['by_kind']['NLL'].values())
                                else 'not_confirmed')
    trace = [(path.name, digest) for path, digest in ((args.quality, q_sha), (args.speed, s_sha),
             (args.details, d_sha), (args.pilot, p_sha), (args.format_audit, f_sha), (args.storage, st_sha),
             (args.schedule, eta_sha), (args.examples, ex_sha), (args.primary_integrity, in_sha),
             (args.mechanism_integrity, mi_sha), (args.teacher_profile, tp_sha),
             (args.teacher_generation, tg_sha)) if path]
    trace.extend((path.name,digest) for path,(_,digest) in zip(args.diagnostics,diagnostics,strict=True))
    trace.extend((path.name,digest) for path,(_,digest) in zip(args.mechanism_pair,mechanism_pairs,strict=True))
    trace.extend((path.name,digest) for path,(_,digest) in zip(args.teacher_answer_pairs,teacher_answer_pairs,strict=True))
    trace.extend(detail.get('audit_sha256', {}).items())
    trace.insert(0, (args.protocol.name, hashlib.sha256(args.protocol.read_bytes()).hexdigest()))
    limit_list = detail.get('limitations', ['Покрытие, выводы об учителе и механизме требуют завершённых парных серий.'])
    limits = ''.join(f'<li>{escape(text)}</li>' for text in limit_list)
    sections = [
        ('Приёмка', ('<p>' + escape(detail['practical']) + '</p>' if 'practical' in detail else '')
         + decision_rows(quality, speed, mechanism, teacher, audit)),
        ('Качество ответов', quality_block(quality)
         + documents_block(quality, format_audit, [result for result,_ in diagnostics])),
        ('Открытый прикладной пилот', pilot_block(pilot)),
        ('Формат закрытых ответов', format_block(format_audit) + raw_examples_block(examples)),
        ('Скорость, задержка и память', speed_block(speed) + speed_diagnostics_block(speed) + storage_block(storage)
         + '<p>' + escape(detail.get('memory', 'Подтверждённая CUDA-резидентность, WDDM и телеметрия приведены только при наличии проверенных серий.')) + '</p>'),
        ('Forced-choice B1 и NLL/PPL',
         '<p>Корпус PPL v2 включает английские тексты о SQL, английские тексты о Python и документную прозу. '
         'По 25 отдельно написанных источников в каждой коллекции. NLL на токен усреднён поровну по документам. '
         'Выводы по PPL относятся к этим коллекциям.</p>'
         + diagnostic_pairs_block([result for result,_ in diagnostics])
         + ('<p>' + escape(detail['secondary']) + '</p>' if 'secondary' in detail else '')),
        ('Механизм', '<p>' + escape(mechanism.get('text', 'Для оценки вклада нужны замороженные private, owner и frozen при сопоставимом бюджете.')) + '</p>'
         + mechanism_pairs_block([result for result,_ in mechanism_pairs])
         + fit_block(detail.get('fit'))
         + bank_census_block(mechanism_integrity)),
        ('Учитель FP8', '<p>' + escape(teacher.get('text', 'Для неухудшения нужны свободные ответы и доменная PPL точного учителя.')) + '</p>'
         + teacher_profile_block(teacher_profile)
         + teacher_generation_block(teacher_generation, [pair for pair,_ in teacher_answer_pairs])),
        ('Ограничения', f'<ul>{limits}</ul>'),
        ('Воспроизводимость', table(['Вход отчёта', 'SHA256'], trace, 'Хеши использованных файлов')),
    ]
    if integrity:
        sections.insert(-2, ('Возобновление основной серии', continuity_block(integrity)))
    if schedule:
        sections.insert(-2, ('Время проведения', schedule_block(schedule)))
    content = ''.join(f'<section><h2>{escape(title)}</h2>{body}</section>' for title, body in sections)
    html = f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Mosaic XXI — независимая проверка Qwen4</title>
<style>
:root {{color-scheme:light; --ink:#142229; --muted:#415861; --line:#c8d6d9; --a:#08756d; --b:#556e93;}}
* {{box-sizing:border-box}} body {{font:1rem/1.55 system-ui,sans-serif; margin:0; color:var(--ink); background:#f4f8f8;}}
main {{max-width:70rem; margin:auto; padding:2.5rem 1rem 5rem}} header {{padding:1.75rem 1.5rem; border-left:.35rem solid var(--a); background:#e6f4f1;}}
h1,h2 {{line-height:1.15}} h1 {{font-size:clamp(2rem,4vw,3rem); margin:.15rem 0 .45rem}} h2 {{font-size:1.45rem; margin:0 0 .85rem}}
header p {{margin:0; color:var(--muted)}} section {{margin-top:1.15rem; background:white; padding:1.25rem 1.5rem; border:1px solid var(--line);}}
.scroll {{overflow-x:auto}} table {{width:100%; border-collapse:collapse; text-align:left; font-variant-numeric:tabular-nums}}
caption {{text-align:left; margin-bottom:.55rem; color:var(--muted);}} td,th {{padding:.55rem .65rem; border-bottom:1px solid var(--line); vertical-align:top}}
thead {{background:#f0f5f6}} td:last-child {{overflow-wrap:anywhere;}} .chart {{margin-top:1rem}} .barrow {{display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.45rem; padding:.25rem 0}}
meter {{width:65%; accent-color:var(--a)}} meter::-webkit-meter-optimum-value {{background:var(--a)}} meter::-moz-meter-bar {{background:var(--a)}}
.speed-row {{display:grid; grid-template-columns:4.5rem minmax(0,1fr) 5rem; gap:.7rem; align-items:center; padding:.2rem 0}}
.speed-track {{position:relative; height:1rem; background:linear-gradient(to right,#e6f4f1 49.8%,#415861 49.8%,#415861 50.2%,#e6f4f1 50.2%); border-radius:.2rem}}
.speed-track span {{position:absolute; height:100%; background:#08756d; border-radius:.2rem}}
details {{border-top:1px solid var(--line); padding:.55rem 0}} summary {{cursor:pointer}}
pre {{white-space:pre-wrap; overflow-wrap:anywhere; background:#f0f5f6; padding:.75rem; border-radius:.2rem}}
meter.control::-webkit-meter-optimum-value {{background:var(--b)}} meter.control::-moz-meter-bar {{background:var(--b)}}
</style><main><header><h1>Neural Mosaic XXI</h1><p>Независимая проверка Qwen4 35B на RTX 5070 Ti, 16 ГиБ</p></header>
{content}</main></html>"""
    args.output.write_text(html + '\n', encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--protocol', type=Path, required=True)
    cli.add_argument('--quality', type=Path)
    cli.add_argument('--speed', type=Path)
    cli.add_argument('--storage',type=Path)
    cli.add_argument('--schedule',type=Path)
    cli.add_argument('--pilot', type=Path)
    cli.add_argument('--format-audit', type=Path)
    cli.add_argument('--examples', type=Path)
    cli.add_argument('--primary-integrity', type=Path)
    cli.add_argument('--details', type=Path)
    cli.add_argument('--diagnostics',type=Path,action='append',default=[])
    cli.add_argument('--mechanism-pair', type=Path, action='append', default=[])
    cli.add_argument('--mechanism-integrity', type=Path)
    cli.add_argument('--teacher-profile', type=Path)
    cli.add_argument('--teacher-generation', type=Path)
    cli.add_argument('--teacher-answer-pairs', type=Path, action='append', default=[])
    cli.add_argument('--output', type=Path, required=True)
    generate(cli.parse_args())
