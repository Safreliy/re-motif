"""Build comparative panels from the raw-ranking audit, never from the tuning score."""
from statistics import stdev

from .layout import forest, num, table

PAIRS = (('pg', 'fiqa'), ('fiqa', 'pg'))
LABEL = {'pg': 'PG', 'fiqa': 'FiQA'}
CLI = {'pg': 'ce_pg5r_random_gain_contrast', 'fiqa': 'ce_fiqa11r_axes_random'}


def signed(x):
    return num(x, 4, True)


def contrast(metric):
    lower, upper = metric['ci95']
    return f"{signed(metric['delta'])} [{signed(lower)}, {signed(upper)}]"


def pair(d, domain, candidate, reference='ce_base', subset='all'):
    data = d['domains'][domain]['comparisons'][f'{candidate} vs {reference}']
    return data['scores'][subset]


def effect(label, scores):
    return label, contrast(scores['ndcg10']), contrast(scores['recall50'])


def score_row(label, scores):
    n, r = scores['ndcg10'], scores['recall50']
    seeds = n['candidate_seeds']
    return (label, num(n['candidate']), num(r['candidate']), num(stdev(seeds), 5),
            contrast(n), contrast(r), f"{n['wins']} / {n['losses']}")


def headline_table(header, rows):
    return table([header, 'nDCG@10', 'R@50', 'SD nDCG', 'Δ nDCG [95%]', 'Δ R@50 [95%]', '+ / −'], rows)


def specialization(d):
    primary = d['plan']['primary']
    rows, tests, estimates, spread = [], [], [], []
    for domain, other in PAIRS:
        label = LABEL[domain]
        winner, lora = (primary[domain][k] for k in ('address', 'lora'))
        key = winner['id']
        base = pair(d, domain, key)
        rows.append((f'{label} · BGE', num(base['ndcg10']['control']), num(base['recall50']['control']),
                     '—', '—', '—', '—'))
        for method, name in ((key, 'адреса + веса'), (lora['id'], 'LoRA'), (CLI[domain], 'CLI')):
            scores = pair(d, domain, method)
            rows.append(score_row(f'{label} · {name}', scores))
            seeds_n, seeds_r = [scores[m]['candidate_seeds'] for m in ('ndcg10', 'recall50')]
            spread.append((method, *(f'{num(n,5)} / {num(r,5)}' for n, r in zip(seeds_n, seeds_r))))
        control = pair(d, domain, key, lora['id'])
        outside = pair(d, other, key)
        for text, measure, target, flag in (
                ('к BGE', base, 'нижняя граница > 0', 'superior'),
                ('к LoRA', control, 'среднее ≥ −0,01', 'close_to_lora'),
                (f'на {LABEL[other]} к BGE', outside, 'среднее ≥ −0,01', 'outside')):
            n = measure['ndcg10']
            estimates.append((f'{label} {text}', n['delta'], *n['ci95']))
            tests.append((f'{label} {text}', contrast(n), contrast(measure['recall50']), target,
                          'да' if d['gates'][domain]['criteria'][flag] else 'нет'))
        ratio = 100 * winner['bytes'] / lora['bytes']
        tests.append((f'{label} · байты / LoRA', f"{num(winner['bytes'],0)} / {num(lora['bytes'],0)}",
                      num(ratio, 2) + ' %', '≤ 25 %',
                      'да' if d['gates'][domain]['criteria']['small_file'] else 'нет'))
    return ('<p>Первичный вопрос — даёт ли обучение адресов вместе с коэффициентами полезную '
            'специализацию при малом файле. На PG проверяем CE5r both_contrast, на FiQA — CE12 axes. '
            'Для сравнения взяли лучшие по dev LoRA и практические профили CLI '
            'со случайными адресами и обученными поправками. В таблице показаны средние по трём '
            'запускам каждого метода. Обе команды CLI из раздела «Поиск» используют карты seed 81.</p>'
            + headline_table('Метод', rows)
            + '<p class="muted">R@50 — Recall@50. Δ к BGE на тех же вопросах с исходным индексом. '
              'SD — выборочное стандартное отклонение средних трёх запусков. + / − показывает число '
              'запросов с ростом и снижением среднего nDCG. Интервалы измеряют неопределённость '
              'по темам PG или вопросам FiQA при заданных трёх запусках.</p>'
            + '<details><summary>Результаты каждого запуска · nDCG@10 / Recall@50</summary>'
            + table(['Карта', '81', '82', '83'], spread) + '</details>'
            + forest('Проверка переноса · Δ nDCG@10', estimates,
                     'Метка слева обозначает домен обучения карты. Для строки с другим доменом меняется '
                     'только кодировщик запроса. Точка правее нуля означает рост. Отрезок — парный 95% интервал.')
            + '<h3>Какие условия выполнены вместе?</h3>'
            + table(['Сравнение', 'Δ nDCG / байты', 'Δ R@50 / доля', 'Условие nDCG или объёма', 'Итог'], tests)
            + '<p>Сравниваем размеры полных доменных файлов, включая метаданные. '
              'Порог по среднему может выполняться и при интервале, допускающем более сильное падение. '
              'Критерий роста к BGE требует положительной нижней границы.</p>')


def transfer(d):
    individual, aggregate = [], []
    for stem, variant in (('both_contrast', 'Адреса + веса'), ('random_gain_contrast', 'Случайные + веса')):
        for domain, other in PAIRS:
            own, foreign = f'ce_{domain}5r_{stem}', f'ce_{other}5r_{stem}'
            for lang in (('en', 'ru') if domain == 'pg' else ('all',)):
                label = LABEL[domain] + (' RU' if lang == 'ru' else ' EN')
                swap = pair(d, domain, own, foreign, lang)
                baseline = pair(d, domain, own, subset=lang)
                n = swap['ndcg10']
                individual.append((variant, label, num(n['candidate']), num(n['control']),
                                   contrast(n), contrast(swap['recall50']),
                                   contrast(baseline['ndcg10']), contrast(baseline['recall50'])))
        for m, title in (('ndcg10', 'nDCG@10'), ('recall50', 'R@50')):
            stat = d['interactions'][stem][m]
            aggregate.append((variant, title, signed(stat['pg_en_own']), signed(stat['fiqa_own']),
                              signed(stat['interaction']), *map(signed, stat['ci95'])))
    timings = ' и '.join(f'{LABEL[k]} {num(p50,2)} / {num(p95,2)} мс'
                          for k, (p50, p95) in d['primary_switch_ms'].items())
    return ('<p>Основные карты различаются глубиной и способом настройки. Для проверки эффекта домена '
            'взяли единую архитектуру CE5r и общий банк функций. Для каждого индекса меняли только '
            'карту запроса. Оба комплекта обучались с одинаковыми номерами seed. '
            'Во втором контроле случайные маршруты фиксированы, обучались коэффициенты.</p>'
            + table(['CE5r', 'Вопросы', 'Своя nDCG', 'Чужая nDCG', 'Δ своя − чужая', 'Δ R@50',
                     'Δ своя − BGE', 'Δ R@50'], individual)
            + '<h3>Что остаётся на одном языке?</h3>'
            + table(['CE5r', 'Метрика', 'PG EN', 'FiQA EN', 'Сумма', '2,5%', '97,5%'], aggregate)
            + '<p>Вторичная гипотеза касается суммы двух разностей nDCG на английском. '
              'Для каждого из 10 тысяч повторов независимо перевыбираем кластеры PG и вопросы FiQA. '
              'Положительная сумма совместима с ухудшением на одном из корпусов.</p>'
            + f'<p>В проверке обратимости {len(d["returns"])} возвратов, включая исходную модель. '
              'В обоих корпусах повторно получены те же хеши матриц эмбеддингов и рангов. '
              f'Для основных карт медианы p50 / p95 времени переключения по трём запускам составили {timings}. '
              'Время запроса и перестройка индекса в эту величину не входят.</p>')


def controls(d):
    scores, comparisons = [], []
    for domain, _ in PAIRS:
        key = d['plan']['primary'][domain]['address']['id']
        comparisons.append(effect(LABEL[domain] + ' · основная карта − CLI', pair(d, domain, key, CLI[domain])))
        for name in ('address_contrast', 'gain_contrast', 'random_contrast', 'both_contrast', 'random_gain_contrast'):
            method = f'ce_{domain}5r_{name}'
            scores.append(score_row(method, pair(d, domain, method)))
        for name in ('paired', 'independent', 'lora'):
            method = f'ce_{domain}9_{name}'
            scores.append(score_row(method, pair(d, domain, method)))
        for name in ('independent', 'lora'):
            comparisons.append(effect(f'{LABEL[domain]} · CE9 paired − {name}',
                                      pair(d, domain, f'ce_{domain}9_paired', f'ce_{domain}9_{name}')))
    for method in ('11r_axes', '6r_axes_only', '6r_axes_only_q2', '6r_lora', '6r_lora_q2'):
        key = 'ce_fiqa' + method
        scores.append(score_row(key, pair(d, 'fiqa', key)))
    for first, second in (('axes_only_q2', 'axes_only'), ('lora_q2', 'lora'), ('axes_only_q2', 'lora_q2')):
        comparisons.append(effect(f'FiQA · {first} − {second}',
                                  pair(d, 'fiqa', 'ce_fiqa6r_' + first, 'ce_fiqa6r_' + second)))
    return ('<details><summary>Разведочные контроли · адреса, коэффициенты, равные байты и упаковка</summary>'
            '<p>В CE5r проверяем адреса отдельно, коэффициенты отдельно и их комбинации. '
            'В CE9 сравниваем карту с частной поправкой, независимые нейроны и LoRA при разнице '
            'в объёме файла менее 1%. Q2 хранит двухбитные поправки с последующей распаковкой. '
            'FiQA11r axes — дополнительный вариант, укладывающийся в четверть размера LoRA.</p>'
            + headline_table('Вариант к BGE', scores)
            + table(['Парный контраст', 'Δ nDCG@10 [95%]', 'Δ R@50 [95%]'], comparisons)
            + '<p>Интервалы для отдельных сравнений без поправки на множественность. '
              'Эти результаты не влияют на выбор основных карт.</p></details>')


def extract_cases(d, root, limit=2, sources=None):
    """Attach short document excerpts to the most extreme nDCG changes.

    Selection never uses query text or retrieved answers. PG documents are
    pooled across chunks and shown by their first chunk, not the best match.
    """
    from .paired import rows, unique
    attributes = {q["qid"]:q for q in rows(sources)} if sources else {}
    result = []
    for domain, _ in PAIRS:
        name = d['plan']['primary'][domain]['address']['id']
        comparison = d['domains'][domain]['comparisons'][f'{name} vs ce_base']
        file = {'dev': 'dev.jsonl', 'test': 'test.labeled.jsonl'}[d['split']]
        questions = unique(rows(root / domain / file))
        subset = [ex for sign in ('wins', 'losses')
                  for ex in [i for i in comparison['examples'] if i['direction'] == sign][:limit]]
        need = {page for i in subset for key in ('control', 'candidate') for page, _ in i[key].values()}
        documents = {}
        for doc in rows(root / domain / 'docs.jsonl'):
            if doc['page'] in need and doc['page'] not in documents:
                words = doc['text'].split()
                documents[doc['page']] = ' '.join(words[:18]) + ('…' if len(words) > 18 else '')
        if need != documents.keys():
            raise ValueError('unknown document')
        for item in subset:
            text = questions[item['qid']]['text']
            selected = {page: documents[page] for key in ('control', 'candidate')
                        for page, _ in item[key].values()}
            credit = {}
            if domain=="pg" and d['split']=="test":
                ref = attributes[questions[item['qid']]['question_id']]
                if ref[item['lang']] != text or not ref['source'].startswith("https://dba.stackexchange.com/questions/"):
                    raise ValueError("unexpected question source")
                credit = {k:ref[k] for k in ("source","author","license")}
            result.append(dict(item, domain=domain, question=text, documents=selected,credit=credit))
    return result


def case_panel(data):
    from .layout import e
    output = ['<p>Два наибольших роста и два падения среднего nDCG@10 на каждом корпусе '
              'для основной карты относительно BGE. При равенстве берём меньший ID. '
              'Позиция относится к первому документу, отмеченному в разметке. '
              'Прочерк означает отсутствие такого документа среди 50 результатов. '
              'Для PG дано начало страницы, для FiQA — начало ответа. Примеры иллюстрируют '
              'поиск и не проверены как финансовые рекомендации.</p>']
    for item in data:
        k = f'{LABEL[item["domain"]]} · {item["qid"]} · Δ {signed(item["delta"])}'
        output.append(f'<h3>{e(k)}</h3><p>{e(item["question"])}</p>')
        ref = item.get("credit")
        if ref:
            version = ref["license"].split()[-1]
            if version not in ("3.0","4.0"):
                raise ValueError("unknown source attribution")
            note = " · перевод на русский" if item["lang"]=="ru" else ""
            output.append(f'<p class="muted"><a href="{e(ref["source"])}">DBA Stack Exchange</a> · '
                          f'{e(ref["author"])} · <a href="https://creativecommons.org/licenses/by-sa/{version}/">'
                          f'{e(ref["license"])}</a>{note}</p>')
        lines = []
        for name, group in (('BGE', 'control'), ('Карта', 'candidate')):
            for seed, (doc, pos) in item[group].items():
                label = name if group == 'control' else name + ' ' + seed
                lines.append((label, doc, str(pos or '—')))
        output.append(table(['Вариант', 'На первом месте', 'Позиция релевантного'], lines))
        sources = ''.join(f'<p><b>{e(doc)}</b> · {e(excerpt)}</p>'
                          for doc, excerpt in item['documents'].items())
        output.append(f'<details><summary>Из выдачи</summary>{sources}</details>')
    return ''.join(output)


def monitoring(data):
    """One trend panel per physical quantity. No interpolation of extrema."""
    from .layout import fig, e
    overall = data['overall']
    chart = []
    for i, (label, unit, color, high) in enumerate([
            ('Загрузка GPU', '%', '#075b65', 100),
            ('VRAM', 'МиБ', '#2662a4', 16384),
            ('Мощность', 'Вт', '#bd5427', 350)]):
        values = [p[i] for p in data['timeline']]
        cap = max(high, max(values))
        y, width = 110 + 134*i, 785 / len(values)
        chart.append(f'<text x="3" y="{y-75}">{e(label)}</text>'
                     f'<text x="3" y="{y-50}" font-size="14">0–{num(cap,0)} {e(unit)}</text>'
                     f'<path d="M144 {y}H929M144 {y-90}H929" stroke="#c4d3d8"/>')
        for j, v in enumerate(values):
            h = v * 90 / cap
            chart.append(f'<rect fill="{color}" x="{144+j*width:.2f}" y="{y-h:.2f}" '
                         f'width="{width*.92:.2f}" height="{h:.2f}"><title>{num(v,1)} {e(unit)}</title></rect>')
    chart.append(f'<text x="144" y="405">{e(data["start"][11:19])} UTC</text>'
                 f'<text x="929" y="405" text-anchor="end">{e(data["end"][11:19])} UTC</text>')
    cost_rows = [(key, val['runs'], num(val['seconds'], 1), num(val['joules']/1000, 1))
                 for key, val in sorted(data['by_module'].items(), key=lambda kv: -kv[1]['seconds'])]
    cost_rows.append(('Между заданиями', '—', num(data['gaps']['seconds'], 1), num(data['gaps']['joules']/1000,1)))
    total = sum(v['runs'] for v in data['by_module'].values())
    cost_rows.append(('Всего', total, num(overall['seconds'],1), num(overall['joules']/1000,1)))
    failures = ', '.join(data['failed']) or 'нет'
    missing = ', '.join(data['unregistered']) or 'нет'
    return (f'<p>Журнал очереди с задания {e(data["first_job"])} по {e(data["last_job"])}. '
            f'За {num(overall["seconds"]/60,1)} мин средняя мощность платы составила '
            f'{num(overall["watts"],1)} Вт. Интеграл даёт {num(overall["joules"]/3600000,3)} кВт·ч. '
            f'Наибольший зарегистрированный расход видеопамяти — {num(overall["peak_mib"],0)} МиБ. '
            'Сюда входят фазы загрузки, подготовки и проверки. Краткие пики могли попасть между отсчётами.</p>'
            + fig('RTX 5070 Ti · очередь эксперимента', ''.join(chart), 420,
                  f'{num(data["samples"],0)} отсчётов, медиана шага {num(data["period"],2)} с, '
                  f'наибольший разрыв {num(overall["max_gap"],2)} с. Столбцы группируют последовательные '
                  'отсчёты. Для загрузки и мощности показано среднее, для VRAM — максимум.')
            + table(['Модуль запуска', 'Заданий', 'Время, с', 'Энергия, кДж'], cost_rows)
            + f'<p>Задания с ненулевым кодом завершения — {e(failures)}. '
              f'Завершения вне реестра — {e(missing)}. Время и энергия неудачных запусков '
              'включены в соответствующие строки. Интегрирование методом трапеций по мощности '
              'с интерполяцией границ. Системные расходы вне платы не учтены.</p>')


def bank_control(data, shuffle):
    rows, chart = [], []
    for domain in ('fiqa','pg'):
        paired = data['paired'][domain]
        for label, block in [('Исходная карта',paired['fixed']), ('Перестановка', shuffle[domain]),
                             ('BGE',paired['base'])]:
            metric = block['ndcg10']
            rows.append((LABEL[domain],label,num(metric['control'],5),num(metric['candidate'],5),
                         contrast(metric),num(block['recall50']['candidate'],5),contrast(block['recall50'])))
            chart.append((LABEL[domain] + ' · ' + label, metric['delta'], *metric['ci95']))
    sd = ', '.join(f'{LABEL[k]} {num(stdev(d["fixed"]["ndcg10"]["candidate_seeds"]),5)}'
                   for k,d in data['paired'].items())
    return ('<p>Вторичная гипотеза B3 — замена только дискретных адресов на фиксированном банке '
            'повысит nDCG на FiQA относительно исходной карты activity_response_5. '
            'Проверяем среднее по seed 808–810, по 55, 56 и 59 переназначений. '
            'После очередной смены возвращали начальную карту и проверяли хеш рангов.</p>'
            + forest('Δ nDCG@10 · B3 относительно каждого контроля',chart,
                     'Нулевая линия означает равенство. В контроле с перестановкой сохраняются '
                     'слоты вмешательства и распределение номеров локальных кандидатов.')
            + table(('Корпус','Контроль','nDCG контроля','nDCG B3','Δ nDCG [95%]','R@50 B3','Δ R@50 [95%]'),rows)
            + f'<p>Стандартное отклонение nDCG между тремя запусками — {sd}. '
              'Сравнение с перестановкой показывает, насколько критична точная привязка '
              'донора к получателю при заданных изменяемых слотах. В контроль входят сведения '
              'из обученной карты. BGE оценена в том же режиме формирования пакетов, что и B3.</p>')


def search_controls(data):
    rows, pairs, pg_language = [], [], []
    for domain in ('pg','fiqa'):
        tests = data[domain]['comparisons']
        for trial, label in [('bm25','BM25'), ('own','Сдвиг' if domain=='pg' else 'Ridge 128'),
                             ('small','Ridge 8'), ('rrf','BGE + BM25'), ('rrf_maps','Карта + BM25')]:
            if trial=='small' and domain=='pg':
                continue
            trial_scores = tests[trial+' vs bge']['scores']
            m = trial_scores['all']
            rows.append((LABEL[domain], label, num(m['ndcg10']['candidate']),num(m['recall50']['candidate']),
                         contrast(m['ndcg10']),contrast(m['recall50'])))
            if domain=='pg':
                pg_language.append((label,*[num(trial_scores[lang][metric]['candidate'])
                                           for lang in ('ru','en') for metric in ('ndcg10','recall50')]))
        for key, label in [('own vs foreign','Своя поправка − чужая'),('own vs maps','Поправка − карта'),
                           ('rrf_maps vs maps','Карта с BM25 − карта'),
                           ('rrf_maps vs rrf','Карта с BM25 − BGE с BM25')]:
            pairs.append(effect(LABEL[domain] + ' · ' + label,tests[key]['scores']['all']))
    return ('<p>Сравниваем с BGE на тех же запросах. BM25 ищет по английским текстам '
            'без перевода. Линейная поправка после нормированного CLS обучена на тренировочных '
            'парах. Для объединения RRF взяты первые 50 страниц каждого списка, лексический '
            'вклад учитывается только при положительной оценке BM25. Параметры по dev — '
            'PG k = 5, вес 0,2, FiQA k = 1, вес 0,4.</p>'
            + table(('Корпус','Поиск','nDCG@10','R@50','Δ nDCG к BGE [95%]','Δ R@50 [95%]'),rows)
            + '<details><summary>Сравнение с картами и срезы по языку</summary>'
            + table(('Контраст','Δ nDCG [95%]','Δ R@50 [95%]'),pairs)
            + table(('PG','RU nDCG','RU R@50','EN nDCG','EN R@50'),pg_language)
            + '</details><p>Поправка в этих контрастах — сдвиг для PG и Ridge 128 для FiQA. '
              'Добавление BM25 к готовому плотному индексу требует отдельного лексического индекса. '
              'Затраты на лексический поиск не входят в измерения энкодера.</p>')


def reindexing(rebuilt):
    rows, cost = [], []
    for name, data in sorted(rebuilt.items()):
        label = name.removeprefix('ce/')
        values = data['effect']['all']
        n, r = values['ndcg10'], values['recall50']
        rows.append((label, num(n['control']), num(n['candidate']), contrast(n),
                     num(r['control']), num(r['candidate']), contrast(r)))
        batches = data['costs']
        size, = set(row['bytes'] for row in batches)
        elapsed = [row['elapsed'] for row in batches]
        energy = [row['energy']['joules'] / 1000 for row in batches if row['energy']]
        cost.append((label, num(size,0), num(min(elapsed),2),num(max(elapsed),2),
                     num(max(item['peak'] for item in batches)/2**20,1),
                     num(sum(energy)/3,1) if len(energy)==3 else '—'))
    return ('<p>Для каждой пары оставляем одну и ту же карту запроса. В первой колонке оценок '
            'ищем по неизменным векторам документов BGE, во второй заново кодируем весь корпус '
            'с этой картой. Перед сравнением сверяем ранги первого режима с основным прогоном.</p>'
            + table(('Карта','nDCG до','nDCG после','Δ nDCG [95%]','R@50 до','R@50 после','Δ R@50 [95%]'),rows)
            + table(('Карта','Индекс, Б','Мин. с','Макс. с','Пик, МиБ','кДж / запуск'),cost)
            + '<p>Диапазон времени кодирования документов и наибольшее выделение памяти '
              'по трём seed. Размер включает заголовок NumPy и векторы float32. '
              'Если доступен полный журнал, в последней графе дана средняя энергия платы '
              'за весь процесс переиндексации, включая загрузку модели и оценку обоих режимов. '
              'При сохранении двух версий понадобятся два файла индекса.</p>')


def overview(ce, acceleration, influence):
    from .layout import cards
    if not ce['gates']['pg']['passed'] or ce['gates']['fiqa']['passed']:
        raise ValueError('unexpected primary outcomes')
    labels = []
    for domain, role, title in [('pg','pg5r','PostgreSQL'), ('fiqa','fiqa12','FiQA')]:
        for kind, label in [(role,'Карта'),(acceleration['primary'],'Подрезка'),(role+'_D','Вместе')]:
            m = acceleration['comparisons'][kind+' vs fp16'][domain]['all']['ndcg10']
            labels.append((title+' · '+label,m['delta'],*m['ci95']))
    return (cards(('PostgreSQL · карта · test','+0,00682','nDCG@10 к BGE. Файл на домен 20 074 байта, 6,09% от LoRA.'),
                  ('FiQA · карта · test','+0,01795','nDCG@10 к BGE. Файл 364 007 байт, 36,82% от LoRA.'),
                  ('D8b · без карты · train','+27,6%','3 495 против 2 739 запросов/с у полного BGE-M3 FP16. Пакет 32, длина 48 токенов.'))
            + '''<p class="muted">Качество измерено на тестовых запросах (154 PostgreSQL и 648 FiQA).
            Скорость измерена отдельно на текстах train обоих доменов. На карточке D8b показано
            отношение медиан по трём seed для adaptivekd-43.75 и полного FP16.
            В минутных сериях медиана парных приростов составила +27,77% и +27,81% при повторе.</p>
            <p><strong>Менять кодировщик запросов без перестроения индекса можно.</strong>
            Карты обучены на общей BGE-M3, исходные документы в каждом корпусе остаются на месте.
            На PostgreSQL совместно выполнены требования к качеству, размеру и сохранению качества
            на втором домене. На FiQA карта оказалась больше заданной четверти файла LoRA.</p>
            <p>Выигрыш всей надстройки и вклад обученных адресов — разные вопросы.
            Случайные маршруты с обученными коэффициентами дали близкие оценки, а в опыте с банком
            перестановка кандидатов сохранила эффект. Убедительного преимущества обучения самих
            адресов на этих данных нет.</p>'''
            + speed_threshold(acceleration,influence)
            + forest('Тест · разность nDCG@10 с парным FP16 в серии D', labels,
                     'Среднее по трём seed и парный 95% интервал. Во всех шести сравнениях '
                     'одна реализация ускоренного энкодера. В основных опытах C/E собственная '
                     'парная BGE с тем же пакетированием, что и у обученных карт.')
            + '''<aside class="warn"><strong>Ограничение для PostgreSQL.</strong>
            Выигрыш основной карты сосредоточен в английских вопросах. Улучшения nDCG на русских
            переводах не установлено. Ускоренная сборка без карты проходит заданный порог
            по среднему, но интервал PG допускает потерю больше 0,01 и Recall@50 снижается
            на 0,01515. Результат на коротких запросах нельзя переносить на длинные без проверки.</aside>
            <p>Ниже приведены результаты зафиксированных вариантов на 154 вопросах PostgreSQL и
            648 вопросах FiQA. Исследовательские серии на dev и открытая диагностика
            разобраны отдельно. Ни одна карта не перевыбиралась по этим оценкам.</p>''')


def primary_language(ce):
    rows = []
    for lang in ('en','ru'):
        score = pair(ce,'pg','ce_pg5r_both_contrast',subset=lang)
        n,r = score['ndcg10'],score['recall50']
        rows.append((lang.upper(), num(n['control']),num(n['candidate']),contrast(n),
                     num(r['control']),num(r['candidate']),contrast(r),f'{n["wins"]} / {n["losses"]}'))
    return ('<h3>Прирост в PG приходится на английский</h3>'
            + table(('PG','BGE','Карта','Δ nDCG [95%]','R@50 BGE','R@50 карта','Δ R@50 [95%]','+ / −'), rows)
            + '<p>Те же 77 вопросов на каждом языке. Разметка страниц общая. '
              'Положительный результат по всему PG нельзя считать подтверждением для русскоязычного поиска. '
              'На FiQA nDCG вырос у 179 вопросов, снизился у 82 и не изменился у 387.</p>')


def speed_test(data):
    rows = []
    for domain, _ in PAIRS:
        for variant in (data['primary'],'adaptivekd-37.5','variance-18.75','variancekd-25','bf16'):
            current = data['comparisons'][variant+' vs fp16'][domain]['all']
            n, r = current['ndcg10'],current['recall50']
            seeds = n['candidate_seeds']
            rows.append((LABEL[domain], variant, num(n['candidate']),num(r['candidate']),
                         num(stdev(seeds),5) if len(seeds)>1 else '—',contrast(n),contrast(r)))
    return ('''<p>По dev выбран один вариант, adaptivekd-43.75. Удалены каналы в первых
            20 из 24 FFN, затем обучены смещения. Скорость при B32 L48 измерена на одних
            токенах train, качество коротких вопросов — на закрытой разметке. Медиана пропускной
            способности по трём seed составила 3 495 против 2 739 запросов в секунду.
            На проверке с минутными окнами медиана относительного ускорения составила 27,77%,
            а энергия на запрос уменьшилась на 21,78%. Ни поиск по индексу, ни обработка строки
            в эти времена не входят.</p>'''
            + table(('Тест','Сборка','nDCG','R@50','SD nDCG','Δ nDCG к FP16 [95%]','Δ R@50 [95%]'),rows)
            + '''<p>В обоих доменах точечное изменение nDCG у выбранной сборки выше −0,01.
            Нижняя граница интервала PG равна −0,01704. В FiQA нижняя граница −0,00685.
            Прочие строки — разведочные проверки из того же манифеста. Скорость измерена
            против FP16 с теми же SDPA, объединением QKV и CUDA Graph.</p>
            <h3>Ускорение поверх специализации</h3>''')


def seal(record):
    from .layout import e
    stamp = record['registration']['created_utc']
    return (f'<h3>Когда открыта разметка</h3><p>14 декабря 2026, UTC. '
            f'В {e(stamp[11:19])} зафиксированы 63 варианта из шести планов, 374 входных файла. '
            'После независимой сверки 161 файла в Git и выбора по dev, в 23:04:46 передана '
            'разметка PG. В 23:05:22 её и официальные метки FiQA присоединили к вопросам. '
            'Независимое восстановление обеих выборок дало те же SHA256.</p>'
            f'<p>Манифест <code>mosaic8/results/frozen.json</code>, коммит d099493. SHA256 '
            f'<code>{e(record["sha256"])}</code>. Хеши выбора, данных и кода входят в этот файл. '
            'В <code>mosaic8/audit/ADDENDUM.md</code> после dev до теста зафиксированы две '
            'вторичные гипотезы — B3 и взаимодействие домена с картой CE5r на английском.</p>')


def speed_threshold(record, influence):
    items = []
    paired = record['comparisons'][record['primary']+' vs fp16']
    for domain in ('pg','fiqa'):
        row = paired[domain]['all']
        for metric,label in [('ndcg10','nDCG@10'),('recall50','Recall@50')]:
            m = row[metric]
            low,high = m['ci95']
            passed = 'да' if m['delta']>=-.01 else 'нет'
            items.append((LABEL[domain],label,num(m['delta'],5,True),
                          f'[{num(low,5,True)}, {num(high,5,True)}]',
                          passed if metric=='ndcg10' else 'вне критерия',
                          'да' if low>=-.01 else 'нет'))
    n,r = influence['ndcg10'], influence['recall50']
    large = n['cases']['pg-family-01']
    return ('<h3>Ускорение без карты · что исключают границы интервала</h3>'
            '<p>По заранее выбранному правилу цель достигнута. При росте скорости '
            'среднее изменение nDCG@10 относительно парного FP16 должно быть не ниже −0,01 '
            'одновременно на обоих корпусах. Recall@50 приведён отдельно.</p>'
            + table(('Тест','Метрика','Δ к FP16','Парный 95% интервал',
                     'Среднее ≥ −0,01','Исключена потеря > 0,01?'),items)
            + '<p>Последняя колонка проверяет нижнюю границу интервала. Это оценка '
              'неопределённости, которая не заменяет исходное решение по среднему.</p>'
            + '<details><summary>Чувствительность к составу вопросов PG</summary>'
            + f'<p>Последовательно убирая одно из 24 семейств и пересчитывая среднее '
              f'по оставшимся вопросам, получаем диапазон ΔnDCG от {num(n["worst"],5,True)} '
              f'до {num(n["best"],5,True)}. Ни одно одиночное исключение не нарушает '
              f'порог. Самый крупный кластер pg-family-01 содержит {large["size"]} из 154 '
              f'вопросов. В нём ΔnDCG составляет {num(large["within"],5,True)}, '
              f'без него {num(large["without"],5,True)}. Если вместо вопросов поровну '
              f'взвесить семейства, знак меняется на {num(n["equal_weight"],5,True)}.</p>'
              f'<p>По Recall@50 семь семейств потеряли в качестве, одно выиграло, '
              f'в 16 изменений нет. При исключении одного семейства ΔRecall@50 '
              f'от {num(r["worst"],5,True)} до {num(r["best"],5,True)}. '
              'Это дополнительная проверка после теста. В основном расчёте каждый вопрос '
              'имеет одинаковый вес, при повторной выборке сохраняется целое семейство.</p></details>')


def validation(clean):
    counts = clean['counts']
    return (f"""<p>Все 19 зарегистрированных процессов T00–T18 завершились успешно.
    Суммарное время работы процессов составило 906,36 с, расход энергии платы — 183,93 кДж.
    Для примера, полный запуск D с загрузками 45 сборок занял 76,58 с и потребовал
    6,53 кДж, повтор занял 77,58 с и потребовал 6,41 кДж. Это интеграл мощности
    платы по времени процесса. Расход на тысячу запросов определяли отдельно
    по счётчику NVML после прогрева.</p><p>В отдельном каталоге повторили семь процессов с исходными индексами.
    Сверили SHA256 каждого файла рангов с байтами первоначальной выдачи,
    а отпечатки матриц запросов — с журналом <code>swap.json</code>.</p>"""
    + table(('Серия', 'Совпадения SHA256'), [
        ('C/E · ранги', counts['ce/official']), ('C/E · матрицы', counts['embeddings']),
        ('B3 · ранги', counts['ab/b/switch/test']), ('D · ранги', counts['d_test']),
        ('Поправки после CLS · ранги', counts['posttest'])])
    + f"""<p>Всего совпало {sum(counts.values())} из 557. Этот повтор проверяет
    воспроизводимость на той же RTX. Он не добавляет независимых вопросов или новых seed.
    Для {clean['reindex_energy_checks']} переиндексаций отдельно проверены исходные ранги,
    состав корпуса и энергия по журналу мощности. На перестроенных индексах с картами
    seed 81 команда поиска вернула <code>{' → '.join(clean['cli_top'])}</code>.
    При возврате на PG совпал весь ответ.</p>
    <details><summary>Сбои и повторные запуски</summary>
    <p>В журнале по V00_cli включительно восемь неудачных запусков заняли 68,56 с
    и потребовали 8,40 кДж. Семь произошли до фиксации. В частности, для INT8
    в CUDA Graph минимальный косинус 0,993406 оказался ниже 0,995.
    Эквивалентность не установлена, в сравнении оставлен INT8 без графа.
    Уже после теста из-за сортировки имён служебная проверка U99 стартовала
    до формирования файлов. Те же проверки под именем UZ99 выполнены после записи
    выдачи. Обе попытки сохранены в журнале. Позже в чистой сборке девятая ошибка X06 возникла при печати кириллицы в cp1252.
    После включения UTF-8 оба профиля X06r и X07 побайтно повторили ответы 72y и 72x.
    Для чистой сборки сверены 152 хеша файлов по манифесту. Разбор в
    <code>mosaic8/results/failures.md</code>, журналы в <code>mosaic8/results/combined/</code>.</p></details>
    <h3>Проверка сохранённых результатов без GPU</h3>
    <p>Из корня проекта после подготовки данных и присоединения опубликованных меток
    задайте DATA как путь к каталогу с pg и fiqa, FIQA_ZIP как путь к исходному fiqa.zip.
    Потребуются Python 3.12 и NumPy. Подробные команды в <code>mosaic8/audit/README.md</code>.</p>
    <pre>python -m mosaic8.audit.reproduce "$DATA" "$FIQA_ZIP"
python -m mosaic8.audit.report</pre>
    <p>Манифест <code>frozen.json</code>, журнал выдачи меток <code>unlock.json</code>
    и архивы <code>test_ce</code>, <code>test_b3</code>, <code>test_d</code>,
    <code>test_post</code>, <code>test_rebuilt</code> и <code>test_telemetry</code>
    хранятся в <code>mosaic8/results/</code>. Ранги BM25 и RRF находятся в
    <code>mosaic8/search/results/test/</code>. Сводки, расчёт интервалов
    и выводы по критериям доступны в <code>mosaic8/audit/</code>.</p>""")


def repeated_d(data):
    from statistics import median
    def change(ratio):
        return num(100*(ratio-1),2,True)+'%'
    result = []
    for name, pair in data.items():
        old = pair['first']['ratios']
        new = pair['repeat']['ratios']
        result.append((name.split('_')[-1],change(old['qps']),change(new['qps']),
                       change(old['nvml_J_1k']),change(new['nvml_J_1k'])))
    result.append(('Медиана',*(change(median(pair[key]['ratios'][metric] for pair in data.values()))
                              for metric in ('qps','nvml_J_1k') for key in ('first','repeat'))))
    gap = max(abs(x['watts']-x['nvml_W']) for pair in data.values()
              for var in pair['repeat']['variants'].values() for x in var['samples'])
    return ("""<h3>Воспроизводимость D без доменной карты</h3>
        <p>Повтор после теста на тех же обучающих текстах, B32 L48.
        Для каждого seed сравниваем сокращённый энкодер с полным FP16.
        В первой серии были и другие контроли. Во второй порядок был FP16, D, D, FP16.
        По каждому режиму усредняем два окна не короче минуты и берём отношение
        к соответствующему FP16. Затем считаем медиану трёх отношений.</p>"""
        + table(('Seed','Запр./с · исходно','Запр./с · повтор','Дж/1000 · исходно','Дж/1000 · повтор'),result)
        + f"""<p>Во всех трёх парах совпали токены и маски. Расход вычислен по счётчику
        энергии NVML. За 12 повторных окон максимальное расхождение средней мощности
        с интегралом журнала составило {num(gap,2)} Вт. Эти прогоны проверяют
        устойчивость измерений на одной RTX и не участвуют в выборе модели.</p>""")


def repeated_maps(data):
    from statistics import median
    def pct(x):
        return num(100*(x-1),2,True)+'%'
    rows = []
    for domain, title in [('pg','PG5r'), ('fiqa','FiQA12')]:
        group = [pair for key,pair in data.items() if key.split('_')[1]==domain]
        for seed,pair in zip((17,18,19), group, strict=True):
            measured = pair['repeat']
            a,b = [measured['variants'][k] for k in ('fp16','bias')]
            rows.append((title, f'{seed} / {seed+64}',num(a['qps'],1),num(b['qps'],1),
                         pct(measured['ratios']['qps']),num(a['nvml_J_1k'],2),num(b['nvml_J_1k'],2),
                         pct(measured['ratios']['nvml_J_1k'])))
        rows.append((title,'Медиана','—','—',pct(median(p['repeat']['ratios']['qps'] for p in group)),
                     '—','—',pct(median(p['repeat']['ratios']['nvml_J_1k'] for p in group))))
    return ("""<h3>Скорость и энергия при одинаковой доменной карте</h3>
    <p>В каждой паре контроль — полная BGE-M3 FP16 с той же картой, что и у варианта
    с сокращённым FFN. Для PG5r использована both_contrast, для FiQA12 — axes.
    Входы в обоих случаях взяты из общей смеси текстов train. Размер пакета 32,
    длина 48 токенов. Два минутных окна на каждый режим, порядок ABBA.</p>"""
    + table(('Карта','Seed D / карты','FP16, запр./с','D, запр./с','Δ скорости',
             'FP16, Дж/1000','D, Дж/1000','Δ энергии'),rows)
    + """<p>В архиве repeats.tar.gz девять пар. Первые три совпадают с repeat_D
    и учтены один раз. Здесь приведены шесть остальных. Для маски 17 с картами 81
    были исходные минутные замеры. Для масок 18 и 19 с картами предыдущие окна D14
    были короткими, поэтому здесь впервые измерили их минутную энергию.
    Медианы рассчитаны по отношениям внутри пар. Качество на тесте
    сравнивается также с BGE без карты в разделе «Ускорение».</p>""")


def closure(result):
    failed = result['failure_totals']
    running = result['processes']
    return f"""<h3>Границы учёта и остановка</h3>
    <p>Из {result['jobs']} процессов успешно завершились {result['jobs']-len(result['failed'])}.
    Работа процессов заняла {num(running['seconds'],2)} с, энергия платы за это время
    составила {num(running['joules']/1000,2)} кДж. В эти числа уже входят все девять
    неудачных попыток, {num(failed['seconds'],3)} с и {num(failed['joules']/1000,3)} кДж.
    Общий итог в таблице дополнительно включает паузы. Границы интегрирования —
    начало 01 и окончание X07. Потребление CPU, накопителей и остальной системы
    вне видеокарты не измерялось.</p>
    <p>Последнее событие журнала подтверждает остановку исполнителя PID {result['pid']}
    15 декабря 2026 в 00:07:32 UTC. Для каждого задания найдены начало и завершение.
    Все {result['files']} контрольных сумм из <code>mosaic8/results/SHA256SUMS</code> совпали.
    Из корня проекта команда <code>python -m mosaic8.audit.closure</code> проверяет файлы,
    извлекает очередь во временную папку и пересчитывает затраты каждого задания.</p>"""
