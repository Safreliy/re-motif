"""Original CUDA Graph feasibility tests. Follow-up experiments are separate."""
import json
import math


def graph_tests(root,table):
    rows = []
    limits = dict(fp32=[1e-5,1e-5,1e-4,.002,.02],bf16=[.001,.001,.01,.03,.05])
    keys = ["output","loss","grad","update","drift"]
    for name in ("dg_n","dg_m","dg_w"):
        file = root/'stdout'/f'{name}.txt'
        if not file.exists():
            continue
        lines = file.read_text(encoding="utf-8-sig").splitlines()
        meta = json.loads(lines[0])
        for line in lines[1:3]:
            check = json.loads(line)
            dtype = check["check"]
            if check["limits"] != dict(zip(keys,limits[dtype])):
                raise ValueError("threshold mismatch")
            values = [max(r[k] for r in check["rows"] if k in r) for k in keys]
            if not all(math.isfinite(x) and x>=0 for x in values):
                raise ValueError("invalid error")
            exceeded = [k for k,x in zip(keys,values) if x>check["limits"][k]]
            if check["passed"] != (not exceeded):
                raise ValueError("decision mismatch")
            rows.append([meta["variant"],dtype,*[f'{x:.4g}' for x in values],', '.join(exceeded) or 'пройдено'])
    if not rows:
        return ''
    return ('<h2>D · Первая проверка CUDA Graph</h2>'
            '<p>Относительные отклонения L2 от обычного исполнения на RTX 5070 Ti. '
            'Выход, градиент и изменение параметров AdamW измерены на первом шаге. '
            'Для loss показан максимум за четыре шага, для drift — расхождение суммарных обновлений после четвёртого.</p>'
            + table(['Модель','Тип','Выход','Loss','Градиент','Update','Drift','Превышения'],
                    [['Допуски',k,*v,'—'] for k,v in limits.items()]+rows)
            + '<p>Проверки dg_n, dg_m и dg_w не разрешили переход к ускоренному обучению BF16. '
            'Сама разница ещё не устанавливает её причину. Для этого требуется также контроль повторяемости обычного исполнения.</p>')


def timing(root,table):
    import csv
    def load(name):
        path = root/f'cuda_{name}.csv'
        if path.exists():
            with path.open(encoding='utf-8-sig',newline='') as f:
                return list(csv.DictReader(f))
        return []
    checks = [r for r in load('checks') if not r['run'].startswith('dg_')]
    out = []
    if checks:
        out.append('<h3>Контроль повторяемости и детерминированный режим</h3>'
                   '<p>В серии dd сначала сравнили два обычных исполнения BF16 без графа. '
                   'У narrow и matrix различие первого обновления также превысило 3%. '
                   'При включении детерминированных алгоритмов и CUBLAS_WORKSPACE_CONFIG=:4096:8 '
                   'граф сравнивался с детерминированным eager. Для dd_n и dd_m все пять '
                   'расхождений стали нулевыми на проверенных четырёх шагах.</p>')
        out.append(table(['ID','Модель','Тест','Выход','Loss','Градиент','Update','Drift','Допуски'],
                         [[r['run'],r['variant'],r['test'],
                           *[f'{float(r[k]):.4g}' for k in ['output','max_loss','grad','update','drift']],
                           'да' if r['passed']=='True' else 'нет'] for r in checks]))
    if any(r['run']=='dv640' for r in checks):
        out.append('<p>В dv640 проверили отдельно срезы без графа. Из 36 сочетаний слоя и роли '
                   '33 используют непрерывный участок, а для всех трёх ролей слоя 10 нужна сборка. '
                   'FP32 прошёл, но BF16 превысил допуски для первого обновления (4,67%) и '
                   'накопленного изменения (14,05%). Выигрыш скорости 1,63% в этой проверке '
                   'не служит основанием для включения срезов в финальное обучение.</p>')
    if any(r['run']=='dvh640' for r in checks):
        out.append('<p>В гибридном dvh640 33 из 36 обращений используют срезы. '
                   'Сборка GU сохранена, поэтому остаются два матричных умножения. '
                   'Все измеренные ошибки равны нулю. В детерминированном eager медиана шага '
                   'снизилась со 110,50 до 106,55 мс, что даёт +3,70% целей/с. '
                   'Сравнение относится к детерминированному исполнению. '
                   'Обычный eager в отдельном dr_we показал 100,03 мс на шаг в среднем за шаги 9–96.</p>')
    if {'dvc640_gate_d','dvc640_gate_e'} <= {r['run'] for r in checks}:
        out.append('<p>Для 640 с gate гибридный путь повторно проверили в двух режимах. '
                   'При обычном исполнении BF16 отклонения составили 4,17% для обновления и 6,19% '
                   'для накопленного изменения, выше порогов 3% и 5%. Детерминированный гибрид '
                   'прошёл проверку, но потребовал 111,99 мс на шаг против 105,43 мс у обычной '
                   'сборки весов. Поэтому он не выбран.</p>')
    abba = load('abba')
    verified = {(r['run'],r['mode'],r['batch'],r['path']):r for r in load('pairs')}
    measured = [r for r in abba if (r['run'],r['mode'],r['batch'],r['path']) in verified]
    for r in measured:
        pair = verified[r['run'],r['mode'],r['batch'],r['path']]
        side = 'dense' if r['variant']=='narrow' else 'bank'
        if ((pair['primary']=='True')!=(r['run']=='db_pair') or
                float(pair[side+'_ms'])!=float(r['median_ms'])):
            raise ValueError('Unpaired ABBA measurement')
    out.append(trained(measured,table))
    if verified and {k[0] for k in verified}=={'db_pair'}:
        if len(verified)!=14 or len(measured)!=28:
            raise ValueError('Incomplete benchmark on trained weights')
        out.append('<p>Только пара 180711. Повторы на 180712 и 180713 пропущены для сохранения '
                   'резерва диска. SHA-256 обоих файлов весов до и после 14 групп измерений совпали '
                   'с журналами обучения.</p>'
                   '<p>При обучении в обычном режиме с B = 16 банк обрабатывал на 9,49% меньше '
                   'токенов в секунду. В det_graph при B = 1 и 16 скорость банка ниже соответственно '
                   'на 21,19% и 5,79% для prefill, на 27,00% и 10,86% для decode.</p>'
                   '<p>В det_eager при B = 1 медианы prefill у dense составили 6,573 и 3,352 мс. '
                   'Они лежат по разные стороны от результата банка, поэтому преимущество банка '
                   'по объединённой медиане нестабильно. Для decode при B = 16 медианы банка '
                   'также расходятся (6,257 и 4,928 мс).</p>')
        out.append('<details><summary>Медианы блоков в порядке ABBA, мс</summary>'
                   + table(['Задача','B','Путь','Dense 1','Банк 1','Банк 2','Dense 2'],[
                       [r['mode'],r['batch'],r['path']]+[f'{float(r[field]):.3f}' for field in
                       ['dense_block1_ms','bank_block1_ms','bank_block2_ms','dense_block2_ms']]
                       for r in verified.values()]) + '</details>')
    abba = [r for r in abba if not r['run'].startswith('db_pair')]
    if abba:
        out.append('<h3>Синхронные замеры ABBA</h3><p>Показана медиана по двум блокам каждого режима '
                   'и медианное абсолютное отклонение (MAD). В серии dd обе стороны детерминированы, '
                   'веса стартовые. Срезы означают доступ к весам без сборки копий. '
                   'Строки со знаком † пригодны только для диагностики.</p>')
        out.append(table(['ID','Модель','Путь','Операция','B','Граф','Срезы','мс','MAD, мс','Целей/с',
                          'Пик, GiB','Подг., с','KV, с'],[
            [r['run']+(' †' if r['diagnostic']=='True' else ''),r['variant'],r.get('path') or ('детерм.' if r['run'].startswith(('dd','dv640','dvh')) or r['run'].endswith('_d') else 'обычный'),r['mode'],r['batch'],
             *['да' if r[k]=='True' else 'нет' for k in ['graph','views']],
             *[f'{float(r[k]):.4f}' for k in ['median_ms','mad_ms']], round(float(r['tok_s'])),
             f'{int(r["peak_bytes"])/2**30:.3f}',*[f'{float(r[k]):.4f}' for k in ['prepare_s','kv_s']]]
            for r in abba]))
    projected = load('projection')
    if projected:
        out.append('<h3>Короткая проверка обучения · 96 шагов</h3>'
                   '<p>Seed 180702. Сравниваются обычный eager и детерминированный граф. '
                   'Для прогноза на 420 с сохранена стоимость первых восьми шагов, '
                   'остальные оценены по шагам 9–96. Последние столбцы показывают прогноз в миллионах '
                   'целей с двумя способами учёта подготовки. Эти запуски остановлены заранее.</p>')
        out.append(table(['ID','Модель','Граф','Подг., с','8 шагов, с','96 шагов, с','мс/шаг',
                          'Без подг.','С подг.'],[
            [r['run'],r['variant'],'да' if r['graph']=='True' else 'нет',
             *[f'{float(r[k]):.3f}' for k in ['prepare_s','first8_s','total96_s','steady_ms']],
             *[f'{float(r[k])/1e6:.3f}' for k in ['projected_tokens','with_prep_tokens']]]
            for r in projected]))
        out.append(relative_speed(projected,abba,table))
    return ''.join(out)


def relative_speed(projected,abba,table):
    trials = {r['run']:r for r in projected}
    rows = []
    for code, ref in [('n','dd_n'),('w','dd640')]:
        direct = {r['graph']:r for r in abba if r['run']==ref and r['mode']=='train' and r['batch']=='16'}
        if set(direct)!={'True','False'} or not all('dr_'+code+t in trials for t in 'eg'):
            continue
        base,graph = (trials['dr_'+code+t] for t in 'eg')
        def delta(a,b,key):
            return f'{100*(float(b[key])/float(a[key])-1):+.2f}%'
        rows.append([base['variant'],delta(direct['False'],direct['True'],'tok_s'),
                     *[delta(base,graph,k) for k in ('tok_s','projected_tokens','with_prep_tokens')]])
    if not rows:
        return ''
    return ('<h3>Когда граф ускоряет обучение?</h3>'
            '<p>В первом сравнении исходным режимом служит детерминированный eager. '
            'Во втором и в прогнозах исходный режим — обычный eager. '
            'Положительный знак означает прирост скорости или числа целей при переходе к графу.</p>'
            +table(['Вариант','ABBA · детерм.','Шаги 9–96 · обычный','420 с без подг.','420 с включая подг.'],rows)
            +'<p>В детерминированном режиме граф ускорил обе сети. '
             'При сравнении с обычным eager это преимущество исчезло уже на шагах 9–96, '
             'до учёта стоимости захвата. Ускорение относительно детерминированного контроля '
             'само по себе не оправдывает переход на граф для итоговых пар.</p>')


def trained(rows,table):
    from collections import defaultdict
    from statistics import median
    groups = defaultdict(dict)
    for r in rows:
        key = (r['mode'],int(r['batch']),r['path'])
        pair = groups[key].setdefault(r['run'],{})
        side = 'dense' if r['variant']=='narrow' else 'bank'
        if side in pair:
            raise ValueError('Duplicate ABBA side')
        pair[side] = r
    results,spread = [],[]
    for key,by_run in sorted(groups.items()):
        if 'db_pair' not in by_run:
            continue
        def change(pair):
            return 100*(float(pair['bank']['tok_s'])/float(pair['dense']['tok_s'])-1)
        primary = by_run['db_pair']
        a,b = primary['dense'],primary['bank']
        def timing(r):
            return f'{float(r["median_ms"]):.3f} ± {float(r["mad_ms"]):.3f}'
        def both(field,div=1):
            return ' / '.join(f'{float(r[field])/div:.3f}' for r in (a,b))
        results.append([*key,timing(a),timing(b),f'{change(primary):+.2f}%',both('peak_bytes',2**30),
                        both('prepare_s'),both('kv_s') if key[0]=='decode' else '—'])
        changes = [change(pair) for pair in by_run.values()]
        if len(changes)>1:
            spread.append([*key,len(changes),f'{min(changes):+.2f}%',f'{median(changes):+.2f}%',
                           f'{max(changes):+.2f}%'])
    if not results:
        return ''
    out = ('<h2>Скорость обученных моделей · основная пара 180711</h2>'
           '<p>Для каждого режима блоки следуют в порядке dense, банк, банк, dense. После четырёх '
           'прогревочных вызовов каждый измеряемый вызов синхронизирован с GPU. В каждой строке '
           'показана медиана времени в мс ± MAD двух объединённых блоков на модель. '
           'Δ скорости — изменение токенов в секунду при переходе к банку. Положительное значение лучше. '
           'Для памяти и подготовки порядок в ячейке — dense / банк.</p>'
           '<p>Шаг train включает обратный проход и AdamW. Prefill обрабатывает контекст 512, '
           'decode — один токен при фиксированном KV-кеше на 511 токенов. '
           'Подготовка кеша вынесена отдельно. Ordinary означает обычный eager, det_eager и det_graph '
           'сравнивают детерминированные ядра без графа и с ним.</p>'
           +table(['Задача','B','Путь','Dense, мс','Банк, мс','Δ скорости','Пик GiB','Граф, с','KV, с'],results))
    if spread:
        out += ('<h3>Разброс по обученным парам</h3><p>Отдельно рассчитано изменение скорости '
                'для каждой пары. Показаны минимум, медиана и максимум по парам для каждого режима. '
                'Основной замер 180711 сохранён отдельно выше.</p>'
                +table(['Задача','B','Путь','Пар','Мин.','Медиана','Макс.'],spread))
    return out
