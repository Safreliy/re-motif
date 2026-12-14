"""Сборка автономного REPORT-MOSAIC.html из журналов и парного анализа."""
import csv
import json
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from statistics import mean, median

from .figures import color, example, label, svg
from .replay import check, cost, forward

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = ROOT / 'docs/neural_mosaic'
RUN = HERE / 'runs_gpu'
NAMES = dict(macro='Макросы', medoids='Два медоида', transfer='Перенос', random='Случайный банк', rnd_rms='Случайный с тем же RMS',
             split='Раздельные адреса', shuffle='Перемешанный банк', joint='Обучение с нуля',
             fixed='Фиксированная карта', untied='Свободные веса', mlp='MLP', source='Предобучение')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(v, digits=4):
    return f'{v:.{digits}f}'.replace('.', ',').replace('-', '−')


def percent(v):
    return fmt(100*v, 1) + '%'


def ci(interval, f=fmt):
    return '[' + ' … '.join(map(f, interval)) + ']'


def table(headers, rows, focus=''):
    body = ''
    for row in rows:
        cls = ' class="focus"' if row[0] == focus else ''
        body += f'<tr{cls}>' + ''.join(f'<td>{escape(str(v))}</td>' for v in row) + '</tr>'
    head = ''.join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    return ('<div class="scroll"><table><thead><tr>' + head +
            '</tr></thead><tbody>' + body + '</tbody></table></div>')


def group(groups, split='test', width=16, n=32, geometry='B', k=16):
    result, = [g for g in groups if (g['split'], g['width'], g['n'], g['geometry'], g['k']) ==
               (split, width, n, geometry, k)]
    return result


def metric(g, method='transfer'):
    return g['methods'][method]['mean']


def problem():
    return """
    <h2>Три локальных шага на строке</h2>
    <p>Вход и цель — по одному числу в каждой из 16 позиций. Независимый учитель трижды
    вычисляет uᵢ = a·xᵢ₋₁ + b·xᵢ + c·xᵢ₊₁ и заменяет строку на u / √(1 + u²).
    За границами стоят нули. Каждая программа задаёт порядок трёх разных
    фильтров из восьми. Программы разделены целыми тройками даже с точностью до перестановки.</p>
    <div class="grid"><div><span class="big">16</span>исходных программ. Все восемь операций
    встречаются при обучении общего банка.</div><div><span class="big">8</span>программ для
    выбора геометрии и числа типов по средней ошибке переноса.</div><div><span class="big">16</span>
    новых сочетаний для итоговой проверки. Каждому соответствует своя новая карта.</div></div>
    <p>Каждая вершина хранит один скаляр. Вход не кодируется, выход считывается целиком.
    Все четыре перехода собраны из плиток. Нет смещений, адаптеров и индивидуальных матриц
    между уровнями. Фиксированная сеть и учитель нечётны, f(−x) = −f(x).
    За три шага учитель зависит от входов в радиусе трёх позиций. По булевому распространению
    зависимостей все три графа за четыре перехода охватывают эти входы при ширинах 16 и 32.</p>
    <h3>Как близко можно подойти к учителю</h3>
    <p>Для отдельной программы достаточно ≤12 типов B, чтобы получить средний NMSE
    0,00209 на проверочных функциях и 0,00193 на новых при ширине 16.
    Это конструкция с известными правилами и собственным словарём для каждой программы.
    Она проверяет точность аппроксимации. Возможность найти столь же точный общий словарь
    по данным остаётся отдельным вопросом.</p>
    <details><summary>Конструкция и предел точного совпадения</summary>
    <p>Первый переход передаёт tanh(0,1x). Затем три перехода реализуют фильтры учителя,
    умноженные на отношение последовательных масштабов 0,1 → 1,15 → 1,15 → 1.
    Для получателя с m плитками в каждую записываем центральный коэффициент / √m,
    боковой × √m. После суммирования и нормировки восстанавливается трёхточечный фильтр.
    Достаточно трёх позиций плитки на шаг — два края и середина. См. <code>audit_tasks.py</code>,
    функция <code>witness</code>.</p>
    <p>На входе (s, 0, …) к позиции 3 с нумерацией от нуля ведёт ровно один
    трёхшаговый путь. Левые коэффициенты всех фильтров ненулевые. Композиция трёх
    скалярных преобразований на пути даёт a·s / √(1 + b·s²), a ≠ 0, b &gt; 0.
    При s → +∞ отклонение от предела имеет порядок 1/s². Для конечной сети с tanh
    первый слой на этом луче стабилизируется экспоненциально или постоянен, а остальные
    слои липшицевы. Обе функции вещественно аналитичны, поэтому точное совпадение даже
    в окрестности нуля потребовало бы совпадения на всей оси. Разные скорости сходимости
    это исключают. Малые ошибки на ограниченном диапазоне по-прежнему достижимы.</p></details>
    <h3>Как училась карта</h3>
    <p>На каждой позиции в прямом проходе выбран ровно один тип через argmax.
    На обратном шаге используется производная softmax с линейным снижением температуры
    от 1 до 0,25 (STE). Общий банк получает сумму градиентов всех вхождений.
    Предобучение на 256 строках каждой исходной программы занимает 600 шагов Adam.
    Адаптация на новых строках — 200 шагов. Шаг оптимизатора равен 0,02 для весов
    и 0,1 для логитов. Оценка всегда на последней жёсткой карте.</p>
    <p>При фиксированной карте обучаются только веса словаря. При совместном обучении
    с нуля меняются и веса, и карта. В варианте со свободными весами B каждое
    размещение получает собственные четыре числа. MLP состоит из двух полносвязных
    слоёв с tanh без смещений и 16 нейронами в скрытой строке.</p>
    <p>У переноса и случайного контроля одинаковые стартовые карты. Во втором случае
    словарь взят в момент до предобучения. Все методы видят одинаковые входы U(−1, 1).
    Для каждой программы взяты 512 отдельных строк оценки. В потоке данных каждой ширины
    проверены 45 056 уникальных строк. Обучающие наборы на 8, 32 и 128 строк вложены.</p>
    """


def pilot():
    data = read(DOC / 'pilot_analysis.json')['groups']
    rows = []
    for geo in 'ABC':
        for k in (4, 16):
            g = group(data, 'val', geometry=geo, k=k)
            p = dict(A=32, B=60, C=256)[geo]
            rows.append([geo+str(k), p, 16*k + p*(k-1).bit_length()//8,
                         *map(fmt, g['methods']['transfer']['by_seed']),
                         fmt(metric(g)), fmt(metric(g, 'random'))])
    free = [metric(group(data, 'val', n=1024, geometry=geo, k=4), 'untied') for geo in 'ABC']
    gradients = list(csv.DictReader((DOC / 'gradients.csv').read_text().splitlines()))
    diagnostics = []
    for geo, norm in [('A', 1), ('B', 0), ('B', 1), ('C', 0), ('C', 1)]:
        def stat(gain, field):
            values = [float(r[field]) for r in gradients if r['geometry'] == geo and
                      int(r['norm']) == norm and float(r['gain']) == gain]
            if len(values) != 16:
                raise ValueError('Неполная диагностика')
            return median(values)
        diagnostics.append([geo, 'да' if norm else 'нет',
                            *(fmt(stat(gain, 'input_over_output_grad'), 3)
                              for gain in (.5, 1., 1.5, 2.)), fmt(100*stat(1.5, 'saturated'), 2)+'%'])
    return f"""
    <h2>Почему выбрано перекрытие</h2>
    <p>На validation победила B с 16 типами. Числа после букв обозначают K.
    Сравнили два начальных состояния банка (seed 0 и 1) и восемь программ на каждое.
    До открытия test зафиксировали минимум среднего NMSE переноса. Меньше — лучше.
    Размер в байтах включает банк FP32 и упакованные индексы одной программы.</p>
    {table(['Вариант', 'Индексы', 'Байт', 'Seed 0', 'Seed 1', 'Перенос', 'Случайный'],
           rows, 'B16')}
    <p>В отдельной проверке со свободными весами на 1024 строках за 1200 шагов при seed 0
    получено A {fmt(free[0])}, B {fmt(free[1])}, C {fmt(free[2])}.
    Бюджет здесь больше, чем в переносе.</p>
    <details><summary>Нормировка, насыщение и градиенты до обучения</summary>
    <p>Медиана ‖∂loss/∂x‖₂ / ‖∂loss/∂ŷ‖₂ при разных масштабах инициализации g
    по 2 значениям K × 8 seed на исходных задачах. Последний столбец — доля выходов
    |ŷ| &gt; 0,99 при g = 1,5. Для A нормировка ничего не меняет.</p>
    {table(['Граф', 'Норм.', 'g = 0,5', '1', '1,5', '2', 'Насыщение'], diagnostics)}
    <p>При g = 0,5 градиент затухает. Без нормировки C насыщается почти на половине
    выходов. В основной серии g = 1,5 и деление на √m. Эти измерения характеризуют
    лишь инициализацию. Отдельные тесты в FP64 сопоставили выходы и градиенты
    скалярной суммы и пакетного графа с допусками 10⁻¹². Для B без нормировки проверена
    сумма градиентов разделяемых весов относительно исходного ScalarMosaic.</p></details>
    """


def maps(model):
    return """
    <h2>Как соседи делят один нейрон</h2>
    <p>Переход идёт сверху вниз. Цифра между четырьмя точками выбирает одну матрицу W.
    Её строка задаёт получателя, столбец — источник. На выходе каждой вершины применяется
    tanh(Σ / √m), где m — число входящих плиток. Результат становится общим входом
    следующего уровня. Нумерация колонок и типов начинается с нуля.</p>
    <h3>B · скользящие пары</h3>
    <p>Открытые края получают по одному вкладу, середина — по два. Для соседних
    матриц U и V сумма равна U₁₀xᵢ₋₁ + (U₁₁ + V₀₀)xᵢ + V₀₁xᵢ₊₁.
    При фиксированной карте получается трёхдиагональная матрица на каждом переходе.
    В примере взяты первые банк, программа и отложенный вход основной серии
    (seed 2, программа 0, строка 0).</p>
    """ + example(model, True) + """
    <details><summary>A · пары со сдвигом, включая край</summary>
    <p>На каждом втором переходе последняя колонка соединена с нулевой.
    Справа повторена колонка 0. Данные A16, seed 2, test, программа 0.</p>""" + example(
        read(RUN / 'extra/A16_2_test_16_4_32_transfer_mini.json')) + """
    </details><details><summary>C · все входные пары для каждой выходной</summary>
    <p>Каждый квадрат — матрица блоков одного перехода. Строка i обозначает
    выходную пару (2i, 2i+1), столбец j — входную (2j, 2j+1). Каждая выходная вершина
    получает вклады восьми блоков. Данные C16, seed 2, test, программа 0.
    Номера типов локальны для каждого банка.</p>""" + example(
        read(RUN / 'extra/C16_2_test_16_4_32_transfer_mini.json')) + '</details>'


def plot(series, ticks, title, low=0., high=None, log=False):
    from math import log10
    if high is None:
        high = max(max(row) for _, row, _ in series) * 1.05
    scale = log10 if log else float

    def y(val):
        return round(280 - (scale(val)-scale(low))/(scale(high)-scale(low))*230, 2)

    def x(i):
        return round(75 + 740*i/(len(ticks)-1), 2)

    content = ''
    for i in range(6):
        val = scale(low) + i*(scale(high)-scale(low))/5
        val = 10**val if log else val
        content += f'<path d="M75 {y(val)} H815" stroke="#c2d0d1"/>'
        content += label(62, y(val)+5, fmt(val, 2), 13, anchor='end')
    for i, tick in enumerate(ticks):
        content += label(x(i), 303, tick, 14)
    for pos, (name, row, shade) in enumerate(series):
        legend = 60+pos*200
        content += f'<rect x="{legend}" y="11" width="19" height="5" fill="{shade}"/>'
        content += label(legend+26, 19, name, 14, anchor='start')
        points = ' '.join(f'{x(i)},{y(val)}' for i, val in enumerate(row))
        content += f'<polyline points="{points}" fill="none" stroke="{shade}" stroke-width="2.6"/>'
        for i, val in enumerate(row):
            content += (f'<circle cx="{x(i)}" cy="{y(val)}" r="4.3" stroke="white" fill="{shade}">'
                        f'<title>{escape(name)} · {ticks[i]} → {fmt(val, 5)}</title></circle>')
    return '<figure>' + svg(850, 320, title, content) + f'<figcaption>{title}</figcaption></figure>'


def bank_chart(g):
    keys = ('random', 'rnd_rms', 'transfer', 'shuffle', 'joint', 'untied', 'mlp', 'split')
    def axis(v):
        from math import log10
        return round(245+320*log10(v/.05), 2)
    cells = ''
    for tick in (.05, .1, .2, .5, 1., 2., 4.):
        x = axis(tick)
        line = '#ad4228' if tick == 1 else '#c2d0d1'
        cells += f'<path d="M{x} 15 V330" stroke="{line}" stroke-dasharray="4 3"/>'
        cells += label(x, 353, fmt(tick, 2))
    for i, k in enumerate(keys):
        data = g['methods'][k]
        y = 33+i*39
        shade = color(0) if k == 'transfer' else '#34516a'
        x = axis(data['mean'])
        cells += label(225, y+5, NAMES[k], 15, shade, 'end')
        cells += f'<path d="M{x-3} {y-14} h6 v28 h-6Z" fill="{shade}" opacity=".4"/>'
        for j, v in enumerate(data['by_seed']):
            cells += (f'<circle cx="{axis(v)}" cy="{y+5*(j-2)}" r="4" '
                      f'fill="{shade}" stroke="white"><title>Seed {g["seeds"][j]} · '
                      f'{fmt(v)}</title></circle>')
    return ('<figure>' + svg(900, 365, 'Средний NMSE по банкам', cells) +
            '<figcaption>По горизонтали — NMSE в логарифмическом масштабе. Левее лучше. '
            'Точки сверху вниз — средние по программам для seed 2…6. Полоса показывает '
            'общее среднее метода, рыжая линия — нулевой прогноз. Выравнивание RMS '
            'добавлено после открытия test.</figcaption></figure>')


def paired(g):
    transfer = metric(g)
    c = g['contrasts']['random']
    if not (c['ci_delta'][0] > 0 and c['relative'] >= .1):
        raise ValueError('Изменился основной результат')
    ordinary = min(('untied', 'mlp'), key=lambda k: metric(g, k))
    if ordinary != 'mlp':
        raise ValueError('Изменился лучший обычный метод')
    rows = []
    for method in sorted(g['methods'], key=lambda k: metric(g, k)):
        comp = g['contrasts'].get(method)
        mark = ' *' if method in ('macro', 'medoids', 'rnd_rms') else ''
        rows.append([NAMES[method]+mark, fmt(metric(g, method)),
                     *( [fmt(comp['delta']), ci(comp['ci_delta']), str(comp['wins']) + '/80']
                        if comp else ['—'] * 3)])
    seeds = table(['Метод', *[f'Seed {s}' for s in g['seeds']]],
                  [[NAMES[k], *map(fmt, m['by_seed'])] for k, m in g['methods'].items()], 'Перенос')
    cells = table(['Seed', 'Программа', *map(NAMES.get, g['methods'])],
                  [[s, p, *(fmt(m['cells'][i][p], 6) for m in g['methods'].values())]
                   for i, s in enumerate(g['seeds']) for p in range(16)])
    return f"""
    <h2>Обученный банк выигрывает у исходного случайного</h2>
    <p>В B16 все соседние пары перекрываются, а число типов равно 16.
    Для новой программы меняли только индексы типов. На 32 примерах и при 200 шагах
    поиска словарь из исходных задач дал меньшую ошибку во всех 80 парных сравнениях
    с его же случайной инициализацией.</p>
    <div class="grid">
    <div><span class="big">{fmt(transfer)}</span>NMSE после переноса</div>
    <div><span class="big">{fmt(metric(g, 'random'))}</span>NMSE случайного банка</div>
    <div><span class="big good">−{percent(c['relative'])}</span>относительное снижение, 95% ДИ
    {ci(c['ci_relative'], percent)}</div>
    </div>
    <p><strong>Заданный порог пройден.</strong> Снижение средней ошибки превышает 10%,
    и нижняя граница интервала парной разности выше нуля. При этом исходный случайный
    банк в среднем хуже нулевого прогноза (NMSE = 1). Лучшая обычная сеть, MLP,
    имеет в {fmt(transfer/metric(g, ordinary), 2)} раза меньшую ошибку, чем перенос.
    По среднему также лучше совместное обучение с нуля, но интервал разности включает ноль.</p>
    {bank_chart(g)}
    {table(['Метод', 'NMSE ↓', 'Δ к переносу', '95% ДИ разности', 'Победы переноса'],
           rows, 'Перенос')}
    <p class="aside">* Дополнительные проверки после открытия test. Δ = ошибка метода − ошибка переноса. Положительное значение означает
    выигрыш переноса. Победы считаются по парам банк × программа. Интервалы описательные
    для всех сравнений, кроме заранее выбранного случайного контроля.</p>
    <details><summary>Единица наблюдения и расчёт интервала</summary>
    <p>Для каждой программы NMSE = Σ(ŷ − y)² / Σy² по всем отложенным скалярам без
    центрирования. Все 5 × 16 клеток получают одинаковый вес. Относительное снижение
    равно средней парной разности, делённой на среднюю ошибку контроля.</p>
    <p>В каждой из 20 000 реплик независимо выбирали с возвращением пять seed
    и шестнадцать программ и для всех методов брали одинаковое декартово произведение
    с кратностями. Показаны процентили 2,5 и 97,5% (PCG64, 91273).
    Оценка условна на источнике, разбиении и выборе по validation.
    При пяти банках точность интервала ограничена. Входы повторно не разыгрывались.
    Поправка за множественные сравнения не применялась.</p></details>
    <details><summary>Средние ошибки по пяти инициализациям</summary>{seeds}</details>
    <details><summary>Все пары основной серии · 80 строк</summary>{cells}</details>
    """


def failure(g):
    import numpy as np
    from .tasks import data, PROGRAMS
    err, i, p = max((v, i, p) for i, row in enumerate(g['methods']['transfer']['cells'])
                    for p, v in enumerate(row))
    seed = g['seeds'][i]
    base = f'B16_{seed}_test_16_4_32_'
    y = data('test')[3][p]
    curves = [('Цель', y[0], '#162f40')]
    values = {}
    for k, shade in [('transfer', color(1)), ('split', color(0)), ('mlp', color(2))]:
        with np.load(RUN / 'main' / (base + k + '.npz'), allow_pickle=False) as result:
            pred = result['pred'][p].astype(float)
        curves.append((NAMES[k], pred[0], shade))
        values[k] = float(((pred-y)**2).sum()/(y.astype(float)**2).sum())
        if abs(values[k]-g['methods'][k]['cells'][i][p]) > 1e-6:
            raise ValueError('Прогнозы и сводка расходятся')
    return f"""
    <h2>Где перенос дал наибольшую ошибку</h2>
    <p>Из всех 80 пар у B16 максимальный NMSE равен {fmt(err)}. Это seed {seed},
    программа {p}, фильтры {' → '.join(map(str, PROGRAMS['test'][p]))}.
    На той же паре раздельная адресация даёт {fmt(values['split'])}, MLP — {fmt(values['mlp'])}.
    Здесь целая плитка оставляет большую часть ошибки нулевого прогноза.</p>
    {plot(curves, list(range(16)), 'Первая отложенная строка выбранной пары. По горизонтали — колонка, по вертикали — значение. NMSE выше рассчитан по всем 512 строкам.', -1., 1.)}
    <p class="aside">Худшая пара выбрана после оценки специально для разбора провала.
    Эта иллюстрация не использовалась для настройки модели.</p>
    """


def storage(m):
    size = cost(m)
    first = (HERE / 'mini.json').stat().st_size
    return f"""
    <h2>Сколько занимает одна задача</h2>
    <p>В первом сохранённом примере B16 четыре перехода по 15 плиток.
    Словарь хранится единожды. После его передачи следующая карта той же формы занимает
    ещё 30 байт при плотной упаковке. Адреса вершин восстанавливаются по геометрии.</p>
    <div class="grid">
    <div><span class="big">256 Б</span>16 типов × 4 числа FP32</div>
    <div><span class="big">30 Б</span>60 индексов × 4 бита</div>
    <div><span class="big">{size['packed']} Б</span>полный двоичный файл с заголовком 12 байт</div></div>
    {table(['Вариант', 'Числа FP32', 'Индексы', 'Полезные байты', 'Байт логитов FP32'],
           [['A16', 64, 32, 272, 2048], ['B16', 64, 60, 286, 3840], ['C16', 64, 256, 384, 16384],
            ['B16, раздельно', 64, 240, 376, 15360], ['B16, ширина 32', 64, 124, 318, 7936],
            ['Свободные веса B', 240, 0, 960, 0], ['MLP 16 → 16 → 16', 512, 0, 2048, 0]], 'B16')}
    <p>Файл <code>mini.json</code> занимает {first} байт вместе с начальной картой,
    метаданными, входом, целью и прогнозом. Повторная упаковка конечной сети
    в двоичный формат сохраняет все значения FP32. После zlib уровня 9 получается
    {size['zlib']} байт, больше исходных {size['packed']}. В int64 одна карта требует
    {size['int64_map']} байт. Временные логиты не входят в сохранённую модель.
    Для поиска нужны также градиенты, состояния Adam и активации.</p>
    <p>На пример B16 приходится 240 произведений весов на входы до объединения,
    120 сложений внутри плиток и ещё 56 сложений соседних результатов,
    64 нормировки (8 единичных) и 64 tanh. Эквивалентная собранная
    трёхдиагональная матрица содержит 184 ненулевых позиции за четыре слоя,
    включая совпавшие рёбра. Это счёт по графу. Реальная задержка зависит от исполнителя.</p>
    """


def topology(a):
    rows = []
    for geo, p in zip('ABC', [32, 60, 256]):
        g = group(a['groups'], geometry=geo)
        delta = a['topology'].get(geo, {}).get('transfer')
        rows.append([geo, p, fmt(metric(g)), fmt(metric(g, 'random')),
                     fmt(delta['delta']) if delta else '—', ci(delta['ci_delta']) if delta else '—'])
    return f"""
    <h2>Что дало перекрытие</h2>
    <p>При K = 16, четырёх переходах и одинаковом числе шагов сравнили три графа
    на тех же новых функциях и пяти seed. Для каждого графа отдельно предобучали
    словарь. Сравнение A и C с B зафиксировано до открытия итоговой выборки.</p>
    {table(['Граф', 'Размещения', 'Перенос ↓', 'Случайный', 'Перенос − B', '95% ДИ'],
           rows, 'B')}
    <p>B выигрывает у A. Открытые соседние пары B согласуются с локальным правилом
    учителя, но у B также почти вдвое больше адресов. У C доступ ко всей строке
    при более чем четырёхкратном числе размещений. Доказательств превосходства B
    над C по ошибке недостаточно. Это сравнение графов вместе с их бюджетами карты.
    Причинную роль одного только перекрытия оно не выделяет.</p>
    """


def generalization(a):
    groups = a["groups"]
    diff = a["width32_minus_16"]["transfer"]
    methods = ['transfer', 'random', 'untied', 'mlp']
    budgets = [8, 32, 128]
    series = [(NAMES[k], [metric(group(groups, n=n), k) for n in budgets], color(i))
              for i, k in enumerate(methods)]
    small = group(groups, n=8)['contrasts']['untied']
    rows = []
    for split, w, n, name in [('test', 16, n, 'Новые') for n in budgets] + [
            ('source', 32, 32, 'Знакомые'), ('test', 32, 32, 'Новые'),
            ('irregular', 16, 32, 'Нерегулярные')]:
        g = group(groups, split, w, n)
        rows.append([name, w, n, *(fmt(metric(g, k)) for k in methods),
                     ci(g['contrasts']['random']['ci_delta'])])
    return f"""
    <h2>Восемь примеров меняют сравнение</h2>
    <p>При восьми строках обученный словарь опережает обе обычные сети.
    Разность NMSE для свободных весов и переноса равна {fmt(small['delta'])},
    95% ДИ {ci(small['ci_delta'])}. При 32 и 128 строках обе обычные сети
    обходят перенос. Бюджет в 200 шагов один и тот же. Это вторичный результат,
    зависящий от выбранных настроек оптимизации.</p>
    {plot(series, budgets, 'Новые программы при ширине 16. По горизонтали — число обучающих строк, по вертикали — средний NMSE в логарифмическом масштабе.', .05, 3., True)}
    {table(['Программы', 'Ширина', 'Строки', 'Перенос', 'Случайный', 'Свободные', 'MLP',
            '95% ДИ случайный − перенос'], rows)}
    <h3>Та же таблица весов при удвоении ширины</h3>
    <p>При ширине 32 использовали тот же банк, который обучался при ширине 16.
    С нуля искали только 124 индекса. На знакомых программах изменились ширина
    и входы. На новых проверялись одновременно ширина и функции. Для новых программ разность W32 − W16 равна {fmt(diff["delta"])},
    95% ДИ {ci(diff["ci_delta"])}. Банки и функции парные, строки независимы. Похожие средние
    не гарантируют равенства ошибок. У MLP на ширине 32 осталось 16 скрытых
    нейронов, поэтому появилась узкая промежуточная строка.</p>
    <h3>Проверка без общего правила по ширине</h3>
    <p>На каждом шаге каждой нерегулярной программы своя нормированная случайная
    тройка в каждой позиции. Выигрыш у исходной случайной инициализации сохраняется.
    Поэтому нельзя приписать его исключительно повторению одинаковых локальных
    операций. Радиус зависимости и вид нелинейности в этом контроле сохраняются.</p>
    """


def diagnostics(g):
    records = [json.loads(line) for line in (RUN / 'main/metrics.jsonl').read_text().splitlines()]
    stats, timing = [], []
    for k in ('source', 'transfer', 'random', 'shuffle', 'split', 'joint', 'fixed', 'untied', 'mlp'):
        data = [r for r in records if r['method'] == k]
        if len(data) != 80 or k != 'source' and abs(mean(r['nmse'] for r in data) - metric(g, k)) > 1e-5:
            raise ValueError(k)
        checkpoints = [read(RUN / 'main' / name) for name in sorted({r['checkpoint'] for r in data})]
        timing.append([NAMES[k], checkpoints[0]['steps'], fmt(median(c['seconds'] for c in checkpoints), 3),
                       fmt(median(c['peak_allocated'] for c in checkpoints)/2**20, 2),
                       fmt(median(c['peak_reserved'] for c in checkpoints)/2**20, 2)])
        if k != 'source' and 'counts' in data[0]:
            soft, hard, train = [mean(r[field] for r in data) for field in
                                 ('soft_nmse', 'nmse', 'train_nmse')]
            used = mean(sum(v > 0 for v in r['counts']) for r in data)
            mode = max(max(r['counts']) / sum(r['counts']) for r in data)
            stats.append([NAMES[k], fmt(train), fmt(soft), fmt(hard), fmt(hard-soft),
                          percent(mean(r['changed'] for r in data)), fmt(used, 1), percent(mode)])
    return f"""
    <h3>Разрыв между смесью и жёсткой картой</h3>
    {table(['Метод', 'Обуч. жёстк.', 'Тест смесь', 'Тест жёстк.', 'Разрыв', 'Сменились',
            'Типов', 'Макс. доля'], stats, 'Перенос')}
    <p>Смесь использует финальные логиты при температуре 0,25.
    Разрыв равен NMSE жёсткой карты минус NMSE смеси на тестовых входах.
    Прямой проход при поиске уже использовал жёсткий выбор. Разрыв характеризует
    альтернативное мягкое вычисление с дополнительной памятью.
    Указаны средняя доля изменённых адресов, среднее число задействованных типов
    и наибольшая доля одного типа среди всех отдельных карт. Для раздельного варианта
    учитываются адреса всех четырёх координат вместе.</p>
    <h3>Цена обучения на RTX 5070 Ti</h3>
    {table(['Метод', 'Шаги', 'Секунды', 'Пик занят, МиБ', 'Пик резерв, МиБ'], timing, 'Перенос')}
    <p>Медианы пяти запусков. За один запуск обрабатываются одновременно 16 программ.
    Время между синхронизациями CUDA охватывает цикл обучения с диагностикой,
    без записи и финального оценивания. Пики относятся к аллокатору PyTorch
    в процессе. Резерв учитывает кэш от предыдущих запусков. Предобучение оплачивается
    один раз для банка. Заново выполняется поиск карты на каждой задаче.</p>
    """


class Offline(HTMLParser):
    """Проверка, что ссылки разрешаются в том же документе."""
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == 'id':
                if value in self.ids:
                    raise ValueError('Повтор id')
                self.ids.add(value)
            elif key == 'href':
                if not value.startswith('#'):
                    raise ValueError(value)
                self.links.add(value[1:])
            elif key in ('src', 'srcset', 'poster', 'action', 'data'):
                raise ValueError(value)


def render(lead, sections):
    html = (HERE / 'report_template.html').read_text(encoding='utf-8')
    nav, body = '', ''
    for slug, title, text in sections:
        nav += f'<a href="#{slug}">{title}</a>'
        body += f'<section id="{slug}" data-title="{title}">{text}</section>'
    html = html.replace('{{lead}}', lead).replace('{{nav}}', nav).replace('{{sections}}', body)
    parser = Offline()
    parser.feed(html)
    parser.close()
    if parser.links != parser.ids or any(x in html.lower() for x in ('url(', '@import', '{{')):
        raise ValueError('Нарушена автономность или навигация')
    return html


def mechanism(a):
    g = group(a['groups'])
    rms = g['contrasts']['rnd_rms']
    fraction = a['rms_retained']
    def pct(x):
        return fmt(100*x, 2)+'%'
    rows = []
    for k, params, dictionary, addr in [
            ('transfer', 64, 0, 30), ('macro', 64, 16, 16),
            ('split', 64, 0, 120), ('medoids', 8, 0, 30)]:
        rows.append([NAMES[k], params*4, dictionary, addr, params*4+dictionary+addr,
                     params*4+dictionary+16*addr, fmt(metric(g, k))])
    return f"""
    <h2>Масштаб весов объясняет почти всю разницу</h2>
    <p>Предобучение уменьшило среднеквадратичное значение 64 весов с 0,994–1,064
    до 0,524–0,568 по пяти банкам. В отдельном контроле умножили исходный случайный
    банк на отношение норм обученного и исходного банков. Все относительные
    пропорции случайных весов сохранились. Для масштаба использована информация
    об обученном банке, метки новых программ при выборе коэффициента не нужны.</p>
    <blockquote><strong>{fmt(metric(g, 'rnd_rms'))} против {fmt(metric(g))}</strong>
    после выравнивания масштаба. Δ = {fmt(rms['delta'])}, 95% ДИ {ci(rms['ci_delta'])}.
    От исходной разности осталось {pct(fraction['fraction'])}, 95% ДИ
    {ci(fraction['ci_fraction'], pct)}.</blockquote>
    <p>Для tanh масштаб определяет, насколько быстро активации уходят в насыщение.
    Результат согласуется с переносом подходящей амплитуды весов.
    Убедительного дополнительного вклада конкретных выученных четвёрок здесь нет.
    Относительно самого контроля RMS снижение равно {percent(rms["relative"])},
    95% ДИ {ci(rms["ci_relative"], percent)}. Доля исходного выигрыша рассчитана как отношение двух парных разностей, обе пересчитывались
    в каждой реплике. Проверка масштаба, медоиды и макросы добавлены после открытия test.</p>
    <h3>Нужно ли хранить четвёрку целиком</h3>
    <p>При независимой перестановке значений каждой из четырёх координат между типами
    сохраняются их отдельные гистограммы. Такая проверка разрушает связи внутри плитки.
    Интервал разности с исходным словарём включает ноль. При раздельном выборе
    четырёх индексов из тех же столбцов ошибка ниже во всех 80 парах. Но адресов
    и временных логитов вчетверо больше. Этот контроль расширяет множество доступных
    матриц и не доказывает преимущество при равном бюджете.</p>
    <p>При четырёх битах на плитку другой контроль оставил два значения
    в каждой координате. Выбраны медоиды с минимальной суммой абсолютных отклонений
    на исходном словаре и образованы все 16 сочетаний. Поиск по-прежнему использует
    16 логитов. Разность с переносом {fmt(g['contrasts']['medoids']['delta'])},
    95% ДИ {ci(g['contrasts']['medoids']['ci_delta'])}. Сжатие сократило ещё и сам банк,
    поэтому здесь уравнена только стоимость адреса.</p>
    <h3>Макросы экономят место лишь при повторном использовании</h3>
    <p>Для каждого банка выбрали 16 наиболее частых горизонтальных пар в исходных
    картах. На каждом переходе искали семь непересекающихся пар и один одиночный тип.
    Таблица из 16 пар четырёхбитных ссылок занимает 16 байт. Обучаются 32 адреса на
    программу, всего 512 логитов (2048 байт FP32). Банк весов заморожен.</p>
    {table(['Режим', 'Банк, Б', 'Таблица, Б', 'Карта, Б', '1 задача, Б', '16 задач, Б', 'NMSE'],
           rows, 'Перенос')}
    <p>Для одной задачи запись с макросами на 2 байта больше базовой. На 16 задачах экономия
    составляет 208 байт. Но ограниченный выбор пар меняет поиск, и средняя ошибка
    превышает даже 1. Такая цена по качеству делает эту экономию непривлекательной.
    Все размеры здесь — плотная упаковка без заголовков и выравнивания.</p>
    """


def speed():
    timings = read(RUN / 'bench/summary.json')['median_us']
    rows = []
    for key in ['transfer', 'split', 'untied', 'mlp', 'assemble', 'dense']:
        name = dict(assemble='Сборка матриц B', dense='B после сборки').get(key, NAMES.get(key))
        entries = []
        for batch in ('1', '32', '512'):
            obs = [json.loads(s) for s in (RUN / f'bench/batch{batch}.jsonl').read_text().splitlines()]
            values = [r for r in obs if r['method'] == key and r['i'] >= 0]
            if len(values) != 100 or median(r['us'] for r in values) != timings[batch][key]:
                raise ValueError('Неполный замер задержки')
            entries.append(fmt(timings[batch][key], 2))
        rows.append([name, *entries, fmt(median(r['peak_extra'] for r in values)/1024, 1)])
    return f"""
    <h3>Меньший файл не дал ускорения</h3>
    <p>Латентность одного вызова в микросекундах для первой программы, seed 2.
    Замер на RTX 5070 Ti в режиме вывода, без передачи данных с CPU.
    После 20 прогревов взяты медианы 100 повторов со случайным порядком методов
    и синхронизацией CUDA. Показан также медианный дополнительный пик выделенной
    памяти при 512 строках.</p>
    {table(['Исполнитель', '1 строка', '32 строки', '512 строк', 'Пик, КиБ'], rows)}
    <p>Для ускоренной B можно один раз суммировать совпавшие рёбра и включить
    нормировку в четыре плотные матрицы 16 × 16. Их кэш занимает ещё 4096 байт.
    Сборка измерена отдельно. Этот вариант быстрее прямого прохода по плиткам,
    но во всех трёх размерах пакета MLP быстрее обоих исполнителей B.
    На таких малых задачах существенны накладные расходы вызовов PyTorch.</p>
    """


def reproduce(m, a):
    return f"""
    <h2>Как проверить расчёт</h2>
    <p>В репозитории из корня выполните команды ниже. Для первой нужен только
    Python 3.10 или новее. Файл <code>mini.json</code> читается как данные.
    Ключ <code>pred</code> хранит прогноз PyTorch, <code>y</code> — цель.
    Ключи <code>initial_layout</code> и <code>layout</code> задают начальные и конечные индексы.</p>
    <pre>python experiments/neural_mosaic/replay.py
python experiments/neural_mosaic/replay.py --before
python experiments/neural_mosaic/replay.py --pack mini.nm
python -m experiments.neural_mosaic.verify_exports
python -m experiments.neural_mosaic.report</pre>
    <p>Первые три команды проверяют совпадение контрольного прогноза и нечётность,
    а также точное восстановление данных после упаковки. Для данного примера
    max |Δ| к PyTorch равен {check(m):.3g}. Независимый скалярный проход проверен
    для 47 экспортов по 512 строк программы 0. Максимальная ошибка меньше 3,06·10⁻⁷.</p>
    <p>Последние две команды используют NumPy и сохранённые результаты.
    Сводка серий main, extra и probe включает {a['rows']} строк
    из {a['prediction_files']} файлов с прогнозами. Ещё 408 строк относятся к пилоту
    и 230 новых строк — к последней проверке с множителем 0,5 и фильтрами.
    Всего 3678 уникальных строк и 259 моделей. Сырые NMSE, прогнозы и карты
    находятся в <code>experiments/neural_mosaic/runs_gpu/</code>.
    Инструкции — <code>docs/neural_mosaic/reproduce.md</code>, правила до выбора —
    <code>docs/neural_mosaic/protocol.md</code>, пересчёт —
    <code>docs/neural_mosaic/analysis.json</code>.</p>
    <p>Границы результата — синтетические нечётные задачи, четыре перехода,
    фиксированный учитель, пять предобучений и один режим поиска.
    Перенос на другую глубину и внешние данные здесь не проверен.</p>
    """


def extra_filters():
    a = read(DOC / 'filters_analysis.json')
    regular, filters = group(a['groups']), group(a['groups'], 'filters')
    cols = ('transfer', 'random', 'half', 'untied', 'mlp')
    names = dict(median3='Медиана 3', median5='Медиана 5', box3='Среднее 3',
                 gaussian5='Гаусс 5', derivative3='Производная 3', laplace3='Лапласиан 3')
    rows = [[names[name], *(fmt(filters['methods'][k]['by_program'][j]) for k in cols)]
            for j, name in enumerate(a['filter_names'])]
    rows.append(['Среднее', *(fmt(metric(filters, k)) for k in cols)])
    main_delta = regular['contrasts']['half']
    filter_delta = filters['contrasts']['half']
    return f"""
    <h2>Можно ли обойтись одним множителем</h2>
    <p>После основной серии проверили единый коэффициент 0,5, подсказанный
    изменением масштаба в пилоте. При каждом seed брали случайные веса и делили их
    пополам без доступа к предобученному банку этого запуска. Шаги, примеры
    и начальные карты совпадают с переносом. Другие коэффициенты не перебирали.</p>
    <p>На 16 новых трёхшаговых программах NMSE такого контроля равен
    <strong>{fmt(metric(regular, 'half'))}</strong> против {fmt(metric(regular))} у переноса.
    Разность {fmt(main_delta['delta'])}, 95% ДИ {ci(main_delta['ci_delta'])}.</p>
    <h3>Шесть стандартных фильтров</h3>
    <p>Новые независимые случайные строки и шесть фиксированных фильтров без
    трёхшаговой композиции. Число в названии — ширина окна. За краями строки нули.
    Фильтры нечётны, для медианы гладкая сеть может дать лишь приближение.
    Это отдельная синтетическая проверка. Настройки те же, по 32 строки обучения
    и по 512 строк оценки на задачу.</p>
    {table(['Фильтр', 'Перенос', 'Случайный', 'Случайный × 0,5', 'Свободные', 'MLP'],
           rows, 'Среднее')}
    <p>Разность между случайным банком × 0,5 и переносом равна
    {fmt(filter_delta['delta'])}, 95% ДИ {ci(filter_delta['ci_delta'])}.
    Оба интервала включают ноль. Для двух наборов задач выигрыш у простого
    изменения масштаба не установлен. На фильтрах в среднем лучше всего свободные веса B.
    Малое число фильтров ограничивает обобщение.</p>
    """


def main():
    a = read(DOC / 'analysis.json')
    g = group(a['groups'])
    model = read(HERE / 'mini.json')
    lead = f"""<p>На 32 примерах замороженный словарь снижает ошибку на
    <strong>{percent(g['contrasts']['random']['relative'])}</strong> относительно своей случайной
    инициализации. После выравнивания масштаба весов убедительного преимущества
    не остаётся. Ценность выученной связки четырёх весов не подтверждена.</p>"""
    sections = [
        ('results', 'Перенос', paired(g)),
        ('mechanism', 'Механизм', mechanism(a)),
        ('maps', 'Карты', maps(model)),
        ('about', 'Протокол', problem()),
        ('pilot', 'Пилот', pilot()),
        ('geometry', 'Топология', topology(a)),
        ('curve', 'Обобщение', generalization(a)),
        ('filters', 'Фильтры', extra_filters()),
        ('failure', 'Провал', failure(g)),
        ('cost', 'Цена', storage(model)+diagnostics(g)+speed()),
        ('reproduce', 'Проверка', reproduce(model, a)),
    ]
    path = ROOT / 'REPORT-MOSAIC.html'
    path.write_bytes(render(lead, sections).encode('utf-8'))
    print(path.name, path.stat().st_size)


if __name__ == '__main__':
    main()
