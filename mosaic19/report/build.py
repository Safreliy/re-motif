"""Offline deterministic report. Run from any directory."""
from pathlib import Path
from html import escape
import csv
import hashlib
import io
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
GIB = 2**30
FIELDS = 'area stage run scope split method metric value unit source sha256'.split()
AREAS = {
    'A': ('Геометрия', 'На общих входах из объединения маршрутов сравнить угол весов и ошибку после переноса масштаба на другие документы.'),
    'B': ('Микродистилляция', 'Разделять ошибку отдельного эксперта, взвешенной суммы и качество сети. Учитывать байты банка, карт и остатка.'),
    'C': ('Повторное использование', 'Сравнить сумму по экспертам с вычислением Bₖ(x) один раз для каждого уникального k с коэффициентом Σᵢ pᵢaᵢₖ.'),
    'D': ('Замороженный банк', 'Сопоставлять обучаемые параметры и полный размер хранения отдельно.'),
    'E': ('Размещение и скорость', 'Отдельно проверять выборку строк PLE на CPU и выполнение всей текстовой сети в VRAM.'),
}
STAGES = {'estimate':'Расчёт','pilot':'Пилот','test':'Итоговый тест','audit':'Проверка'}

def table(headers, rows):
    def row(items, tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in items)+'</tr>'
    return '<div><table><thead>'+row(headers,'th')+'</thead><tbody>'+''.join(row(r,'td') for r in rows)+'</tbody></table></div>'

def load():
    seen = set()
    rows = []
    for line in (ROOT/'evidence.jsonl').read_text('utf8').splitlines():
        r = json.loads(line)
        if set(r) != set(FIELDS) or any(not isinstance(r[k],str) or not r[k].strip() for k in FIELDS if k!='value'):
            raise ValueError('incomplete evidence')
        if type(r['value']) not in (float,int) or not math.isfinite(r['value']):
            raise ValueError('invalid number')
        if r['area'] not in AREAS or r['stage'] not in STAGES or (r['stage']=='test' and r['split']!='test'):
            raise ValueError('invalid protocol')
        key = tuple(r[k] for k in FIELDS[:7])
        if key in seen:
            raise ValueError('duplicate metric')
        seen.add(key)
        src = (ROOT/r['source']).resolve()
        if ROOT not in src.parents or hashlib.sha256(src.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('source mismatch')
        rows.append(r)
    return rows

def first_pilot():
    path = ROOT/'sources/L00'
    def read(name):
        return json.loads((path/name).read_bytes())
    def lines(name):
        return [json.loads(line) for line in (path/name).read_bytes().splitlines()]
    bank = read('bank_L00_K064_S2_R0.json')
    c = read('C_bank_L00_K064_S2_R0.json')
    g = c['graph']
    teacher = read('teacher_early.json')
    controls = lines('controls_L00_all_dev.jsonl')
    adapters = lines('D00.jsonl')
    dev = bank['inputs']['dev']['sha256']
    if any(r['sha256']!=bank['inputs'][r['split']]['sha256'] for r in teacher):
        raise ValueError('teacher inputs')
    if any(r['sha256']!=dev for r in controls) or dev!=c['dev_sha']:
        raise ValueError('dev mismatch')
    if c['map_sha']!=bank['sha256'] or not {dev,bank['sha256']} <= set(adapters[0]['sha'].values()):
        raise ValueError('checkpoint mismatch')
    ids = [i for split in bank['inputs'].values() for i in split['docs']]
    if len(ids)!=len(set(ids)):
        raise ValueError('overlap')
    hist = bank['history']
    svg = '<svg viewBox="0 0 600 245" role="img" aria-label="Потери по шагам">'
    for y in [0,.2,.4,.6]:
        svg += f'<path stroke="#ccd5d7" d="M45 {205-300*y}h525"/><text x="4" y="{210-300*y}">{y}</text>'
    for step,_,_ in hist:
        svg += f'<text x="{40+8*step}" y="229">{step}</text>'
    for j,color in [(1,'#00685f'),(2,'#b44612')]:
        points = ' '.join(f'{45+8*r[0]},{205-300*r[j]:.3f}' for r in hist)
        svg += f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/>'
    svg += '</svg>'
    b = """<h3>Обучение K64, две связи, без остатка</h3>
    <p>Общий банк из 64 нелинейных компонентов BF16 обучался на 2 048 токенах восьми документов. На калибровку и dev пришлось по четыре других документа, по 1 024 токена. Повторная проверка маршрутов учителем дала нулевую максимальную разницу. В независимом контроле identity NMSE суммы составила 0,00000618.</p>
    <p>За 64 шага (seed 19, batch 128, lr 0,0001) обучение заняло 2,606 с. Норма изменения gate равна 9,228. График показывает значения на обучающих мини-батчах по номеру шага. <strong>Зелёная линия — локальная ошибка с поправкой на редкость</strong>, <b style="color:#b44612">оранжевая — ошибка суммы</b>.</p>""" + svg
    compare = []
    for r in controls:
        if r['method'] in ('q2','q3','q4','mixed64','shared64'):
            compare.append((r['method'],r['bytes'],r))
    for key in ('initial','trained'):
        compare.append((key,sum(bank['payload'].values()),bank[key]))
    b += table(['Схема','Байт без контейнера','NMSE экспертов','NMSE суммы'],[(key,n,f"{r['expert_nmse']:.6f}",f"{r['moe_nmse']:.6f}") for key,n,r in compare])
    b += '<p>Включая 6 144 байта индексов и коэффициентов, банк даёт 2,00× относительно FP8 со шкалами. При близком числе байтов mixed64 даёт примерно в 9,6 раза меньшую ошибку суммы на этом dev. Бюджет квантования расчётный.</p>'
    grid = []
    for f in sorted(path.glob('bank_*_n64_s1901.json')):
        item = json.loads(f.read_bytes())
        if item['inputs']!=bank['inputs']:
            raise ValueError('grid inputs')
        a = item['args']
        size = sum(item['payload'].values())
        grid.append([a['k'],a['s'],a['rank'],size,f"{805502976/size:.3f}×",f"{item['trained']['expert_nmse']:.5f}",f"{item['trained']['moe_nmse']:.5f}"])
    b += '<h3>Второй пилот · seed 1901, 64 шага</h3>'+table(['K','Связи','Ранг','Байт','Сжатие','NMSE экспертов','NMSE суммы'],grid)
    b += '<p>K32 с остатком ранга 8 даёт 3,69× на слое. Ошибка суммы выше, чем у q2, который требует на 4 200 448 байт меньше. Для K64 переход от одной связи к четырём улучшает NMSE суммы с 0,1252 до 0,1189. Здесь оценён только L00.</p>'
    audit = read('audit_bank_L00_K064_S2_R0.json')
    if audit['sha256']!=bank['sha256'] or audit['payload_bytes']!=sum(bank['payload'].values()):
        raise ValueError('audit mismatch')
    b += '<p>Аудит банка с seed 19 обнаружил изменения всех 64 компонентов и воспроизвёл NMSE суммы с абсолютным отклонением 0,00000763. Расхождение двух способов суммирования на фиксированных выходах составило 9,79×10⁻⁸.</p>'
    paired = lines('grid_L00_dev.jsonl')
    b += '<p>Парный bootstrap по четырём документам, 5 000 повторов, seed 1919. Положительная разность означает преимущество смешанного квантования при близком бюджете.</p>'
    b += table(['Банк','Контроль','Δ NMSE суммы','95% интервал'],[(r['a'],r['b'],f"{r['moe']['delta']:.5f}",f"[{r['moe']['low']:.5f}, {r['moe']['high']:.5f}]") for r in paired])
    b += '<p>При бюджете 268 173 568 байт (3,004×) перевод 138 экспертов из q2 в q3 дал NMSE суммы 0,04981 по оценке выигрыша на калибровке, 0,05029 по энергии, 0,06400 по частоте и 0,12456 при случайном выборе. Это локальные результаты L00.</p>'
    totals = {}
    edges = []
    for j,(expert,p,ks,aa) in enumerate(zip(g['experts'],g['p'],g['bank'],g['coef'],strict=True)):
        if bank['ids'][expert]!=ks or bank['coef'][expert]!=aa:
            raise ValueError('edge mismatch')
        for k,a in zip(ks,aa,strict=True):
            totals[k] = totals.get(k,0)+p*a
            edges.append((j,k,p*a))
    ys = {k:55+85*i for i,k in enumerate(sorted(totals))}
    graph = '<svg viewBox="0 0 600 375" role="img" aria-label="Связи восьми экспертов с банком">'
    for j,k,v in edges:
        color = '#00685f' if v>=0 else '#b44612'
        graph += f'<path d="M165 {30+j*45} C290 {30+j*45} 290 {ys[k]} 410 {ys[k]}" stroke="{color}" fill="none" stroke-width="{1+24*abs(v)}"><title>p × a = {v:.8f}</title></path>'
    for j,(expert,p) in enumerate(zip(g['experts'],g['p'])):
        graph += f'<text x="5" y="{36+j*45}">E{expert} · p={p:.5f}</text>'
    for k,y in ys.items():
        graph += f'<text x="422" y="{y+6}">B{k} · Σ={totals[k]:.6f}</text>'
    graph += '</svg>'
    composition = """<h3>Граф сборки L00 · K64 S2</h3>
    <p>Строка 55 выбрана по максимальному пересечению среди первых 128 токенов dev. Слева показаны ID и вероятности маршрутов, справа — суммарные коэффициенты компонентов. Толщина зависит от |pᵢaᵢₖ|, оранжевым отмечен отрицательный вклад. На этом токене 16 связей ведут к четырём компонентам.</p>""" + graph
    composition += """<p>На 128 токенах среднее число вызовов после объединения составило 9,789 против 16 наивных и 8 у учителя. Медианы grouped составили 2,697, 2,669 и 6,919 мс соответственно. Экономия вызовов относительно наивного пути здесь не ускорила его. Относительная L2 между объединённым и наивным выходами BF16 равна 0,00207.</p>"""
    composition += '<p>При сохранении одних и тех же выходов компонентов перестановка сложений даёт L2 7,63×10⁻⁸ в FP32 и 1,63×10⁻¹⁸ в FP64. Основная погрешность приходится на пересчёт матриц в группах другой формы. Отключение сокращённой точности редукции BF16 снижает расхождение до 0,0000585.</p>'
    fit = read('C_fit_bank_L00_K064_S2_R0.json')
    if fit['dev_sha']!=dev or fit['source_sha']!=bank['sha256']:
        raise ValueError('coactivation source')
    composition += '<h3>Штраф за число уникальных компонентов</h3><p>Теперь оценены все 1 024 токена dev. При λ=0,1 удалось опуститься ниже восьми вызовов. Для λ=0,1 на первых 128 токенах измерены 7,82 вызова и 2,626 мс grouped против 2,593 мс наивного варианта и 6,929 мс учителя.</p>'
    composition += table(['Штраф','Вызовы на токен','p95','L2 суммы'],[['исходная карта' if r['penalty'] is None else r['penalty'],f"{r['calls']:.3f}",r['p95_calls'],f"{r['moe']:.5f}"] for r in fit['rows']])
    return {'E':'<h3>Частичный проход на GPU</h3><p>Только embedding и L00. Эксперты q2 заняли 213 909 504 байта, весь загруженный префикс — 500 929 152 байта на CUDA. Пики allocated / reserved при загрузке — 4 558 251 520 / 4 632 608 768 байт. Выход имеет форму [1, 32, 8192]. В этом проходе нет таблицы PLE и остальных 39 слоёв. Физический объём по CUDA 17 094 475 776 байт меньше номинальных 16 ГиБ.</p>', 'A':"""<p>На L00 46 экспертов встречались менее восьми раз на калибровке. Для остальных 210 направленных пар функциональный подбор дал общую относительную L2 0,956 против 0,996 по косинусу весов. При пороге 0,75 обе выбранные пары провалили dev. На пороге 0,90 прошли 20 из 24. При K80 центры покрывают 79,69% взвешенной энергии. Для исключённых экспертов переход от S4 к плотной карте меняет L2 лишь с 0,9055 до 0,8972. В картах ниже учитывается вес p², в парном тесте обоим экспертам подаются одинаковые входы из объединения маршрутов.</p>""",
            'B':b,'C':composition,
            'D':"""<p>На L00 минимум относительной L2 суммы при seed 1901 дал фиксированный банк (0,34922). При бюджете порядка 1 млн параметров в проекции на 40 слоёв динамические связи дали 0,34960, LoRA — 0,35056. Это точечные оценки на четырёх документах. Для трёх seed динамический вариант дал диапазон 0,34889–0,34998. На Python dev при 384 связях Astra и жадный поиск предложили по восемь сборок. У обоих победила 3456 с L2 0,33763. SQL не проверялся. Показаны параметры и байты одного слоя, время подготовки кэша вынесено отдельно.</p>"""}


def hybrid_section():
    import random
    root = ROOT/'sources/B3'
    records = []
    teacher = {r['split']:r for r in json.loads((root/'teacher_full.json').read_bytes())}
    for p in sorted(root.glob('bank_L00_K192*.json')):
        d = json.loads(p.read_bytes())
        if len(d['inputs']['dev']['docs'])!=17:
            continue
        for split,r in d['inputs'].items():
            if r['sha256']!=teacher[split]['sha256'] or r['tokens']!=teacher[split]['tokens']:
                raise ValueError('B3 input mismatch')
        if d['trainable']!=192*512+256*2 or d['delta_gate_l2']!=0:
            raise ValueError('B3 parameters')
        size = 3*512*2048*((80*4+112*3)//8+192*2//128)+192*512*4+256*2*(8+4)
        if size!=sum(d['payload'].values()) or size>d['bytes']:
            raise ValueError('B3 accounting')
        before,after = (d[k]['docs'] for k in ('initial','trained'))
        if before.keys()!=after.keys() or len(before)!=17:
            raise ValueError('B3 pairing')
        rng = random.Random(1919)
        deltas = []
        for _ in range(5000):
            sample = rng.choices(sorted(before),k=17)
            def nmse(rows):
                return sum(rows[i][2] for i in sample)/sum(rows[i][3] for i in sample)
            deltas.append(nmse(after)-nmse(before))
        deltas.sort()
        records.append([d['args']['seed'],f"{d['initial']['moe_nmse']:.6f}",f"{d['trained']['moe_nmse']:.6f}",
                        f"{d['trained']['expert_nmse']:.6f}",f"[{deltas[125]:.6f}, {deltas[4874]:.6f}]",
                        f"{d['train_seconds']:.3f}",d['bytes']])
    if [r[0] for r in records]!=[1901,1902,1903]:
        raise ValueError('missing B3 seed')
    return """<h3>Гибридный банк B3 · расширенный пилот L00</h3>
    <p>Вместо 64 компонентов BF16 взяты 192 центра, из них 80 хранятся в q4 и 112 в q3. У эксперта две связи. Матрицы зафиксированы. Обучались 98 304 поканальных масштаба и 512 коэффициентов за 128 шагов. В train 20 720 токенов из 82 документов, в calibration и dev по 4 352 токена из 17 документов. В названии файла full обозначает расширение выборки одного слоя.</p>
    <p>NMSE суммы при простом отсечении до 192 центров до квантования равна 0,000761, с картой — 0,000743. Квантование повышает ошибку до 0,015695. Подгонка возвращает часть качества. Малую конечную ошибку нельзя целиком приписать повторному использованию компонентов.</p>
    <p>Матрицы, шкалы групп по 128 весов, поканальные масштабы, индексы и связи занимают 267 786 240 байт. С учётом контейнера сохраняется 3,008× относительно 805 502 976 байт исходных routed-весов слоя. Это локальная оценка хранения.</p>""" + table(
        ['Seed','До, MoE','После, MoE','После, эксперты','Δ MoE, 95%','Секунды','Байт файла'],records
    ) + '<p>В таблице приведены NMSE. Интервал изменения после подгонки рассчитан парным bootstrap по 17 документам dev, 5 000 повторов, seed 1919. Все запуски используют одни и те же входы. В малом пилоте на четырёх документах dev B3 дал 0,011711 против 0,05029 у q2/q3 с выбором по энергии.</p>'


def ablations(sections):
    path = ROOT/'sources/ablation'
    rows = []
    dev = json.loads((ROOT/'sources/B3/bank_L00_K192_S2_R0_full_q4x80.json').read_bytes())['inputs']
    for f in sorted(path.glob('bank*')):
        d = json.loads(f.read_bytes())
        if d['inputs']!=dev:
            raise ValueError('ablation splits')
        rows.append([d['args']['k'],d['args']['q4'],d['bytes'],
                     *[f"{d[mode]['moe_nmse']:.6f}" for mode in
                       ('quant_pruned','initial','trained_no_sharing','trained')]])
    sections['B'] = """<h3>Вклад общих связей при близком размере файла</h3>
    <p>На расширенном dev L00 минимальная NMSE суммы в этой серии у K176. Из 176 компонентов 131 хранятся в q4 и 45 в q3. Отключение общих связей после подгонки повышает NMSE с 0,010440 до 0,010812. Основная часть улучшения сохраняется и без этих связей. В контроле оставлены только собственные связи центров, выходы исключённых экспертов обнулены. Все четыре запуска используют seed 1901.</p>""" + table(
        ['K','Из них q4','Байт файла','До, без общих','До, все','После, без общих','После, все'],rows)+sections['B']
    fused = json.loads((path/'fused_L00_K064_S2_R0.json').read_bytes())
    baseline = json.loads((ROOT/'sources/L00/C_bank_L00_K064_S2_R0.json').read_bytes())
    if any(fused[k]!=baseline[k] for k in ('map_sha','dev_sha')):
        raise ValueError('fused source')
    times = []
    for n in (1,128,1024):
        batch = {r['mode']:r['full'] for r in fused['rows'] if r['n']==n}
        times.append([n,*[f"{batch[m]['ms']:.4f}" for m in ('teacher','naive','union','lookup')],
                      f"{batch['naive']['ms']/batch['union']['ms']:.2f}×"])
    sections['C'] += """<h3>Совместное вычисление gate и up · K64 S2</h3>
    <p>Медианы по 15 повторам в мс. На 1 024 токенах агрегация даёт выигрыш и снижает временную память с 394 461 696 до 246 395 904 байт. Для одного и 128 токенов преимущества по времени нет. Вариант lookup использует таблицу 131 072 байта. Это измерение вычислений экспертов одного слоя.</p>""" + table(
        ['Токены','Учитель','Наивный','Агрегация','Lookup','Наивный / агрегация'],times)
    sections['E'] += """<p>При потоковой загрузке того же префикса пик allocated снизился до 756 136 960 байт, reserved до 778 043 392. Форма и RMS совпали. Поточечное равенство этой проверкой не установлено. Для реальной упаковки q2/q3 с 138 экспертами q3 по энергии получено 268 173 824 байта со служебной картой и NMSE суммы 0,050313 на малом dev.</p>"""


def audit_section(sections):
    folder = ROOT/'sources/audit'
    pairs = []
    controls = {r['method']:r for r in map(json.loads,(folder/'controls_L00_allocate_dev.jsonl').read_bytes().splitlines())}
    for r in map(json.loads,(folder/'paired_L00_dev.jsonl').read_bytes().splitlines()):
        if r['b'] not in ('dp4','dp6'):
            continue
        control = controls[r['b']]
        if r['dev_sha256']!=control['sha256'] or r['control_moe']!=control['moe_nmse']:
            raise ValueError('DP pairing')
        m = r['moe']
        pairs.append([r['a'],r['b'],f"{r['bank_moe']:.6f}",f"{control['moe_nmse']:.6f}",f"{m['delta']:.6f}",f"[{m['low']:.6f}, {m['high']:.6f}]"])
    sections['B'] += '<h3>Сильный контроль при 3×</h3><p>Динамическое программирование распределяет биты между экспертами по ошибке на calibration с весом p². DP4 выбирает 0, 2, 3 или 4 бита, DP6 допускает также 5 и 6. Ноль означает пропуск. Расчётный размер обоих контролей 267 387 136 байт. На 17 документах dev точечные оценки K176 и K192 ниже, чем у DP6, но парные интервалы разности для обоих включают ноль. Для DP4 интервалы лежат ниже нуля. Варианты подбирались на dev.</p>'+table(
        ['Банк','Контроль','NMSE банка','NMSE контроля','Δ','95% интервал'],pairs)
    sections['A'] += '<p>Повторная маршрутизация по документам на CUDA точно воспроизвела ID и вероятности во всех трёх выборках обоих пилотов L00. Иной размер пакета изменил набор экспертов на 135 из 1 024 токенов малого dev (139 из 8 192 назначений). Для сравнений используются зафиксированные маршруты одного запуска.</p>'
    sections['D'] += '<p>Для сетевой проверки SQL подготовлены 24 вопроса по 20 базам, 3 681 токен. Один ответ меняет точность на 4,17 п.п. Разрешения этой выборки недостаточно для подтверждения порога в 2 п.п.</p>'


def packed_section(sections):
    import statistics
    path = ROOT/'sources/packed'
    def get(name):
        return json.loads((path/name).read_bytes())
    compare = []
    dev = get('bricks_L00.json')['inputs_sha256']
    for f in ('bricks_L00.json','bricks_L00_w4.json'):
        d = get(f)
        if d['inputs_sha256']!=dev:
            raise ValueError('brick inputs')
        for key,r in d['variants'].items():
            compare.append([d['config']['width'],key,r['bytes'],f"{r['metrics']['dev']['ridge']['moe_nmse']:.6f}"])
    sections['B'] += '<h3>Общие группы каналов</h3><p>На четырёх документах малого dev уменьшение ширины общей группы с 16 до 4 снизило NMSE суммы. При ширине 4 интервал разности с частными группами близкого размера включает ноль. Вычисления gate и up можно разделить между экспертами, а down остаётся индивидуальным. Для сравнения, q2/q3 с выбором по энергии дал 0,05029 при несколько большем бюджете.</p>'+table(
        ['Каналы','Вариант','Байт','NMSE суммы'],compare)
    cap = get('capped_L00_K176_S2_R0_fullab_q4x131.json')
    src = json.loads((ROOT/'sources/ablation/bank_L00_K176_S2_R0_fullab_q4x131.json').read_bytes())
    if cap['map_sha']!=src['sha256'] or cap['dev_sha']!=src['inputs']['dev']['sha256']:
        raise ValueError('expanded source')
    sections['C'] += '<h3>Ограничение числа компонентов K176</h3><p>После суммирования оставлены компоненты с наибольшими |Σᵢ pᵢaᵢₖ|. Для распакованного BF16-банка B4 ошибка и вызовы усредняются по 4 352 токенам, время измерено на 1 024. При лимите 8 погрешность близка к полной сумме. Ниже 8 ошибка заметно растёт.</p>'+table(
        ['Лимит','Вызовы','NMSE суммы','мс за 1 024'],[
        [{None:'Без объединения',0:'Без лимита'}.get(r['cap'],r['cap']),f"{r['calls']:.3f}",f"{r['moe_nmse']:.6f}",f"{r['full']['ms']:.4f}"] for r in cap['rows']])
    checks = []
    for k,q in [(176,131),(192,80)]:
        stem = f'bank_L00_K{k}_S2_R0_all_q4x{q}.json'
        bank = get(stem)
        chk = get('packed_'+stem)
        limited = get(stem.replace('bank_','capped_'))
        if not (bank['sha256']==chk['bank_sha256']==limited['map_sha'] and
                dev['dev']==chk['dev_sha256']==limited['dev_sha']==bank['inputs']['dev']['sha256'] and
                chk['payload']==sum(bank['payload'].values()) and chk['file_bytes']==bank['bytes']):
            raise ValueError('packed bank mismatch')
        r = next(x for x in chk['timings'] if x['tokens']==1024)
        checks.append([k,chk['payload'],chk['file_bytes'],f"{r['nmse']:.6f}",f"{r['rel_l2']:.2g}"])
    sections['E'] += '<h3>Упакованные банки на GPU</h3><p>Малый dev, 1 024 токена. Суффикс all обозначает серию банков для сети, здесь измерен только L00. Относительная L2 сравнивает выход с развёрнутым банком, NMSE — с учителем. Отдельный проход с K192 через embedding и L00 занял 554 805 888 байт зарегистрированных тензоров CUDA.</p>'+table(
        ['K','Тензоры, Б','Файл, Б','NMSE','L2'],checks)
    sections['E'] += '<p>Для сравнения скорости используем только чередование ABBA с четырьмя прогревами, синхронизацией CUDA и 16 замерами каждого варианта. В этой серии K176 быстрее K192. Время отдельных запусков зависит от условий прогрева и несопоставимо.</p>'+table(
        ['Токены','K176, мс','K192, мс'],[[r['n'],*[f"{statistics.median(r['ms'][k]):.3f}" for k in ('176','192')]] for r in get('ops_interleave.json')['rows']])


def paired_replay(report):
    """Paired ratio of total energies, with the same resamples for both fields."""
    import random
    values = {}
    for r in report['rows']:
        key = (r['doc'],r['model'])
        if key in values:
            raise ValueError('duplicate replay key')
        values[key] = r
    groups = [('pilot',range(300000,300004)),('extra',range(300004,300017)),
              ('technical',range(300000,300017)),('prose',range(350000,350004))]
    for group,ids in groups:
        pairs = [(values[i,'k176'],values[i,'k192']) for i in ids]
        for a,b in pairs:
            if any(a[k]!=b[k] for k in ('source','n','norm2','token_sha')):
                raise ValueError('unpaired inputs')
        rng = random.Random(1919)
        indices = range(len(pairs))
        draws = [rng.choices(indices,k=len(pairs)) for _ in range(5000)]
        for field in ('routed','layer_output'):
            j = report['fields'].index(field)
            energy = [a['norm2'][j] for a,b in pairs]
            diffs = [a['err2'][j]-b['err2'][j] for a,b in pairs]
            def delta(sample):
                return math.fsum(diffs[i] for i in sample)/math.fsum(energy[i] for i in sample)
            dist = sorted(delta(draw) for draw in draws)
            means = [math.fsum(pair[k]['err2'][j] for pair in pairs)/math.fsum(energy) for k in (0,1)]
            yield dict(dataset=group,field=field,k176=means[0],k192=means[1],
                       delta=delta(indices),ci95_lo=dist[125],ci95_hi=dist[4874],
                       wins176=sum(x<0 for x in diffs),docs=len(pairs))


def replay_html(source):
    results = list(paired_replay(json.loads((source/'ops_residual.json').read_bytes())))
    labels = {'pilot':'Первые 4','extra':'Остальные 13','technical':'Все 17','prose':'Проза 4'}
    view = [[labels[r['dataset']], 'Сумма MoE' if r['field']=='routed' else 'Выход L00',
             f"{r['k176']:.6f}",f"{r['k192']:.6f}",f"{r['delta']:+.6f}",
             f"[{r['ci95_lo']:+.6f}, {r['ci95_hi']:+.6f}]",f"{r['wins176']}/{r['docs']}"] for r in results]
    return """<h3>Где меняется порядок банков?</h3>
    <p><strong>Порядок меняется при смене документов.</strong> На первых четырёх технических документах меньше ошибка K176. На остальных 13, на всех 17 и на прозе меньше ошибка K192. Внутри каждой группы переход от суммы MoE к выходу слоя с остаточной связью сохраняет порядок.</p>
    <p>Оба банка серии all обучались на восьми документах. При повторном проходе менялись только маршрутизируемые эксперты. Для каждой точки измерения NMSE — отношение сумм квадратов по документам группы. Отрицательная Δ означает преимущество K176. Интервалы парного bootstrap получены по документам, 5 000 повторов, seed 1919.</p>""" + table(
        ['Документы','Точка','K176','K192','Δ','95% для Δ','Побед K176'],view) + """<p>На всех 17 документах оба интервала включают ноль. У K176 меньше ошибка выхода на 11 из 17 документов, но большая суммарная квадратичная ошибка. На четырёх книгах оба интервала положительны. Этой выборки мало для вывода о жанре. Диагностика не меняет критерий выбора по геометрическому среднему NMSE суммы на L00, L03, L20 и L37 технического пилота.</p>"""


def prefix_section(rows,sections):
    root = ROOT/'sources/prefix4'
    def read(name):
        return json.loads((root/name).read_bytes())
    captures = {(r['layer'],r['split']):r for r in read('teacher_first.json')}
    for k,q in ((176,131),(192,80)):
        bank = read(f'bank_L03_K{k}_S2_R0_all_q4x{q}.json')
        cap = read(f'capped_L03_K{k}_S2_R0_all_q4x{q}.json')
        if any(r['sha256']!=captures[3,s]['sha256'] for s,r in bank['inputs'].items()):
            raise ValueError('L03 teacher mismatch')
        if cap['map_sha']!=bank['sha256'] or cap['dev_sha']!=captures[3,'dev']['sha256']:
            raise ValueError('L03 benchmark mismatch')
    sections['A'] += """<h3>Первые четыре слоя</h3>
    <p>Проверка пошагового учителя на двух документах по 256 токенов с официальной реализацией Transformers дала точное совпадение всех четырёх слоёв и mixer. При применении выходной головы к этому префиксу KL и разность NLL равны нулю на 510 целях. Это проверка реализации, качество полной сети по ней не оценивается.</p>
    <p>Для L01 и L03 записано по 32 768 назначений, повторный расчёт дал нулевую максимальную ошибку. В train активны 243 и 228 экспертов, 9 и 15 из 8 192 назначений dev пришлись на отсутствовавших в train. На L03 ни одна из 132 пар не прошла порог 0,90. Центры K80 покрывают 95,10% энергии. На остальных экспертах относительная L2 равна 0,9939 для S4 и 0,9934 для плотной карты.</p>"""
    values = {(r['scope'],r['method']):r['value'] for r in rows if r['run']=='prefix4/ops_propagation' and r['metric']=='NMSE выхода'}
    view = [[domain,k,*[f"{values['L03 '+domain,mode+'_'+k]:.6f}" for mode in ('only0','only3','both')]]
            for domain in ('техника','проза') for k in ('176','192')]
    sections['B'] = """<h3>Накопление ошибки до L03</h3>
    <p>Измерена NMSE выхода четвёртого слоя при замене только маршрутизируемых экспертов. Для каждого домена взяты четыре документа dev, PLE читается точно. На технических текстах при двух заменах меньше ошибка K176, на прозе — K192.</p>""" + table(
        ['Dev','K','Только L00','Только L03','L00 и L03'],view) + """<p>У самого MoE L03 на техническом пилоте NMSE составляет 0,019950 для K176, 0,021891 для K192. После отключения общих связей у K176 получается 0,019971. Контроль DP4 даёт 0,021160, DP6 — 0,006337. В этом слое сильнейший из двух контролей распределения битов опережает оба банка.</p>""" + sections['B']
    sections['C'] += '<p>На L03 ограничение до восьми вызовов повышает NMSE суммы K176 и K192 на 0,0000076 и 0,0000102, до семи — уже на 0,01182 и 0,01238. Время распакованного K176 при 1 024 токенах сократилось с 5,726 до 4,930 мс при переходе от полной агрегации к восьми вызовам.</p>'
    pilot,local = read('ple_pilot.json'),read('ple_local.json')
    docs = [r for r in pilot['docs'] if r['split']=='dev']
    if {r['doc'] for r in docs}!={r['doc'] for r in local['docs']}:
        raise ValueError('PLE split')
    view = []
    for method in ('exact','train_only','rank16_bf16','q1','q1_hot','q1_ridge','q2','q3','q4'):
        def mean(data,key):
            if method not in data[0]['metrics']:
                return '—'
            return f"{math.fsum(r['metrics'][method][key] for r in data)/len(data):.5f}"
        view.append([method,local['bytes'].get(method,pilot['bytes'].get(method)),mean(docs,'rel'),mean(docs,'value_rel'),
                     mean(local['docs'],'out'),mean(local['docs'],'unchanged')])
    sections['E'] = """<h3>PLE по всем 128 частям · L01</h3>
    <p>При чтении через safe_open возникла ошибка доступа Windows. Оператор заменил чтение на numpy.memmap по смещениям из заголовков. Эталон использует точные строки FP8 на CPU. Из 16 384 запросов dev только 1 802 попали в 25 164 уникальные строки train. Медиана времени CPU-выборки на документ dev — 5,79 мс.</p>
    <p>Показаны расчётные байты таблицы и средние по четырём документам относительные L2 для строк, проекции и выхода слоя. Последняя колонка — доля токенов с неизменным набором top8. Пропуски означают, что вариант в этом опыте не проверяли.</p>""" + table(
        ['Метод','Байт','Строка','Проекция','L01','Top8 целиком'],view) + """<p>В train_only промах заменяется нулём. Проекция ранга 16 использует базис строк train. При q1_hot сохранены точные строки train, при q1_ridge добавлена линейная поправка 128×128. Эти две доработки дают небольшой выигрыш относительно q1. Переход к q2 сильнее уменьшает ошибку, но требует ещё 2,38 ГиБ.</p>
    <h3>Проверка кэша префикса</h3>
    <p>После сбоя первой попытки завершился запуск PID 21624. Глубина 4, эксперты q2, прочие квантуемые матрицы q4. Зарегистрировано 1 225 071 768 байт на CUDA, отдельно 20 480 458 754 байта PLE на CPU. При сравнении 65 токенов за один проход с обработкой 32 + 32 + 1 максимальные относительные L2 состояний составили 0,07347 и 0,08629 на первых двух частях, на последнем токене 0,00839. Численное совпадение кэшированного и цельного проходов не достигнуто.</p>""" + sections['E']


def long_prefix(rows):
    root = ROOT/'sources/long4'
    dp = json.loads((root/'dp_check.json').read_bytes())
    checks = []
    for f in sorted(root.glob('packed_bank_*.json')):
        d = json.loads(f.read_bytes())
        bank = json.loads((ROOT/'sources/b7'/f.name.removeprefix('packed_')).read_bytes())
        layer = bank['args']['layer']
        control = dp[str(layer)]
        if not (d['bank_sha256']==bank['sha256'] and
                d['payload']==sum(bank['payload'].values()) and
                d['file_bytes']==bank['bytes'] and
                d['dev_sha256']==bank['inputs']['dev']['sha256']==control['dev_sha256'] and
                bank['inputs']['calibration']['sha256']==control['calibration_sha256']):
            raise ValueError('packed DP/B7 mismatch')
        bench = next(r for r in d['timings'] if r['tokens']==1024)
        checks.append([f'L{layer:02}',control['payload'],d['payload'],f"{control['packed_nmse']:.7f}",
                       f"{bench['nmse']:.7f}",f"{d['expanded_nmse']:.7f}",f"{bench['rel_l2']:.7f}"])
    stats = {(r['scope'],r['metric']):r['value'] for r in rows if r['run']=='long4/ops_cache4'}
    timings = []
    for n in (2048,8192):
        scope = f'depth=4 n={n}'
        timings.append([n,f"{stats[scope,'prefill_s']:.4f}",f"{stats[scope,'step_ms']:.3f}",
                        *[stats[scope,key] for key in ('Кэш CUDA','peak_allocated','peak_reserved','WDDM dedicated','physical_used')]])
    return """<h3>Кэш при 2K и 8K · четыре слоя</h3>
    <p>Первые четыре слоя выполнялись на GPU с экспертами q2, PLE q1 и остальными квантуемыми матрицами q4. Один документ прозы train, batch 1, блоки по 512 токенов. После прогрева взяты медианы трёх повторов с синхронизацией CUDA. Шаг усреднён по восьми готовым токенам продолжения. Выходная голова и генерация не запускались, поэтому TTFT неизвестно.</p>""" + table(
        ['Контекст','Prefill, с','Шаг, мс','Кэш CUDA, Б','Пик allocated','Пик reserved','WDDM процесса','Всё устройство'],timings
    ) + """<p>Память указана в байтах. Allocated и reserved — максимумы пиков PyTorch по повторам. Для выделенной памяти процесса WDDM и физической памяти всей карты показаны максимальные показания после продолжений. После 8K обработано ровно 8 200 позиций.</p>
    <h3>Сверка упакованных банков B7 и DP6</h3><p>Одинаковые файлы calibration и dev проверены по SHA256. На 1 024 токенах dev показана NMSE суммы экспертов относительно учителя. Последняя колонка сравнивает упакованный B7 с развёрнутой версией.</p>""" + table(
        ['Слой','DP6, Б','B7, Б','DP6','B7','B7 развёрнутый','L2 между B7'],checks
    ) + """<p>Отдельный проход четырёх слоёв с DP6 использовал точный PLE на CPU. При замене PLE на q1 с точными строками train и использовании экспертов q2 весь префикс занял 4 134 594 722 байта зарегистрированных тензоров CUDA, из них таблица PLE — 2 909 522 954 байта.</p>"""


def routes_html(modes):
    root=ROOT/'sources'
    base=root/'composition'
    def read(name):
        return json.loads((base/name).read_bytes())
    def csv_rows(name):
        with (base/name).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    four=csv_rows('four_layers.csv')
    if len(four)!=40:
        raise ValueError('four layer table')
    for r in four:
        items=modes[int(r['k']),{'naive':None,'union':0,'cap8':8,'cap7':7}[r['mode']]]
        if r['layer']!='four':
            items=[items[['L00','L03','L20','L37'].index(r['layer'])]]
        for key,value in [('nmse',math.prod(x['moe_nmse'] for x in items)**(1/len(items))),
                          ('ms',sum(x['full']['ms'] for x in items)/len(items)),
                          ('calls',sum(x['calls'] for x in items)/len(items))]:
            if not math.isclose(float(r[key]),value,abs_tol=1e-8):
                raise ValueError(('four layers',key,value,r[key]))
    csv_data=csv_rows('routes.csv')
    lookup={(r['bank'],int(r['layer'])):r for r in csv_data}
    if len(lookup)!=80 or len(csv_data)!=80:
        raise ValueError('routes coverage')
    hashes={r['layer']:r['sha256'] for r in json.loads((root/'L37/teacher_all.json').read_bytes()) if r['split']=='dev'}
    view=[]
    for job,bank,manifest in [(301,'K176_S2_R0_all_q4x131','fullbank/banks_all_K176_q4x131_0_40.json'),(302,'B7','b7all/banks_B7_0_40.json')]:
        maps=json.loads((root/manifest).read_bytes())
        rows=read('routes_'+bank+'.json')
        if [r['layer'] for r in rows]!=list(range(40)):
            raise ValueError('routes layer order')
        fields=['naive','union','live','cap8']
        for i,r in enumerate(rows):
            c=lookup[bank,i]
            if not (c['dev_sha']==r['dev_sha']==hashes[i] and c['map_sha']==r['map_sha']==maps[str(i)]['sha256']):
                raise ValueError('routes SHA')
            if sum(r['hist'])!=r['tokens'] or sum(j*v for j,v in enumerate(r['hist']))!=r['union']:
                raise ValueError('route histogram')
            if any(float(c[k])*r['tokens']!=r[k] for k in fields):
                raise ValueError('route counts')
        view.append([job,bank.split('_')[0],*[f"{sum(r[k] for r in rows)/sum(r['tokens'] for r in rows):.5f}" for k in fields]])
    last=read('capped_L37_B7.json')
    if last['dev_sha']!=rows[37]['dev_sha'] or last['map_sha']!=rows[37]['map_sha']:
        raise ValueError('B7 L37 capture')
    return '<h3>Сколько вызовов остаётся на маршрутах учителя</h3><p>На каждом из 40 слоёв взяты одни и те же 1 024 токена dev. Сначала объединены повторные обращения к одной компоненте, затем удалены нулевые суммы коэффициентов. Это подсчёт вызовов по сохранённым маршрутам. По нему нельзя определить скорость или качество генерации сети с лимитом.</p>'+table(
        ['№','Банк','Исходно','Уникальных','Ненулевых','Лимит 8'],view)+'<p>Для сверки использованы routes.csv и four_layers.csv из раздела composition. В опыте №289 отдельно измерены ошибка и время B7 на L37 в распакованном BF16.</p>'+table(
        ['B7 на L37','Вызовов','NMSE','мс'],[[r['cap'] or 'Объединение',f"{r['calls']:.4f}",f"{r['moe_nmse']:.8f}",f"{r['full']['ms']:.4f}"] for r in last['rows'] if r['cap'] in (0,8,7)])


def layer_comparison(sections, sources):
    base = ROOT/'sources'
    comparisons = []
    agg = {176:[],192:[]}
    caps = []
    modes = {}
    for layer,folder,teacher in sources:
        source = base/folder
        tag = f'L{layer:02}'
        captures = {r['split']:r for r in json.loads((base/teacher).read_bytes()) if r['layer']==layer}
        if set(captures)!={'train','calibration','dev'}:
            raise ValueError('incomplete pilot')
        for f in source.glob('bank_'+tag+'_*.json'):
            d = json.loads(f.read_bytes())
            if any(captures[k]['sha256']!=d['inputs'][k]['sha256'] for k in captures):
                raise ValueError('pilot mismatch '+str(f))
        ctrl = base/('b7' if layer==0 else folder)/('controls_'+tag+'_allocate_pilot_dev.jsonl')
        dp = next(r for r in map(json.loads,ctrl.read_bytes().splitlines()) if r['method']=='dp6') if ctrl.exists() else None
        if dp and dp['sha256']!=captures['dev']['sha256']:
            raise ValueError('DP6 input mismatch')
        for k,q in [(176,131),(192,80)]:
            suffix = f'{tag}_K{k}_S2_R0_all_q4x{q}.json'
            d = json.loads((source/('bank_'+suffix)).read_bytes())
            agg[k].append(d['trained']['moe_nmse'])
            if 3*d['bytes']>805502976:
                raise ValueError('budget exceeded')
            comparisons.append([tag,k,*[f"{d[m]['moe_nmse']:.6f}" for m in ('initial','trained','trained_no_sharing')],
                                f"{dp['moe_nmse']:.6f}" if dp else '—',f"{805502976/d['bytes']:.4f}×"])
            for prefix in ('capped_','packed_bank_'):
                if not (source/(prefix+suffix)).exists(): continue
                check = json.loads((source/(prefix+suffix)).read_bytes())
                if prefix=='capped_':
                    if check['map_sha']!=d['sha256'] or check['dev_sha']!=captures['dev']['sha256']:
                        raise ValueError('cap mismatch')
                    for r in check['rows']:
                        modes.setdefault((k,r['cap']),[]).append(r)
                        if layer in (20,37) and r['cap'] in (0,8,7):
                            caps.append([tag,k,r['cap'] or 'все',f"{r['calls']:.3f}",f"{r['moe_nmse']:.6f}",f"{r['full']['ms']:.3f}"])
                elif (check['bank_sha256']!=d['sha256'] or check['dev_sha256']!=captures['dev']['sha256']
                      or check['payload']!=sum(d['payload'].values()) or check['file_bytes']!=d['bytes']):
                    raise ValueError('packed mismatch')
    overview=[]
    for k in (176,192):
        base_ms=sum(r['full']['ms'] for r in modes[k,0])/4
        for cap,label in [(None,'По отдельности'),(0,'Объединение'),(8,'До 8'),(7,'До 7')]:
            runs=modes[k,cap]
            if len(runs)!=4:
                raise ValueError('four layers required')
            ms=sum(r['full']['ms'] for r in runs)/4
            calls=sum(r['calls'] for r in runs)/4
            error=math.prod(r['moe_nmse'] for r in runs)**.25
            overview.append([k,label,f'{calls:.4f}',f'{error:.8f}',f'{ms:.4f}',f'{100*(ms/base_ms-1):+.2f}%'])
    sections['C']='<h3>Средние по L00, L03, L20 и L37</h3><p>Для распакованных BF16 усреднены число вызовов на токен и медианы времени на 1 024 токена. Для NMSE взято геометрическое среднее. Изменение времени рассчитано относительно объединения без ограничения. Измерения относятся к вычислению слоя.</p>'+table(['K','Вычисление','Вызовов','NMSE','мс','Δ времени'],overview)+routes_html(modes)+sections['C']
    scores = [math.prod(agg[k])**(1/len(agg[k])) for k in (176,192)]
    decision=json.loads((base/'L37/ops_selection.json').read_bytes())
    if decision['winner']!=176 or scores[0]>=scores[1] or any(not math.isclose(s,decision['scores'][k]) for k,s in zip(('176','192'),scores)):
        raise ValueError('selection mismatch')
    sections['B'] = '<h3>Сопоставление банков на одинаковом пилоте 8/4/4</h3><p>В таблице NMSE суммы на dev. В столбце «Без общих» отключены межэкспертные связи уже обученного банка. Сжатие относительно исходных весов со шкалами учитывает файл целиком.</p>' + table(
        ['Слой','K','До','После','Без общих','DP6','Сжатие'],comparisons) + f'<p>Геометрическое среднее после подгонки по {len(sources)} слоям составляет {scores[0]:.6f} у K176 и {scores[1]:.6f} у K192. На L00, L03, L20 и L37 каждый слой имел одинаковый вес. Для первой сборки выбран K176 со 131 компонентой q4 и 45 компонентами q3. Все 120 записей учителя на 40 слоях по train, calibration и dev дали нулевую максимальную ошибку повтора.</p>' + sections['B']
    sections['C'] = '<h3>Порог ограничения числа вызовов</h3><p>Распакованный BF16, 1 024 токена dev. На L20 ограничение до восьми вызовов почти сохраняет точность, при семи ошибка суммы возрастает почти вдвое. На L37 у K176 восемь вызовов сохраняют NMSE 0,043536 с округлением до шестого знака, семь повышают её до 0,055702.</p>'+table(
        ['Слой','K','Лимит','Вызовы','NMSE','мс'],caps)+sections['C']


def m12_html():
    root=ROOT/'sources/domain'
    data=json.loads((root/'network_m12.json').read_bytes())
    raw=(root/'network_domain.json').read_bytes()
    ref=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=data['source_sha256'] or data['tokenizer']!=ref['tokenizer']:
        raise ValueError('m12 source')
    view=[]
    scores={}
    for name in ('m8','m12'):
        meta=data['domain_plans'][name]
        files=[]
        for label,field in [('plan','plan_sha256'),('calibration','metadata_sha256')]:
            content=(root/f'dp_{label}_{name}.json').read_bytes()
            if hashlib.sha256(content).hexdigest()!=meta[field]:
                raise ValueError('m12 plan hash')
            files.append(json.loads(content))
        plan,cal=files
        payload=sum(v['payload'] for v in cal.values())
        if len(plan)!=40 or set(plan)!=set(cal) or payload!=meta['payload'] or not 0<payload*3<=805502976*40:
            raise ValueError('m12 payload')
        for k,bits in plan.items():
            if bits!=cal[k]['bits'] or len(bits)!=256 or cal[k]['docs']!=meta['docs'] or len(meta['docs'])!=int(name[1:]):
                raise ValueError('m12 calibration')
        scores[name]=max(part['summary'][name]['ppl']/part['summary']['teacher']['ppl'] for part in (data,data['prose']))
        view.append([name,payload,f'{805502976*40/payload:.5f}×',*[f"{part['summary'][name]['ppl']:.5f}" for part in (data,data['prose'])],f'{scores[name]:.6f}'])
    winner=min(scores,key=scores.get)
    pairs=[]
    for title,a,b in [('Техника',data,ref),('Книги',data['prose'],ref['prose'])]:
        for x,y in zip(a['rows'],b['rows'],strict=True):
            if x['token_sha256']!=y['token_sha256'] or x['id']!=y['id'] or any(x['metrics'][m]!=y['metrics'][m] for m in ('teacher','m8','t8')):
                raise ValueError('m12 reference')
        docs=[dict(id=x['id'],token_sha256=x['token_sha256'],corpus=title,**x['metrics']['m12']) for x in a['rows']]
        pairs.append([title,paired_growth(a,docs,title,'m8'),paired_growth(a,docs,title),f"{a['summary']['m12']['kl']:.6f}"])
    return f"""<h3>Выбор смешанного контроля DP6</h3>
    <p>План m12 добавляет четыре технических документа к четырём техническим и четырём книгам m8. В №327 с точной PLE на dev 17+4 при сжатии экспертов как минимум втрое выбирается меньший из двух максимумов отношения PPL к учителю. При равенстве предпочтение у m8. Выбран <b>{winner}</b>. Это выбор по dev.</p>"""+table(
        ['План','Байты экспертов','Сжатие','PPL техники','PPL книг','Максимум'],view)+table(
        ['Dev','Рост PPL m12 к m8, 95%','Рост к учителю, 95%','KL учитель → m12'],pairs)


def floor_html():
    root=ROOT/'sources/domain'
    data=json.loads((root/'network_m8q2.json').read_bytes())
    raw=(root/'network_domain.json').read_bytes()
    ref=json.loads(raw)
    meta=data['domain_plans']['m8q2']
    if hashlib.sha256(raw).hexdigest()!=data['source_sha256'] or data['domain_plans']['m8']!=ref['domain_plans']['m8'] or meta['docs']!=ref['domain_plans']['m8']['docs']:
        raise ValueError('m8 comparison source')
    files=[]
    for label,field in [('plan','plan_sha256'),('calibration','metadata_sha256')]:
        raw=(root/f'dp_{label}_m8q2.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=meta[field]:
            raise ValueError('floor plan hash')
        files.append(json.loads(raw))
    plan,cal=files
    if len(plan)!=40 or set(plan)!=set(cal) or sum(x['payload'] for x in cal.values())!=meta['payload']:
        raise ValueError('floor plan payload')
    for i,bits in plan.items():
        if len(bits)!=256 or min(bits)<2 or cal[i]['bits']!=bits:
            raise ValueError('floor precision')
    view=[]
    for title,a,b in [('Техника',data,ref),('Проза',data['prose'],ref['prose'])]:
        for x,y in zip(a['rows'],b['rows'],strict=True):
            if x['token_sha256']!=y['token_sha256'] or x['id']!=y['id'] or any(x['metrics'][m]!=y['metrics'][m] for m in ('teacher','m8')):
                raise ValueError('floor reference')
        docs=[dict(id=x['id'],token_sha256=x['token_sha256'],corpus=title,**x['metrics']['m8q2']) for x in a['rows']]
        view.append([title,*[f"{a['summary'][m]['ppl']:.5f}" for m in ('m8','m8q2')],
                     paired_growth(a,docs,title,'m8'),f"{a['summary']['m8q2']['kl']:.5f}"])
    return f"""<h3>Минимум два бита для каждого эксперта</h3><p>На тех же восьми документах калибровки m8q2 сохраняет все 10 240 экспертов и занимает {meta['payload']:,} байт. При перераспределении битов PPL выросла на обеих выборках dev. Метрики m8 взяты из исходного сравнения, результаты повторного прохода учителя совпали по каждому документу.</p>"""+table(
        ['Выборка','PPL m8','PPL m8q2','Изменение, 95%','KL от учителя к m8q2'],view)


def domain_html():
    root=ROOT/'sources'
    folder=root/'domain'
    data=json.loads((folder/'network_domain.json').read_bytes())
    original=json.loads((root/'b7all/network_dp176.json').read_bytes())
    view=[]
    for name,meta in data['domain_plans'].items():
        docs=list(range(200000,200004 if name!='t8' else 200008))
        if name=='m8':
            docs.extend(range(250000,250004))
        if list(map(int,meta['docs']))!=docs:
            raise ValueError('domain calibration')
        files=[]
        for kind,field in [('plan','plan_sha256'),('calibration','metadata_sha256')]:
            path=root/'b7all'/f'dp_{kind}.json' if name=='t4' else folder/f'dp_{kind}_{name}.json'
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=meta[field]:
                raise ValueError('domain file hash')
            files.append(json.loads(raw))
        plan,cal=files
        if sum(x['payload'] for x in cal.values())!=meta['payload'] or 3*meta['payload']>40*805502976:
            raise ValueError('domain budget')
        if not all(len(plan[str(i)])==256 and plan[str(i)]==cal[str(i)]['bits'] for i in range(40)):
            raise ValueError('domain bits')
        row=[name,meta['payload'],sum(x.count(0) for x in plan.values())]
        for group,ref in [(data,original),(data['prose'],original['prose'])]:
            for x,y in zip(group['rows'],ref['rows'],strict=True):
                if x['token_sha256']!=y['token_sha256'] or x['metrics']['teacher']!=y['metrics']['teacher']:
                    raise ValueError('domain reference')
            stats=group['summary'][name]
            row.extend([f"{stats['ppl']:.5f}",f"{100*(stats['ppl']/group['summary']['teacher']['ppl']-1):+.2f}%",f"{stats['kl']:.5f}"])
        view.append(row)
    pairs=[]
    for a,b in [('t4','t8'),('t4','m8'),('t8','m8')]:
        row=[a+' → '+b]
        for group in (data,data['prose']):
            docs=[dict(id=r['id'],corpus='dev',token_sha256=r['token_sha256'],**r['metrics'][b]) for r in group['rows']]
            kl=math.fsum(x['direct_kl_sum'][a+'_to_'+b] for x in group['rows'])/group['summary'][a]['targets']
            row.extend([paired_growth(group,docs,'dev',a),f'{kl:.5f}'])
        pairs.append(row)
    return '<h2>DP6 и состав калибровки</h2><p>t4 использует первые четыре технических документа, t8 добавляет ещё четыре технических, m8 добавляет четыре книги к t4. Все документы калибровки по 256 токенов. В каждом варианте заменены 40 слоёв, строки PLE точные на CPU. Нулевые эксперты посчитаны по всем слоям из 10 240 возможных.</p>'+table(
        ['План','Тензоры, Б','Нулевых','PPL техники','К учителю','KL техники','PPL прозы','К учителю','KL прозы'],view)+'''<p>На равном объёме калибровки m8 снижает PPL относительно t8 на книгах и повышает на технике. Оба роста m8 относительно учителя превышают 3%. В таблице приведены парные изменения PPL с интервалами 95% и прямой KL от первого варианта ко второму на тех же 17 технических документах и четырёх книгах.</p>'''+table(
        ['Сравнение','Δ техники','KL техники','Δ прозы','KL прозы'],pairs)


def outside_html(data):
    def read(name):
        with (ROOT/'sources/domain'/name).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    domains=read('domains.csv')
    view=[]
    for r in read('outside.csv'):
        key=r['group']
        if r['split']=='calibration':
            rows=[x for x in domains if x['group']==key]
            if sorted(int(x['layer']) for x in rows)!=list(range(40)):
                raise ValueError('domain layer coverage')
            ratio=1-sum(float(x['energy_kept'])/float(x['energy']) for x in rows)/40
            if not math.isclose(ratio,float(r['energy_share']),abs_tol=1e-9):
                raise ValueError('domain energy')
            count=sum(int(x['assignments'])-int(x['kept']) for x in rows)
            total=sum(int(x['assignments']) for x in rows)
            energy,mass=f'{100*ratio:.3f}%','—'
        else:
            rows=[x for x in data['routes'] if x['model']==r['model'] and x['group']==key]
            if sorted(x['layer'] for x in rows)!=list(range(40)):
                raise ValueError('route layer coverage')
            ratio=sum(x['excluded_mass']/x['mass'] for x in rows)/40
            if not math.isclose(ratio,float(r['p_share']),abs_tol=1e-9):
                raise ValueError('domain probability')
            count=sum(x['excluded'] for x in rows)
            total=sum(x['routes'] for x in rows)
            energy,mass='—',f'{100*ratio:.3f}%'
        if count!=int(r['outside']) or total!=int(r['total']):
            raise ValueError('outside count')
        view.append([r['split'],key,r['model'],f'{100*count/total:.3f}%',energy,mass])
    for r in read('paired_ablate.csv'):
        group=data if r['group']=='tech' else data['prose']
        c=group['contrasts'][r['pair']]
        before,after=r['pair'].split('_to_')
        docs=[dict(id=x['id'],token_sha256=x['token_sha256'],corpus='dev',**x['metrics'][after]) for x in group['rows']]
        samples=paired_growth(group,docs,'dev',before,raw=True)
        if not math.isclose(c['ci95']['growth_pct'][0],samples[125],abs_tol=1e-8):
            raise ValueError('protocol quantile')
        values=[c['point']['growth_pct'],samples[124],samples[4874],c['kl']]
        for name,v in zip(('ppl_pct','ppl_pct_lo','ppl_pct_hi','direct_kl'),values):
            if not math.isclose(float(r[name]),v,abs_tol=1e-8):
                raise ValueError('ablation pair '+name)
    return '<h3>Назначения вне центров K176</h3><p>Средние доли по 40 слоям. На calibration энергия взвешена по p²‖y‖². На dev масса равна сумме p вне центров, делённой на сумму всех p. Эти доли описывают маршруты и сами по себе не измеряют потерю сигнала. t4extra обозначает следующие четыре технических документа. bank40 использует собственные маршруты. В таблице абляций выше направление изменения всегда от полного банка к маске. В отчёте использованы индексы 125 и 4 874 по протоколу, в paired_ablate.csv — 124 и 4 874 из 5 000 повторов, отсчёт с нуля.</p>'+table(['Выборка','Группа','Маршруты','Назначения','Энергия p²‖y‖²','Масса p'],view)


def ablate_html():
    root=ROOT/'sources/network'
    data=json.loads((root/'network_ablate.json').read_bytes())
    ref=json.loads((root/'network_full176.json').read_bytes())
    if data['sha256']!=ref['sha256']:
        raise ValueError('ablation bank hashes')
    view=[]
    for label,group,base in [('Техника',data,ref),('Проза',data['prose'],ref['prose'])]:
        for a,b in zip(group['rows'],base['rows'],strict=True):
            if any(a[k]!=b[k] for k in ('id','token_sha256','domain')) or any(
                    a['metrics'][k]!=b['metrics'][k] for k in ('teacher','bank40')):
                raise ValueError('ablation reference')
        for key,title in [('bank40','Все связи'),('drop_noncenters','Без нецентровых экспертов'),('diagonal','Диагональ')]:
            r=group['summary'][key]
            change=direct='—'
            if key!='bank40':
                pair='bank40_to_'+key
                docs=[dict(id=x['id'],token_sha256=x['token_sha256'],corpus=label,**x['metrics'][key]) for x in group['rows']]
                change=paired_growth(group,docs,label,'bank40')
                direct=f"{group['contrasts'][pair]['kl']:.6f}"
            view.append([label,title,f"{r['ppl']:.5f}",change,f"{r['kl']:.6f}",direct])
    omitted=json.loads((root/'omitted_K176_S2_R0_all_q4x131.json').read_bytes())
    captures={r['layer']:r['sha256'] for r in json.loads((root.parent/'L37/teacher_all.json').read_bytes()) if r['split']=='dev'}
    if [r['layer'] for r in omitted]!=list(range(40)):
        raise ValueError('omitted coverage')
    for i,r in enumerate(omitted):
        if r['dev']!=captures[i] or r['bank']!=ref['sha256'][ref['configs']['bank40'][str(i)]]:
            raise ValueError('omitted SHA')
    def total(k):
        return math.fsum(x[k] for r in omitted for x in r['docs'].values())
    local=total('excluded_energy')/total('energy')
    groups=[]
    for title,part in [('Первые 4',data['rows'][:4]),('Остальные 13',data['rows'][4:])]:
        diff=math.fsum(r['metrics']['drop_noncenters']['nll']-r['metrics']['bank40']['nll'] for r in part)
        groups.append([title,f'{100*math.expm1(diff/(255*len(part))):+.3f}%'])
    extra=f'''<p>В локальной проверке №304 на четырёх документах вне центров оказалось {int(total('excluded'))} из {int(total('slots'))} назначений, или {100*total('excluded_mass')/total('mass'):.3f}% массы маршрутов. При точных выходах центров обнуление даёт NMSE {local:.6f} по отношению сумм энергий. В сети меняются и входы следующих слоёв. Ниже показано изменение PPL при обнулении относительно полного K176 на технических документах.</p>'''+table(['Группа','Обнуление к K176'],groups)
    return '<h2>Вклад связей K176 на всех 40 слоях</h2><p>В одном прогоне с точной PLE сравнили исходный банк, обнуление вкладов экспертов вне набора центров и диагональную карту с сохранёнными коэффициентами усиления. Обучение не повторяли. Все четыре парных интервала изменения PPL включают ноль. Прямое сравнение распределений с K176 показывает, что маски меняют предсказания.</p>'+table(
        ['Dev','Вариант','PPL','Δ к K176, 95%','KL от учителя','KL от K176'],view)+extra+outside_html(data)


def ple_only_html():
    root=ROOT/'sources/network'
    data=json.loads((root/'network_ple.json').read_bytes())
    ref=json.loads((root/'network_full176.json').read_bytes())
    if data['configs']!={f'ple_q{b}':{'1':{'ple':b}} for b in (1,2)} or data['tokenizer']!=ref['tokenizer']:
        raise ValueError('PLE-only model')
    groups=[data,data['prose']]
    for group,base in zip(groups,[ref,ref['prose']]):
        def anchor(part):
            return [(r['id'],r['domain'],r['token_sha256'],r['metrics']['teacher']) for r in part['rows']]
        if anchor(group)!=anchor(base):
            raise ValueError('PLE-only documents')
    rows=[]
    for key,title in [('teacher','Точная'),('ple_q1','q1'),('ple_q2','q2')]:
        row=[title,data['sql'][key]['correct']]
        for group in groups:
            summary=group['summary'][key]
            docs=[dict(id=r['id'],corpus='dev',token_sha256=r['token_sha256'],**r['metrics'][key]) for r in group['rows']]
            delta=paired_growth(group,docs,'dev') if key!='teacher' else '—'
            row.extend([f"{summary['ppl']:.5f}",delta,f"{summary['kl']:.5f}"])
        rows.append(row)
    return '<h2>Что меняет одна только квантизация PLE</h2><p>В исходной сети заменяли только значения строк PLE на L01. Полная таблица оставалась на CPU, запрошенные строки кодировались и декодировались при чтении. Этот опыт измеряет влияние точности строк на качество. Для физического размещения таблицы в памяти GPU нужны отдельные измерения. Показаны 17 технических документов и 4 книги dev, рост PPL к учителю с парными интервалами 95% и KL от учителя.</p>'+table(
        ['PLE','SQL из 24','PPL техники','Рост на технике','KL техники','PPL прозы','Рост на прозе','KL прозы'],rows)


def depth_html():
    from itertools import product
    root=ROOT/'sources'
    data=json.loads((root/'network/network_depth176.json').read_bytes())
    full=json.loads((root/'network/network_full176.json').read_bytes())
    manifest=json.loads((root/'fullbank/banks_all_K176_q4x131_0_40.json').read_bytes())
    if data['sha256']!={x['path']:x['sha256'] for x in manifest.values()}:
        raise ValueError('depth hashes')
    domains=[data,data['prose']]
    for group,ref in zip(domains,[full,full['prose']]):
        def matched(part):
            return [(r['id'],r['token_sha256'],r['metrics']['teacher'],r['metrics']['bank40'])
                    for r in part['rows'][:4]]
        if len(group['rows'])!=4 or matched(group)!=matched(ref):
            raise ValueError('depth anchor')
    rows=[]
    for n in (0,1,5,10,20,40):
        key='bank'+str(n) if n else 'teacher'
        if data['configs'].get(key,{})!={str(i):manifest[str(i)]['path'] for i in range(n)}:
            raise ValueError('depth prefix')
        row=[n]
        for group in domains:
            stats=group['summary'][key]
            change=100*(stats['ppl']/group['summary']['teacher']['ppl']-1)
            deltas=[r['metrics'][key]['nll']-r['metrics']['teacher']['nll'] for r in group['rows']]
            samples=sorted(100*math.expm1(sum(v)/1020) for v in product(deltas,repeat=4))
            ci=f' [{samples[6]:+.2f}, {samples[249]:+.2f}]' if n else ''
            row.extend([f"{stats['ppl']:.4f}",f"{change:+.2f}%"+ci,f"{stats['kl']:.5f}"])
        rows.append(row)
    return '<h2>Как меняется качество при замене первых слоёв K176</h2><p>В каждом проходе работают все 40 слоёв с точной PLE. Меняется число замен начиная с L00. На домен приходится четыре документа dev по 255 целей. Метрики учителя и полной замены на этих документах совпали с основным прогоном. На прозе PPL растёт на каждом шаге. На технических текстах первые пять замен дают небольшое снижение, после десяти PPL превышает уровень учителя. Четыре технических документа участвовали в выборе банка. Для парных интервалов 95% перебраны все 4⁴ выборки документов с возвращением без стратификации, границы взяты по индексам 6 и 249 от нуля.</p>'+table(
        ['Заменено','PPL техники','К учителю','KL техники','PPL прозы','К учителю','KL прозы'],rows)


def late_audit():
    root=ROOT/'sources/L37'
    def read(name):
        return json.loads((root/(name+'.json')).read_bytes())
    hashes={r['split']:r['sha256'] for r in read('teacher_all') if r['layer']==37}
    routes=read('router_L37_pilot2')
    if hashes!={r['split']:r['sha256'] for r in read('audit_L37')['splits']} or hashes!={k:r['sha256'] for k,r in routes.items()}:
        raise ValueError('L37 input hashes')
    if any(r['cuda_by_doc']['mismatch'] or r['cuda_by_doc']['probability_rel'] for r in routes.values()):
        raise ValueError('L37 document routing')
    audit=read('audit_bank_L37_K176_S2_R0_all_q4x131')
    if audit['sha256']!=read('bank_L37_K176_S2_R0_all_q4x131')['sha256']:
        raise ValueError('L37 bank hash')
    checks=[]
    for split in ('train','calibration','dev'):
        r=routes[split]
        if r['cpu']['mismatch']!=r['cpu']['exact_cutoff_ties'] or r['cpu']['strict_inversions']:
            raise ValueError('L37 CPU tie classification')
        checks.append([split,r['cuda']['tokens'],r['cpu']['mismatch'],r['cuda']['mismatch'],
                       r['cuda']['strict_inversions'],r['cuda_full_acc']['mismatch'],
                       f"{r['cuda_full_acc']['probability_rel']:.7f}"])
    pair=read('geometry_L37')['pairs']['functional']
    proj=read('projection_L37')['80']
    return f"""<h3>Поздний слой L37</h3><p>Порог 0,90 прошли {pair['0.9'][0]} из {pair['n']} пар. При K80 покрытие энергии составляет {100*proj['coverage']:.2f}%. На исключённых экспертах RelL2 равна {proj['all']['S4']:.5f} для четырёх компонент и {proj['all']['dense']:.5f} для плотной проекции при 1 у обнуления.</p>
    <p>При повторе по документам на CUDA совпали top8 и вероятности на всех {sum(r['cuda_by_doc']['slots'] for r in routes.values())} назначениях. В таблице указано число токенов с изменением состава top8 при объединении документов. На CPU все расхождения связаны с равенствами на границе. В CUDA отключение <code>allow_bf16_reduced_precision_reduction</code> устранило расхождения top8 на calibration и dev. В train при этом сохраняется небольшая ошибка вероятностей.</p>""" + table(
        ['Выборка','Токены','CPU','CUDA','Из них строгих инверсий','CUDA без сокращения','RelL2 вероятностей без сокращения'],checks)+f"""<p>Независимая проверка банка K176 на CPU дала NMSE суммы {audit['moe_nmse']:.8f}, абсолютное расхождение с GPU {audit['moe_nmse_abs_delta']:.2g}.</p>"""


def early_network_html():
    root=ROOT/'sources'
    d=json.loads((root/'network/network_compare.json').read_bytes())
    ref=json.loads((root/'refit/network_prefix176.json').read_bytes())
    if d['energy_sha256']!=hashlib.sha256((root/'network/energy.json').read_bytes()).hexdigest():
        raise ValueError('early network calibration')
    for path,sha in d['sha256'].items():
        source,=root.glob('*/bank_'+Path(path).stem+'.json')
        if json.loads(source.read_bytes())['sha256']!=sha:
            raise ValueError('early bank SHA')
    for a,b in ((d,ref),(d['prose'],ref['prose'])):
        def identity(part):
            return [(r['id'],r['token_sha256'],r['metrics']['teacher']) for r in part['rows']]
        if len(a['rows'])!=4 or identity(a)!=identity(b):
            raise ValueError('early network teacher')
    rows=[]
    for key,title in [('teacher','Учитель'),('B2_first','K32 с остатком ранга 8'),
                      ('B3_first','K192'),('Q_first','q2/q3'),('B3_both','K192'),('Q_both','q2/q3')]:
        cfg=d['configs'].get(key,{})
        for v in cfg.values():
            if isinstance(v,dict):
                if v!={'bits':2,'upgrade':138}:
                    raise ValueError('early control')
            elif v not in d['sha256']:
                raise ValueError('early bank')
        rows.append([title,', '.join(f'L{int(k):02}' for k in cfg) or '—',
                     *[f"{p['summary'][key][field]:.5f}" for p in (d,d['prose']) for field in ('ppl','kl')]])
    return '<h2>Ранний пилот с одной и двумя заменами</h2><p>По четыре документа dev на домен. Все остальные слои исходные. В контроле q2/q3 у 138 экспертов на слой повышена разрядность. При замене L00 и L20 банк K192 даёт меньшую PPL на технике и большую на прозе относительно q2/q3.</p>'+table(
        ['Вариант','Слои','PPL техники','KL техники','PPL прозы','KL прозы'],rows)


def refit_html():
    from itertools import product
    base=ROOT/'sources/refit'
    def read(name):
        return json.loads((base/(name+'.json')).read_bytes())
    local=read('refit_176')
    net=read('network_prefix176')
    manifest=json.loads((ROOT/'sources/fullbank/banks_all_K176_q4x131_0_40.json').read_bytes())
    changed={x['split']:x['sha256'] for x in read('teacher_changed176')}
    original=manifest['20']['sha256']
    if original!=local['sha']['initial'] or changed['dev']!=local['dev'] or [str(r['id']) for r in net['rows']]!=local['docs']:
        raise ValueError('refit capture')
    paths={k:manifest[k]['path'] for k in ('0','3','20')}
    configs={'first_two':{k:paths[k] for k in ('0','3')},'first_three':paths}
    for k,path in paths.items():
        if net['sha256'][path]!=manifest[k]['sha256']:
            raise ValueError('prefix bank')
    for variant in ('extra','refit'):
        b=read('bank_L20_K176_S2_R0_'+variant+'_q4x131')
        if b['prior_sha256']!=original or b['sha256']!=local['sha'][variant] or b['args']['steps']!=64:
            raise ValueError('refit prior')
        if (b['inputs']['train']['sha256']==changed['train'])!=(variant=='refit'):
            raise ValueError('refit train')
        path=net['configs'][variant]['20']
        configs[variant]={**paths,'20':path}
        if net['sha256'][path]!=b['sha256']:
            raise ValueError('refit bank')
    if configs!=net['configs']:
        raise ValueError('refit layers')
    def ratio(key,ids):
        docs=local[key]['docs']
        return sum(docs[i][2] for i in ids)/sum(docs[i][3] for i in ids)
    ci=[]
    for other in ('extra','initial'):
        values=sorted(ratio('refit',ids)-ratio(other,ids) for ids in product('0123',repeat=4))
        ci.append(f'[{values[6]:+.7f}, {values[249]:+.7f}]')
    rows=[]
    for key,title,metric in [('teacher','Учитель',None),('first_two','L00 и L03',None),('first_three','Также L20, исходный банк','initial'),('extra','L20, ещё 64 шага на исходных входах','extra'),('refit','L20, 64 шага на изменённых входах','refit')]:
        rows.append([title,f"{local[metric]['moe_nmse']:.7f}" if metric else '—',
                     *[f"{domain['summary'][key][field]:.5f}" for domain in (net,net['prose']) for field in ('ppl','kl')]])
    comparisons=[]
    for domain,title in [(net,'Техника'),(net['prose'],'Проза')]:
        docs=[dict(id=r['id'],corpus=title,token_sha256=r['token_sha256'],**r['metrics']['refit']) for r in domain['rows']]
        comparisons.append([title,*[paired_growth(domain,docs,title,key) for key in ('extra','first_three')]])
    return '<h2>Повторная подгонка L20 после замены L00 и L03</h2><p>В сети из 40 слоёв заменяли только указанные банки K176. В каждом домене по четыре документа dev и 1 020 целей. Локальная NMSE суммы рассчитана на технических входах после двух замен.</p>'+table(
        ['Замены','NMSE L20','PPL техники','KL техники','PPL прозы','KL прозы'],rows)+f"""<p>Подгонка под изменённые входы уменьшила локальную ошибку относительно дополнительных шагов на исходных входах. Исходный банк L20 дал ещё меньшую ошибку. Парные интервалы 95% для разности NMSE с этими двумя вариантами составили {ci[0]} и {ci[1]} соответственно. Перебраны все 4⁴ выборки документов с возвращением, границы по обратной эмпирической функции распределения взяты под индексами 6 и 249 от нуля. После подгонки PPL в обоих доменах выше, чем при исходном L20 и при дополнительных шагах.</p><p>Рост PPL после подгонки и парные интервалы 95% по доменам (5 000 повторов, seed 1919). Все четыре интервала включают ноль. Для основной сборки сохранён исходный банк.</p>"""+table(['Домен','К дополнительным шагам','К исходному банку L20'],comparisons)


def mixed_pilot_html():
    import statistics
    root=ROOT/'sources/pilotm8'
    with (root/'cross.csv').open() as file:
        *layers,pool=csv.DictReader(file)
    if {int(r['layer']) for r in layers}!=set(range(40)) or pool['layer']!='pooled':
        raise ValueError('cross coverage')
    for r in [*layers,pool]:
        direct,cross,full,drop,delta=(float(r[k]) for k in ('direct','cross','full','drop','delta'))
        if max(abs(full-drop-delta),abs(direct+cross-delta))>1e-12:
            raise ValueError('cross decomposition')
    wins=sum(float(r['delta'])<0 for r in layers)
    with (root/'mixed.csv').open() as file:
        rows=list(csv.DictReader(file))
    results=[]
    for key,label in [('technical','Техника'),('books','Книги')]:
        group=[r for r in rows if r['domain']==key]
        *parts,summary=group
        if {int(r['layer']) for r in parts}!={0,3,20,37} or min(float(r['ratio']) for r in parts)<3:
            raise ValueError('pilot coverage')
        scores=[]
        for field in ('raw','diagonal','shared'):
            score=statistics.geometric_mean(float(r[field]) for r in parts)
            if not math.isclose(score,float(summary[field]),rel_tol=1e-10):
                raise ValueError('pilot geometric mean')
            scores.append(f'{score:.8f}')
        results.append([label,*scores])
    return f"""<h3>Вклад экспертов вне центров K176</h3>
    <p>№321 на сохранённых входах учителя. При добавлении вкладов вне центров суммарная NMSE по 40 слоям изменилась с {float(pool['drop']):.8f} до {float(pool['full']):.8f}. Прямое изменение {float(pool['direct']):.5g}, перекрёстный член с ошибкой центров {float(pool['cross']):.5g}. Ошибка уменьшилась на {wins} слоях из 40. В парном сетевом сравнении №305 убедительного выигрыша по PPL нет.</p>
    <h3>B7 на смешанной калибровке m8</h3>
    <p>№323, геометрическое среднее NMSE суммы MoE на L00, L03, L20, L37. В каждом слое сжатие превышает 3×. На книгах общая карта уступает диагональной подгонке на 0,00000464. Предварительный критерий улучшения относительно обоих контролей в каждом домене не выполнен. Проверку на 40 слоях не проводили.</p>"""+table(['Домен','DP6','Диагональ','Общая карта'],results)


def adaptation_html():
    root=ROOT/'sources/adapt'
    data=json.loads((root/'verified_d.json').read_bytes())
    if data['fit']!={'static':[0,512,268154608],'dynamic':[0,26112,268257008],'lora':[16,26112,268257008]}:
        raise ValueError('adapter selection')
    results=[]
    for key,name in [('native','Учитель, полная голова'),('teacher','Учитель, повтор'),('reference','K176 L39, прямой'),('fixed','K176 L39, повтор'),('static','Статические связи'),('dynamic','Динамические связи r10'),('lora','LoRA down r10')]:
        fit=data['fit'].get(key,['—',0,805502976 if key in ('native','teacher') else 268152560])
        results.append([name,*fit,*[f"{data[g]['scores'][key][1]:.6f}" for g in ('train','calibration','dev')],data['dev']['scores'][key][0]])
    local=[]
    with (root/'refine.csv').open() as file:
        for row in csv.DictReader(file):
            if row['mode']!='refine':
                continue
            check=data['refine'][row['seed']]
            values=[float(row[k]) for k in ('expert_L2','moe_L2','delta_lo','delta_hi')]
            if values!=check['relative_l2']+check['ci95'] or not values[2]<=0<=values[3]:
                raise ValueError('refine mismatch')
            local.append([row['seed'],*[f'{v:.6f}' for v in values],row['fit_s'][:5]])
    if len(local)!=3:
        raise ValueError('refine seeds')
    return """<h3>Адаптация SQL только на позиции ответа L39</h3>
    <p>В №317 слои 0–38 оставлены у учителя. Заменён только MoE последнего слоя в позиции ответа. По 24 задачи на 24, 11 и 20 непересекающихся базах train, calibration и dev. Seed 1901. В этом опыте test был закрыт и исключён из adapters.sql.build. PID запуска 7808, PID Python 5192.</p>
    <p>Исходный учитель использует полную голову. При повторе по сохранённым выходам четыре варианта оцениваются проекцией FP32. Максимальное изменение логита на dev у учителя равно 0,06825, у K176 между прямым расчётом и повтором по кэшу — 0,02551. База сравнения адаптеров — повтор K176. Байты включают только экспертов L39 и отдельную настройку.</p>"""+table(
        ['Вариант','Шаг','Обучаемые','Байты','NLL train','NLL cal','NLL dev','Верно из 24'],results)+"""
    <p>Калибровка выбрала шаг 0 для обоих способов обучения связей и шаг 16 для LoRA. При равном размере динамической настройки и LoRA (104 448 Б) LoRA исправила один ответ, но NLL выросла на 0,011185. Парный 95% интервал изменения точности по 20 базам равен [0, +13,64] п.п. при оценке +4,17 п.п. Интервал изменения NLL по 10 000 перевыборкам равен [−0,042326, +0,070294]. Выигрыш на новых базах и при замене всех слоёв не установлен.</p>
    <h3>Полная подгонка банка L00</h3>
    <p>№311, PID запуска 30756. В K64 S2 R0 обучались 201 327 104 параметра, 160 шагов по 64 токена. Банк занимает 402 659 328 Б. Относительная L2 отдельного эксперта выросла с 0,592622, а у суммы MoE немного снизилась с 0,349220. Интервалы изменения суммы по всем 4⁴ перевыборкам документов включают ноль.</p>"""+table(
        ['Seed','Эксперт','Сумма','Нижняя Δ','Верхняя Δ','Секунды'],local)


def paired_growth(part, records, corpus, baseline="teacher", *, raw=False):
    import random
    ref = {r['id']: r for r in part['rows']}
    docs = [r for r in records if r['corpus']==corpus]
    if len(ref)!=len(docs) or set(ref)!={r['id'] for r in docs}:
        raise ValueError('paired GPU documents')
    strata={}
    for row in sorted(docs,key=lambda r:r['id']):
        other=ref[row['id']]
        target=other['metrics'][baseline]
        if row['targets']!=255 or target['targets']!=255 or row['token_sha256']!=other['token_sha256']:
            raise ValueError('paired GPU targets')
        strata.setdefault(other['domain'],[]).append(row['nll']-target['nll'])
    rng=random.Random(1919)
    groups=[strata[k] for k in sorted(strata)]
    def growth(deltas):
        return 100*math.expm1(math.fsum(deltas)/(255*len(docs)))
    point=growth(x for g in groups for x in g)
    samples=sorted(growth(rng.choice(g) for g in groups for _ in g) for _ in range(5000))
    if raw:
        return samples
    return f"{point:+.2f}% [{samples[125]:+.2f}, {samples[4874]:+.2f}]"


def ple_pair(teacher, exact, packed):
    def options(records, bits):
        args=dict(ordered_bank=False, compact_ple=False)
        args.update(records[0]['args'])
        if args.pop('ple')!=bits or args['dense']!=4:
            raise ValueError('PLE comparison precision')
        args.pop('tag')
        return args
    if options(exact,0)!=options(packed,1):
        raise ValueError('PLE comparison settings')
    domains={r['id']:r['domain'] for part in (teacher,teacher['prose']) for r in part['rows']}
    result=[]
    for corpus in ('pilot','prose'):
        ref=[dict(id=r['id'],domain=domains[r['id']],token_sha256=r['token_sha256'],
                  metrics={'cpu':r}) for r in exact if r['event']=='dev' and r['corpus']==corpus]
        result.append(paired_growth({'rows':ref},[r for r in packed if r['event']=='dev'],corpus,'cpu'))
    return result


def gpu_html(rows):
    paired_ple=[]
    packed_runs={}
    growth=[]
    quality,perf,residency,stability=[],[],[],[]
    root=ROOT/'sources'
    teacher=json.loads((root/'network/network_full176.json').read_bytes())
    banks=json.loads((root/'fullbank/banks_all_K176_q4x131_0_40.json').read_bytes())
    expected={r['id']:r['token_sha256'] for part in [teacher,teacher['prose']] for r in part['rows']}
    cap_table=''
    dense_table=''
    if any(r['run']=='gpu/network_dense176' for r in rows):
        dense=json.loads((root/'gpu/network_dense176.json').read_bytes())
        for filename in ('network/network_full176.json','b7all/network_dp176.json'):
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=dense['sources'][Path(filename).name]:
                raise ValueError('dense reference')
        if sorted(dense['sha256'].values())!=sorted(x['sha256'] for x in banks.values()):
            raise ValueError('dense bank hashes')
        comparisons=[]
        for corpus,title,part,ref in [('pilot','Техника',dense,teacher),('prose','Книги',dense['prose'],teacher['prose'])]:
            if [(x['id'],x['domain'],x['token_sha256'],tuple(x['metrics']['bank40'][k] for k in ('targets','correct','nll'))) for x in part['rows']]!=[(x['id'],x['domain'],x['token_sha256'],tuple(x['metrics']['bank40'][k] for k in ('targets','correct','nll'))) for x in ref['rows']]:
                raise ValueError('dense baseline')
            for key,name in [('bank40','Исходные'),('io','Вход и выход'),('internal','Внутренние'),('dense4','Все 426')]:
                docs=[dict(id=x['id'],token_sha256=x['token_sha256'],corpus=corpus,**x['metrics'][key]) for x in part['rows']]
                ppl=math.exp(math.fsum(x['nll'] for x in docs)/(255*len(docs)))
                comparisons.append([title,name,f'{ppl:.4f}',paired_growth(part,docs,corpus,'bank40')])
        dense_table='<h3>Какие плотные матрицы чувствительны к q4</h3><p>В №319 на тех же 40 банках K176 с точной PLE на CPU по отдельности квантизировали входные эмбеддинги с выходной проекцией и 424 внутренние матрицы. На обоих наборах основной рост PPL приходится на внутренние матрицы. Базой служит K176 до квантизации плотных весов. В №276 дополнительно меняются реализация внимания и порядок суммирования, поэтому этот прогон оценивается отдельно.</p>'+table(['Выборка','Матрицы q4','PPL','Рост к K176 и 95% ДИ'],comparisons)
    prompts=set()
    tags=[('q214','q2'),('chosenple1','K176'),('dp6ple1','DP6'),('b7ple1','B7'),('chosenple0','K176'),('dp6ple0','DP6'),('b7ple0','B7'),('mix96','q2 + 96 q3'),
          ('ordered176','K176, фикс. порядок, q4'),('ordered176d3','K176, фикс. порядок, q3'),
          ('ordered176compact','K176, фикс. порядок, q4, шкалы PLE 4 бит'),
          ('chosenple0cap8','K176, cap8'),('ordered176quality','K176, фикс. порядок, q4, качество'),
          ('dp6_m8_compacthot','DP6 m8, компактная PLE + hot'),('dp6compact','DP6, компактная PLE'),('ordered176compacthot','K176, фикс. порядок, q4, компактная PLE + hot')]
    for tag,label in tags:
        if not any(r['run']=='gpu/infer_'+tag for r in rows):
            continue
        offload='ple0' in tag
        method=label
        label+=' · PLE CPU' if offload else ' · PLE q1'
        records=list(map(json.loads,(root/f'gpu/infer_{tag}.jsonl').read_bytes().splitlines()))
        def events(name):
            return [x for x in records if x['event']==name]
        short=tag=='ordered176'
        args=records[0]['args']
        wanted=dict(list(expected.items())[:1]) if short else expected
        if tag.startswith('ordered'):
            if not args['ordered_bank'] or args['dense']!=(3 if tag=='ordered176d3' else 4) or args['compact_ple']!=('compact' in tag) or args['ple']!=1:
                raise ValueError('ordered configuration')
        if len(events('dev'))!=len(wanted) or {x['id']:x['token_sha256'] for x in events('dev')}!=wanted:
            raise ValueError('GPU documents differ')
        if tag=='mix96':
            args=records[0]['args']
            if (args['upgrade'],args['bits'],args['dense'],args['ple'],args['stream'])!=(96,2,4,1,True):
                raise ValueError('mix96 configuration')
            if events('calibration')[0]['energy_sha256']!=hashlib.sha256((root/'network/energy.json').read_bytes()).hexdigest():
                raise ValueError('mix96 calibration')
        mixed=tag=='dp6_m8_compacthot'
        if mixed:
            hot,=events('hot_rows')
            if hot['ids_sha256']!='0ffd5b3f75741c1a08cb66d1b0ba782de2c833878511599947306c5d6b68dea5' or hot['rows_sha256']!='993fcd1ffb75d2b9fd87049425a7475375c36e295759c8257cb889905aa061fe':
                raise ValueError('m8 PLE rows')
            if not (args['compact_ple'] and args['sliced_attn'] and args['dense']==4 and args['chunk']==256):
                raise ValueError('m8 GPU settings')
        dp_path=root/('domain/dp_plan_m8.json' if mixed else 'b7all/dp_plan.json')
        if tag.startswith('dp6') and events('dp_plan')[0]['sha256']!=hashlib.sha256(dp_path.read_bytes()).hexdigest():
            raise ValueError('GPU DP6 plan')
        if tag.startswith('b7'):
            banks=json.loads((root/'b7all/banks_B7_0_40.json').read_bytes())
        elif tag.startswith(('chosen','ordered')):
            banks=json.loads((root/'fullbank/banks_all_K176_q4x131_0_40.json').read_bytes())
        if tag.startswith(('chosen','b7','ordered')) and {str(x['layer']):x['sha256'] for x in events('bank')}!={k:v['sha256'] for k,v in banks.items()}:
            raise ValueError('GPU banks differ')
        if bool(args.get('hot'))!=(tag.endswith('compacthot')) or args.get('cap',0)!=(8 if tag=='chosenple0cap8' else 0):
            raise ValueError('hot or cap configuration')
        if tag=='chosenple0cap8':
            base=list(map(json.loads,(root/'gpu/infer_chosenple0.jsonl').read_bytes().splitlines()))
            if dict(base[0]['args'],cap=8,tag=tag)!=args:
                raise ValueError('cap8 comparison')
            results=[]
            for corpus,title,part in [('pilot','Техника',teacher),('prose','Книги',teacher['prose'])]:
                docs=[x for x in events('dev') if x['corpus']==corpus]
                domains={x['id']:x['domain'] for x in part['rows']}
                ref=[dict(id=x['id'],domain=domains[x['id']],token_sha256=x['token_sha256'],metrics={'uncapped':x})
                     for x in base if x['event']=='dev' and x['corpus']==corpus]
                calls=[pair for x in docs for pair in x['calls_before_after']]
                if len(calls)!=40*len(docs) or any(not 0<b<=min(a,2048) for a,b in calls):
                    raise ValueError('cap8 calls')
                results.append([title,*[f'{sum(col)/(256*len(calls)):.4f}' for col in zip(*calls,strict=True)],
                                paired_growth({'rows':ref},docs,corpus,'uncapped')])
            cap_table='<h3>Ограничение восьмью вызовами в полной сети</h3><p>№320 относительно №276, K176 с плотными весами q4 и точной PLE на CPU. Счётчики собраны в №320 до и после отсечения на маршрутах этой же сборки, в среднем на токен и слой. Для числа вызовов учитываются 256 позиций, для PPL — 255 целей на документ. При генерации счётчики отключены.</p>'+table(['Выборка','До отсечения','После','Рост PPL к №276 и 95% ДИ'],results)
        if tag.endswith('ple0'):
            paired_ple.append([method,*ple_pair(teacher,records,packed_runs[method])])
        else:
            packed_runs[method]=records
        prompt=events('prompt')[0]['sha256'] if args['contexts'] else None
        if short and prompt not in prompts:
            label+=' (иной запрос)'
        if not short and prompt:
            prompts.add(prompt)
        loaded,=events('loaded')
        if loaded['registered_cpu'] or loaded['ple_cpu_bytes']!=(20480458754 if offload else 0):
            raise ValueError('offload')
        stats={(r['scope'],r['metric']):r['value'] for r in rows if r['run']=='gpu/infer_'+tag}
        peak=next((r['value'] for r in rows if r['metric']=='NVML' and r['method']==tag),'—')
        if not short:
            growth.append([label,paired_growth(teacher,events('dev'),'pilot'),paired_growth(teacher['prose'],events('dev'),'prose')])
            quality.append([label,loaded['pid'],loaded['registered_cuda'],peak,*[f"{stats[c,'PPL']:.3f}" for c in ('pilot','prose')],events('sql')[0]['correct']])
        source=next((r['source'] for r in rows if r['metric']=='NVML' and r['method']==tag),None)
        samples=[]
        if source:
            with (ROOT/source).open(encoding='ascii') as fh:
                samples=[(round(float(x['unix_s'])*1000)*1000000,int(x['free_B'])) for x in csv.DictReader(fh) if x['job'].isdigit()]
        contexts=[] if tag=='ordered176quality' else [64,2048] if short else [64,2048,8192]
        if args['contexts']!=contexts or args['repeats']!=(5 if short else 3):
            raise ValueError('GPU bench schedule')
        for n in contexts:
            warm,=[x for x in events('warmup') if x['context']==n]
            measured=[x for x in events('bench') if x['context']==n]
            generations=[tuple(x['generated']) for x in measured]
            common=next((i for i,ids in enumerate(zip(*generations,strict=True)) if len(set(ids))!=1),len(generations[0]))
            stability.append([label,n,len(measured),len(set(generations)),common,' '.join(map(str,generations[0]))])
            lo,hi=warm['utc_ns'],measured[-1]['utc_ns']
            sample=[(t,f) for t,f in samples if lo<t<=hi]
            times=[lo]+[t for t,f in sample]+[hi]
            gap=max(y-x for x,y in zip(times,times[1:]))/1e9
            free=min(x['total']-x['physical_used_end'] for x in measured)
            delta=max(x['wddm']['shared'] for x in measured)-loaded['wddm']['shared']
            minimum=min((f for t,f in sample),default=None)
            residency.append([label,n,free,delta,minimum if minimum is not None else '—',len(sample),f'{gap:.3f}' if sample else '—'])
            def value(k):
                return stats[f'Контекст {n}',k]
            perf.append([label,n,*[f"{value(k):.3f}" for k in ('prefill','ttft','decode_ms')],*[f"{value(k)/1e9:.3f}" for k in ('cache','peak_allocated','peak_reserved','dedicated','shared')]])
    if len(prompts)!=1:
        raise ValueError('GPU prompt mismatch')
    return dense_table+cap_table+"""<h2 id="gpu">Запуск всех 40 слоёв на RTX 5070 Ti</h2>
    <p>В строках PLE q1 все зарегистрированные веса, включая плотные матрицы (q4, если не указано иное), загружены в CUDA без явной выгрузки. Обозначение PLE CPU используется для точной выборки строк с выгрузкой 20 480 458 754 байт. На тех же 17 технических документах и четырёх книгах dev качество ниже, чем при замене только экспертов. Сводка NVML показывает максимум по всей карте с фоновыми процессами при частоте опроса 2 Гц, включая загрузку.</p>""" + table(
        ['Эксперты','PID','Тензоры CUDA, Б','NVML, Б','PPL техника','PPL проза','SQL из 24'],quality)+"""
    <p>Рост PPL к учителю FP8 с вычислениями BF16 на тех же документах. Базовая PPL равна 2,9808 на технике и 4,4262 на прозе. Целевой предел роста составляет 3%. Для каждого документа проверены хеш токенов и число целей (255). Парный бутстрэп по доменам, 5 000 повторов с seed 1919. Интервалы 95% взяты по индексам 125 и 4 874 от нуля в упорядоченной выборке.</p>""" + table(
        ['Сборка','Техника, 17 документов','Проза, 4 книги'],growth)+"""
    <h3>Как меняется PPL при переходе от точной PLE на CPU к q1 на GPU</h3>
    <p>В каждой паре совпадают хеши банков или плана DP6, плотные слои q4, параметры запуска и документы. Интервалы получены тем же парным методом. Меняются и точность PLE, и место хранения таблицы. Сравнение времени дополнительно зависит от свободной видеопамяти.</p>""" + table(
        ['Эксперты','Рост PPL на технике','Рост PPL на прозе'],paired_ple)+"""
    <p>Batch 1, блок 256, один и тот же текст train. После прогрева по три повтора, приведены медианы. Число повторов для отдельных проверок указано в таблице стабильности. TTFT включает prefill, затем восемь шагов генерации. Память в десятичных ГБ, максимумы среди повторов. WDDM показывает выделенную и общую память процесса на момент регистрации события.</p>""" + table(
        ['Банк','Токены','Prefill, с','TTFT, с','Шаг, мс','Кэш','Allocated','Reserved','Dedicated','Shared'],perf)+"""
    <h3>Физическая память во время генерации</h3>
    <p>Все объёмы в байтах. Свободная память CUDA — минимум на концах измеренных повторов. Δ shared — максимум WDDM shared на этих же точках минус уровень после загрузки. Минимум NVML относится ко всей карте за интервал от конца прогрева до конца последнего повтора. Максимальный разрыв между отсчётами включает границы интервала. При неполном покрытии кратковременные пики могут остаться незамеченными.</p>""" + table(
        ['Эксперты','Токены','CUDA свободно','Δ shared','NVML свободно','Отсчёты','Разрыв, с'],residency)+"""
    <p>На dev при фиксированном порядке K176 добавление точных строк для ID из train к компактной PLE (№313 → №328) изменило PPL с 4,48762 до 4,48170 на технике и с 18,83437 до 18,25970 на книгах. Верных ответов SQL стало 21 вместо 22. По заранее заданному правилу выбрана compact+hot, поскольку обе PPL снизились и завершены все три длины без явной выгрузки. Регистрация тензоров CUDA составила 14 898 236 410 Б. На 8K в №328 свободная память CUDA в конце повторов равнялась 0, 0 и 20 787 200 Б. Прирост shared составил 35 651 584, 60 817 408 и 60 817 408 Б. Исключить вытеснение физических страниц нельзя.</p>
    <p>В №313 с компактной PLE при 2 048 токенах свободная память CUDA в трёх повторах составила 291 770 368, 0 и 291 770 368 Б. Во втором повторе shared выросла на 69 206 016 Б относительно загрузки. При 8 192 токенах во всех трёх повторах оставалось 56 889 344 Б. Запас при большей длине не гарантирует физическую резидентность во всех повторах.</p>
    <details><summary>Совпадают ли девять сгенерированных токенов при повторном прогоне?</summary>
    <p>Каждый раз сеть выбирает argmax. Отличающиеся исходные запросы отмечены отдельно. Сравниваются последовательности первого токена и следующих восьми шагов без прогрева. Для K176 с PLE q1 на 2K и 8K повторы расходились уже на первом токене. Медианы времени могут включать разные траектории маршрутизации. Для q2 и DP6 с PLE q1 все девять токенов совпали внутри каждого набора повторов.</p>""" + table(
        ['Вариант','Контекст','Повторов','Вариантов ответа','Общий префикс','ID первого ответа'],stability)+"""</details>
    <aside>При плотных слоях q3 и фиксированном порядке суммирования K176 на 8K минимальный остаток CUDA в конце повторов составил 159,65 МБ, а SQL дал 8 из 24. В исходной сборке K176 с q4 и PLE q1 на 8K общая память процесса выросла примерно до 279 МБ, а CUDA сообщила нулевой остаток свободной памяти. Драйвер Windows может перемещать страницы. Непрерывное физическое размещение всех данных в VRAM этим прогоном не доказано.</aside>"""

def compare_b7(sections):
    from statistics import geometric_mean
    root=ROOT/'sources'
    path=root/'b7all'
    meta=json.loads((path/'dp_calibration.json').read_bytes())
    plan=json.loads((path/'dp_plan.json').read_bytes())
    manifest=json.loads((path/'banks_B7_0_40.json').read_bytes())
    d=json.loads((path/'network_dp176.json').read_bytes())
    if d['dp_sha256']!=hashlib.sha256((path/'dp_plan.json').read_bytes()).hexdigest() or d['dp_calibration_sha256']!=hashlib.sha256((path/'dp_calibration.json').read_bytes()).hexdigest():
        raise ValueError('DP6 hashes')
    captures={(r['layer'],r['split']):r for r in json.loads((root/'L37/teacher_all.json').read_bytes())}
    vals=[]
    missing=0
    for layer in range(40):
        i=str(layer)
        q=meta[i]
        src,=root.glob(f'*/bank_L{layer:02}_B7.json')
        b=json.loads(src.read_bytes())
        if (d['sha256'][d['configs']['b7'][i]]!=b['sha256'] or manifest[i]['sha256']!=b['sha256']
                or manifest[i]['bytes']!=b['bytes'] or b['args']['layer']!=layer):
            raise ValueError('B7 manifest mismatch')
        if q['bits']!=plan[i] or q['calibration_sha256']!=b['dp_plan']['calibration_sha256'] or q['calibration_sha256']!=captures[layer,'calibration']['sha256']:
            raise ValueError('DP6 mismatch')
        if any(b['inputs'][k]['sha256']!=captures[layer,k]['sha256'] for k in ('train','dev','calibration')):
            raise ValueError('B7 teacher')
        bits=[0]*256
        for start,end,n in b['dp_plan']['ranges']:
            for center in b['dp_plan']['centers'][start:end]:
                bits[center]=n
        if bits!=plan[i]:
            raise ValueError('DP6 centers')
        missing+=sum(c for c,v in zip(captures[layer,'dev']['counts'],bits) if not v)
        vals.append([b[k]['moe_nmse'] for k in ('quant_pruned','trained_diagonal','trained')])
    size=sum(x['bytes'] for x in manifest.values())
    cost=sum(x['payload'] for x in meta.values())
    a,b,c=map(geometric_mean,zip(*vals))
    sections['B']=f"""<h3>B7 · общий банк по плану смешанной квантизации</h3>
    <p>DP6 распределяет между экспертами 0 или 2–6 бит по четырём техническим документам calibration на слой. Нулевая разрядность означает пропуск. На dev это {missing:,} из 327 680 назначений. B7 оставляет те же центры и разрядности, обучает масштабы и связи. В контрольном опыте центры обучены раздельно.</p>
    <p>Геометрическое среднее локальных NMSE суммы по 40 слоям равно {a:.6f} для исходного плана, {b:.6f} после раздельной подгонки и {c:.6f} для общего банка. Сдвиг невелик. Для DP6 учтено {cost:,} байт тензоров, для B7 — {size:,} байт файлов ({40*805502976/size:.5f}×). Сериализация и тензоры учитываются раздельно.</p>"""+sections['B']
    return d

def growth_chart(groups):
    """Measured PPL increases. Each panel has its own labelled linear axis."""
    svg=['<svg viewBox="0 0 1020 280" role="img" aria-label="Рост PPL относительно учителя, проценты и парные интервалы по документам">']
    for x,title,limit,rows in groups:
        svg.append(f'<text x="{x}" y="23" font-weight="bold">{escape(title)}</text>')
        start=x+88
        def px(n):
            return round(start+324*n/limit,2)
        for step in range(5):
            v=step*limit/4
            svg.append(f'<path stroke="#ced8d5" d="M{px(v)} 46V236"/><text x="{px(v)}" y="260" text-anchor="middle">{v:g}%</text>')
        for pos,(name,pct,lo,hi) in enumerate(rows):
            if not 0<=lo<=pct<=hi<=limit:
                raise ValueError('PPL interval outside panel')
            y=69+47*pos
            color='#00685f' if name in ('K176','B7') else '#8c531b'
            svg.append(f'<text x="{x}" y="{y+5}">{escape(name)}</text><path stroke="{color}" stroke-width="3" d="M{px(lo)} {y}H{px(hi)} M{px(lo)} {y-6}v12 M{px(hi)} {y-6}v12"/><circle cx="{px(pct)}" cy="{y}" r="6" fill="{color}"/><text x="{x+480}" text-anchor="end" y="{y+5}">{pct:.2f}%</text>')
        svg.append(f'<path stroke="#bd3939" stroke-width="2" stroke-dasharray="4 4" d="M{px(3)} 39V236"/>')
    return '<figure>'+''.join(svg)+'</svg><figcaption>Рост PPL, % к учителю. Пунктир обозначает цель 3%. У панелей разный масштаб, отрезки показывают 95%-е интервалы.</figcaption></figure>'

def network_report(rows,sections):
    root=ROOT/'sources'
    d=json.loads((root/'network/network_full176.json').read_bytes())
    records=json.loads((root/'fullbank/banks_all_K176_q4x131_0_40.json').read_bytes())
    if d['energy_sha256']!=hashlib.sha256((root/'network/energy.json').read_bytes()).hexdigest():
        raise ValueError('energy hash')
    for layer,rec in records.items():
        if d['sha256'][d['configs']['bank40'][layer]]!=rec['sha256'] or d['configs']['mixed40'][layer]!={'bits':2,'upgrade':138}:
            raise ValueError('network weights')
    cov={(r['method'],r['metric']):r['value'] for r in rows if r['run']=='network/energy'}
    sections['A'] = '''<h3>Какие 138 экспертов получают третий бит?</h3>
    <p>В каждом слое выбраны первые 138 из 256 по убыванию критерия, при равенстве первым идёт меньший ID. Энергия — сумма p²‖Eᵢ(x)‖². Долю от соответствующей суммы считали внутри каждого слоя, затем усредняли 40 долей с равными весами. Калибровка включает 17 технических документов и 4 книги, всего 5 376 токенов.</p>'''+table(
        ['Критерий','Доля энергии','Доля назначений'],[[label,*[f"{100*cov[k,m]:.2f}%" for m in ('energy','counts')]] for k,label in [('energy','Энергия'),('counts','Частота')]])+sections['A']
    compare=compare_b7(sections)
    labels={'teacher':'Учитель','bank40':'K176','mixed40':'q2/q3','dp6':'DP6','b7':'B7'}
    grid=[]
    panels=[]
    for group,r in [('Техника · 17',d),('Проза · 4',d['prose'])]:
        run=compare if r is d else compare['prose']
        if [(x['id'],x['token_sha256'],x['metrics']['teacher'],x['metrics']['bank40']) for x in r['rows']]!=[(x['id'],x['token_sha256'],x['metrics']['teacher'],x['metrics']['bank40']) for x in run['rows']]:
            raise ValueError('network anchors')
        r=dict(summary={**r['summary'],**run['summary']},paired={**r['paired'],**run['paired']})
        samples=[]
        for key,label in labels.items():
            t=r['summary'][key]
            delta='—'
            if key!='teacher':
                q=r['paired'][key]
                lo,hi=q['ci95']['growth_pct']
                pct=100*(t['ppl']/r['summary']['teacher']['ppl']-1)
                if not math.isclose(pct,q['point']['growth_pct']):
                    raise ValueError('PPL ratio')
                samples.append((label,pct,lo,hi))
                delta=f'{pct:+.2f}% [{lo:+.2f}, {hi:+.2f}]'
            grid.append([group,label,t['targets'],f"{t['ppl']:.4f}",delta,f"{t['kl']:.4f}",f"{100*t['accuracy']:.2f}%"])
        panels.append((15 if not panels else 525,group,28 if not panels else 280,samples))
    transfer=[]
    if [r['id'] for r in d['rows']]!=list(range(300000,300017)):
        raise ValueError('technical ID order')
    for name,docs in [('Пилот выбора',d['rows'][:4]),('Остальные технические',d['rows'][4:]),('Проза',d['prose']['rows'])]:
        def change(sample,ref):
            diff=sum(r['metrics']['bank40']['nll']-r['metrics'][ref]['nll'] for r in sample)
            return 100*math.expm1(diff/sum(r['metrics'][ref]['targets'] for r in sample))
        loo=[change(docs[:i]+docs[i+1:],'teacher') for i in range(len(docs))]
        transfer.append([name,len(docs),f"{change(docs,'teacher'):+.2f}%",f"{min(loo):+.2f}…{max(loo):+.2f}%",
                         f"{change(docs,'mixed40'):+.2f}%",sum(change([r],'mixed40')<0 for r in docs)])
    sections['D'] = '''<h3>Spider dev · выбор из четырёх ответов</h3>
    <p>24 вопроса по 20 базам данных. Учитель, K176, DP6 и B7 дали по 22 верных ответа, q2/q3 — 23. У K176 один выигрыш и одна потеря. Точные квантили парного bootstrap по базам (20²⁰ упорядоченных перевыборок с возвращением) дают 95%-й интервал изменения точности K176 [−12,5, +12,5] п.п., q2/q3 [0, +13,64] п.п. Расчёт в adapters/sql_exact.py. При 10 000 случайных перевыборок с seed 1919 нижняя граница K176 составила −12,0 п.п. Один ответ меняет результат на 4,17 п.п. Допуск в 2 п.п. для K176 не подтверждён. Это выбор варианта ответа, без исполнения SQL.</p>'''+sections['D']
    return '''<h2 id="quality">Dev · Замена экспертов во всех 40 слоях</h2>
    <aside><b>K176 сжал экспертов в 3,0039 раза. Рост PPL превысил цель 3% на обеих выборках dev.</b> На технических документах K176 точнее смешанной квантизации, на прозе порядок меняется. Для оценки переноса важны обе выборки.</aside>
    '''+growth_chart(panels)+'''<p>Потоковая оценка с CPU и точными строками PLE. Заменены только маршрутизируемые эксперты. В контроле q2/q3 по 138 экспертов на слой получают третий бит по энергии. DP6 и обученный на том же плане B7 проверены во втором проходе с идентичными результатами учителя и K176. DP6 ближе всех к цели на технической выборке (+3,72%), но рост на прозе достигает 98,54%. PPL равна exp(ΣNLL / число целей). В скобках 95%-й интервал изменения относительно учителя по 5 000 парных выборок документов, seed 1919. KL направлена от учителя к варианту.</p>'''+table(
        ['Dev','Вариант','Цели','PPL','Рост PPL','KL','Топ-1'],grid)+'''
        <h3>Перенос за пределы четырёх документов выбора</h3>
        <p>Рост PPL K176 относительно двух точек сравнения. Диапазон при исключении по одному документу показывает чувствительность результата. Остальные 13 технических документов также относятся к dev.</p>'''+table(
            ['Группа','Док.','К учителю','Без одного, к учителю','К q2/q3','Побед над q2/q3'],transfer)+'''
        <p>На 17 технических документах PPL K176 относительно q2/q3 ниже на 6,48% [−11,20%, −2,98%], на четырёх книгах выше на 31,38% [+16,74%, +60,89%]. Парный bootstrap по документам с разделением технических текстов и Python, 5 000 повторов. Независимая проверка в protocol/verified_full176.json.</p>'''

def full_bank_html():
    src=ROOT/'sources'
    folder=src/'fullbank'
    records=json.loads((folder/'banks_all_K176_q4x131_0_40.json').read_bytes())
    registry={r['path']:r for r in json.loads((folder/'capture_registry.json').read_bytes())['captures']}
    captures={(r['layer'],r['split']):r for r in json.loads((src/'L37/teacher_all.json').read_bytes())}
    if len(registry)!=120 or len(captures)!=120 or len(records)!=40:
        raise ValueError('incomplete registry')
    metrics=[]
    seconds=dual=total=payload=unseen=0
    secondary=[0,0]
    for i in range(40):
        rec=records[str(i)]
        f,=src.glob(f'*/bank_L{i:02}_K176_S2_R0_all_q4x131.json')
        d=json.loads(f.read_bytes())
        if (any(d[k]!=rec[k] for k in ('path','sha256','bytes')) or sum(d['payload'].values())!=rec['payload']
                or d['trained']['moe_nmse']!=rec['dev'] or d['args']['layer']!=i):
            raise ValueError(f'manifest L{i}')
        for split in ('train','calibration','dev'):
            cap=captures[i,split]
            entry=registry[f'data/L{i:02}_{split}.pt']
            if cap['identity_max_abs'] or cap['sha256']!=d['inputs'][split]['sha256'] or any(cap[k]!=entry[k] for k in ('sha256','bytes')):
                raise ValueError(f'capture L{i} {split}')
        unseen+=sum(y for x,y in zip(captures[i,'train']['counts'],captures[i,'dev']['counts']) if x==0)
        dual+=sum(all(a) for a in d['coef'])
        for coeff,count in zip(d['coef'],captures[i,'dev']['counts'],strict=True):
            lo,hi=sorted(map(abs,coeff))
            if hi:
                for j,threshold in enumerate((0.01,0.10)):
                    secondary[j]+=count*(lo/hi>=threshold)
        total+=d['bytes']
        payload+=rec['payload']
        seconds+=d['train_seconds']
        metrics.append([d[k]['moe_nmse'] for k in ('initial','trained_no_sharing','trained')])
    worse=[i for i,(a,b,c) in enumerate(metrics) if c>a]
    wins=sum(c<b for a,b,c in metrics)
    ymax=math.ceil(100*max(map(max,metrics)))/100
    chart=f'<svg role="img" aria-label="NMSE суммы по слоям" viewBox="0 0 880 235"><text x="3" y="18">{ymax:.2f}</text><path stroke="#789" fill="none" d="M50 15V200H830"/>'
    for i in [0,5,10,15,20,25,30,35,39]:
        chart+=f'<text x="{50+20*i}" y="224" text-anchor="middle">L{i:02}</text>'
    for j,color,label in [(0,'#976217','До'),(1,'#984570','Без общих связей'),(2,'#00746a','После')]:
        points=' '.join(f'{50+20*i},{200-185*r[j]/ymax:.2f}' for i,r in enumerate(metrics))
        chart+=f'<polyline stroke="{color}" fill="none" stroke-width="2" points="{points}"/><text fill="{color}" x="{215+j*190}" y="14">{label}</text>'
    return f"""<h3>K176 · все 40 банков</h3>
    <p>На диске {total:,} байт со всеми картами, шкалами и сериализацией, из них {payload:,} байт тензоров. Сокращение в {805502976*40/total:.6f} раза относительно FP8 со шкалами. Два ненулевых коэффициента у {dual} из 10 240 карт. В {secondary[0]} назначениях dev из 327 680 меньший коэффициент по модулю достигает 1% большего, в {secondary[1]} достигает 10%. Это описательная характеристика карты без учёта амплитуды компонентов. Сумма времени обучения {seconds:.2f} с без загрузки и оценки.</p>
    <p>На каждом слое измерена NMSE суммы на 1 024 токенах при входах от исходного учителя. У {unseen} из 327 680 назначений dev эксперт не встречался в train. После обучения ошибка выросла на {len(worse)} слоях ({', '.join(map(str,worse))}). Отключение общих связей при сохранении обученных масштабов повысило ошибку в {wins} слоях. Это локальные измерения без накопления ошибки.</p>""" +chart+'</svg><details><summary>Числа по слоям</summary>'+table(['Слой','До','Без общих связей','После'],[[i,*[f'{v:.7f}' for v in r]] for i,r in enumerate(metrics)])+'</details>'

def build():
    rows = load()
    out = io.StringIO()
    writer = csv.DictWriter(out, FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    ref = json.loads((ROOT/'reference.json').read_text())
    groups = ref['storage_group_bytes']
    if sum(groups.values())!=ref['tensor_bytes']:
        raise ValueError('inventory mismatch')
    remaining = 16*GIB - groups['text_routed_experts']/3 - sum(groups[k] for k in ('text_embeddings','text_lm_head','text_other'))
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neural Mosaic XIX · Qwen4</title>
<style>
body{{margin:auto;max-width:1080px;padding:4vw;font:17px/1.55 system-ui;color:#172e42;background:#fafaf6}}
h1{{font-size:clamp(2rem,6vw,4rem);line-height:1.1;margin:.4em 0}}
h2{{margin-top:2em;border-top:2px solid #16384a;padding-top:.6em}}
strong,a{{color:#00685f}}code{{overflow-wrap:anywhere}}div{{overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}}
td,th{{padding:.6em;border-bottom:1px solid #c1d2cf;text-align:left}}th{{background:#123b48;color:white}}
aside{{background:#e2f1e9;padding:1em}}nav a{{display:inline-block;margin-right:1em}}
figure{{margin:1.5em 0;overflow:auto}}svg{{width:100%;height:auto}}figure svg{{min-width:720px}}figcaption{{font-size:.9em;color:#38545a}}
summary{{cursor:pointer;color:#155967;font-weight:600;padding:.65em 0}}
details{{margin:1em 0;border-top:1px solid #bacecb}}details[open]>div{{max-height:38rem}}
@media print{{body{{padding:0;font-size:10pt}}figure,aside,tr{{break-inside:avoid}}figure svg{{min-width:0}}}}
</style><main><strong>ИССЛЕДОВАНИЕ · СЖАТИЕ ЭКСПЕРТОВ</strong>
<h1>Neural Mosaic XIX</h1><p>{ref['repo']} · RTX 5070 Ti · 16 ГиБ<br><code>{ref['revision']}</code></p>
<nav><a href="#quality">Качество</a><a href="#gpu">Скорость и память</a>{''.join(f'<a href="#{k}">{k} · {v[0]}</a>' for k,v in AREAS.items())}</nav>
<p>Цели эксперимента — сжать экспертов минимум втрое, удержать рост PPL в пределах 3% и снижение прикладных метрик в пределах 2 п.п., запустить текстовую сеть целиком в VRAM.</p>
<h2>Сколько места остаётся для PLE?</h2>
<aside>При сжатии routed-экспертов ровно в 3 раза и сохранении остальных текстовых весов кроме PLE на PLE, KV и рабочую память остаётся <b>{remaining/GIB:.3f} ГиБ</b>. Даже без KV и рабочих буферов для PLE потребуется сжатие минимум в {groups['text_ple']/remaining:.1f} раза при этих условиях.</aside>
<p>Расчёт по справочнику XIX-input.zip, qwen4/qwen4-inventory.json. В текстовый бюджет не входят vision и MTP. Файлы шардов занимают {ref['shard_file_bytes']:,} байт по метаданным. Проверка загрузки и пиков памяти проводится отдельно.</p>"""
    if any(r['run']=='network/ops_source' for r in rows):
        src=json.loads((ROOT/'sources/network/ops_source.json').read_bytes())
        if (src['revision']!=ref['revision'] or sum(src['payload_by_dtype'].values())!=ref['tensor_bytes']
                or sum(r['bytes'] for r in src['shards'])!=ref['shard_file_bytes']):
            raise ValueError('source and reference disagree')
        html += '<p><b>Проверено на хосте.</b> Получены все 33 шарда с проверкой SHA256 LFS. В 64 361 тензоре хранится 60 156 564 986 байт, ещё 9 215 280 байт занимают заголовки с длинами. Сумма совпала со справочником. Пути, SHA256 файлов и заголовков приведены в report/sources/network/ops_source.json.</p>'
    html += table(['Группа','Байт','ГиБ'],[(k,f'{v:,}',f'{v/GIB:.4f}') for k,v in groups.items()])
    pilot = json.loads((ROOT/'pilot_v1.json').read_text('utf8'))
    html += f"""<h2>Первый манифест пилота</h2>
    <p>Python {pilot['python'].split()[0]}, seed {pilot['seed']}. По манифесту все {pilot['unique_docs']} ID, хеши текстов и хеши источников уникальны. Проверка не исключает близких перефразировок. Для других версий выборки требуется отдельная сверка.</p>
    <p>SHA256 pilot.json <code>{pilot['manifest_sha256']}</code></p>"""
    html += table(['Выборка','Документы','SHA256 файла'],[(k,v['n'],v['sha256']) for k,v in pilot['files'].items()])
    html += """<p>Отдельный набор прозы содержит 20 / 4 / 4 / 4 документа в том же порядке. Все 32 ID, хеши текстов и хеши источников уникальны и не пересекаются с первым манифестом.</p>"""
    sections = first_pilot() if any(r['run']=='L00/bank_L00_K064_S2_R0' for r in rows) else {}
    if any(r['run']=='B3/teacher_full' for r in rows):
        sections['B'] = hybrid_section()+sections['B']
        sections['D'] += '<p>При подгонке связей методом гребневой регрессии λ=1 000 выбрано на калибровке. Изменение NMSE суммы на dev с 0,12194313 до 0,12193069 мало относительно самой ошибки.</p>'
    if any(r['run']=='ablation/packed_L00' for r in rows):
        ablations(sections)
    if any(r['run']=='audit/paired_L00_dev' for r in rows):
        audit_section(sections)
    if any(r['run']=='packed/ops_interleave' for r in rows):
        packed_section(sections)
    if any(r['run']=='ops_ple_slice' for r in rows):
        ple = json.loads((ROOT/'sources/ops_ple_slice.json').read_bytes())
        sections['E'] += '<h3>Строки PLE · первые 12 частей из 128</h3><p>Из 16 384 обращений на dev к этим частям относятся 1 538, из них 1 148 уникальных. Эталон получен выборкой исходных строк FP8 на CPU с масштабом 0,005126953125. На GPU по очереди кодировались части целиком. Таблица показывает суммарный размер этих частей и относительную L2 на запрошенных строках до проекции. По этому подмножеству нельзя судить об ошибке сети.</p>'+table(
            ['Бит','L2 строк','Байт в 12 частях','Кодирование, с'],[[r['bits'],f"{r['relative_l2']:.5f}",r['bytes'],f"{r['seconds']:.3f}"] for r in ple['metrics']])
    if any(r['run']=='replay/ops_residual' for r in rows):
        source = ROOT/'sources/replay'
        shard = json.loads((source/'shard32.json').read_bytes())
        check = json.loads((source/'verified_pages.json').read_bytes())
        pages = json.loads((source/'targeted.json').read_bytes())
        if (shard['sha256']!=check['lfs_sha256'] or len(pages)!=check['pages']
                or sum(b-a for a,b,h in pages)!=check['bytes']
                or any(a<0 or b>shard['bytes'] for a,b,h in pages)):
            raise ValueError('shard verification')
        html += f'''<p>Оператор сверил 51 ранний диапазон шарда 32 (463 736 832 байта) с файлом после проверки LFS. SHA256 полного файла в реестре и протоколе сверки совпадает. <code>{shard['sha256']}</code></p>'''
        replay = {(r['scope'],r['method'],r['metric']):r['value'] for r in rows if r['run']=='replay/ops_residual'}
        view = []
        for scope in ('техника 4','техника 17','проза 4'):
            for model in ('k176','k192','k176_cap8','k192_cap8','q2_upgrade138'):
                view.append([scope,model,*[f"{replay[scope,model,field]:.6f}" for field in ('routed','layer_update_bf16','layer_output')]])
        sections['B'] += replay_html(source) + '<details><summary>Все варианты повторного прохода L00, включая cap8 и квантование</summary>' + table(
            ['Выборка','Замена','MoE','Приращение','Выход L00'],view) + '</details>'
        sections['E'] += '<p>Для упакованного K176 ограничение до восьми компонентов подняло NMSE на 1 024 токенах с 0,010171 до 0,010181. Размер банка сохранился.</p>'
    if any(r['run']=='diagnostic/ops_long_routes' for r in rows):
        path = ROOT/'sources/diagnostic'
        compare = []
        for f in sorted(path.glob('bank_L00*diag*.json')):
            d = json.loads(f.read_bytes())
            compare.append([d['args']['k'],len(d['inputs']['train']['docs']),len(d['inputs']['dev']['docs']),
                            *[f"{d[m]['moe_nmse']:.7f}" for m in ['trained','trained_no_sharing','trained_diagonal']]])
        sections['B'] += '<h3>Что даёт отдельная подгонка без общих связей?</h3><p>Сравниваем один и тот же набор центров после 128 шагов. В последней колонке с первого шага разрешены только связи центров с собой и поканальные масштабы. Повторная подгонка частично компенсирует отключение связей. Для K176 при обучении на 82 документах общая карта выигрывает у отдельно обученного контроля на всех 17 документах dev. Разность NMSE −0,000233, парный 95%-й интервал [−0,000449, −0,000080]. Обучалось 90 624 параметра против 90 288. Этот вариант подбирался на dev. На малом dev у K192 разность NMSE суммы с независимо обученным контролем составляет около 0,000003.</p>' + table(
            ['K','Train, док.','Dev, док.','Все связи','Отключены после','Без общих с начала'],compare)
        long = {(r['scope'],r['method']):r['value'] for r in rows if r['run']=='diagnostic/ops_long_routes'}
        sections['B'] += '<h3>Длинные отрывки прозы</h3><p>Четыре книги dev, 29 977 токенов. У учителя записаны входы и маршруты первого слоя, замены рассчитаны блоками до 512 токенов. Для каждой группы позиций приведена NMSE суммы экспертов. Различия могут зависеть и от содержания отрывков. Скорость декодирования всей сети здесь не измерялась.</p>' + table(
            ['Позиции с нуля','Токены','K176','K192','K176 cap8','K192 cap8','q2/q3'],[
            [label,n,*[f"{long[start,k]:.6f}" for k in ('176','192','176_cap8','192_cap8','mixed138')]]
            for start,label,n in [('0','0–255',1024),('256','256–2047',7168),('2048','2048–8191',21785)]])
    if any(r['run']=='diagnostic/ops_context_pair' for r in rows):
        context = {(r['scope'],r['method']):r['value'] for r in rows if r['run']=='diagnostic/ops_context_pair'}
        sections['B'] += '<h3>Влияние префикса на одни и те же фрагменты</h3><p>Для каждой из четырёх книг сравнили одни и те же 256 токенов с предшествующим текстом и после сброса контекста. В итог входят 20 пар фрагментов с ненулевым префиксом. При нулевой длине префикса оба режима совпадают. Приведена NMSE маршрутизируемой суммы относительно учителя в соответствующем режиме.</p>' + table(
            ['Токенов до фрагмента','Общие top8','K176 с историей','K176 сброс','K192 с историей','K192 сброс'],
            [[s,f"{context[s,'Top8']:.2%}",*[f"{context[s,m]:.6f}" for m in ('176 history','176 reset','192 history','192 reset')]]
             for s in ('0','256','1024','2048','3072','4096','все с префиксом')])
        sections['C'] += '<p>На всех 29 977 токенах прозы ограничение cap8 повышает NMSE суммы на 0,00002525 у K176 и 0,00001637 у K192. После остаточного сложения на 17 коротких технических документах прирост NMSE выхода слоя равен 0,00000249 и 0,00000278 соответственно.</p>'
    if any(r['run']=='prefix4/ops_propagation' for r in rows):
        prefix_section(rows,sections)
    if any(r['run']=='cache4/infer_cache4q2' for r in rows):
        view = []
        for filename in ('prefix4/infer_cache4','cache4/infer_cache4q1','cache4/infer_cache4q2'):
            events = list(map(json.loads,(ROOT/'sources'/(filename+'.jsonl')).read_bytes().splitlines()))
            loaded = next(r for r in events if r['event']=='loaded' and r['pid']==events[-1]['pid'])
            probe = next(r for r in events if r['event']=='cache_probe' and r['pid']==events[-1]['pid'])
            if loaded['registered_cpu'] or loaded['ple_cpu_bytes'] and 'q' in filename:
                raise ValueError('unexpected CPU weights')
            view.append(['CPU' if loaded['ple_cpu_bytes'] else filename[-2:],loaded['registered_cuda'],
                         loaded['peak_allocated'],loaded['peak_reserved'],loaded['wddm']['dedicated'],
                         loaded['wddm']['shared'],f"{probe['decode_rel']:.6f}"])
        sections['E'] = '<h3>Четыре слоя с PLE на GPU</h3><p>При q1 и q2 весь проверенный префикс хранится на CUDA. В кэше дополнительно обнаружено 216 байт на CPU — 27 счётчиков для слоёв от L04, которые не участвовали в этом проходе. В таблице байты после загрузки, пики загрузки и L2 последнего токена при разбиении 32 + 32 + 1. WDDM показывает память процесса.</p>' + table(
            ['PLE','CUDA','Пик allocated','Пик reserved','Dedicated','Shared','L2'],view) + '<p>В диагностике 129 токенов при неизменной длине включение кэша и разворот будущей части не изменили сравниваемые состояния. При сокращении входа до 32 токенов уже без кэша возникло расхождение с длинным проходом. Длина пакета влияет на результат, поэтому всю разность нельзя приписывать хранению кэша.</p>' + sections['E']
    if any(r['run']=='ple/ops_ple_prefix' for r in rows):
        trace = json.loads((ROOT/'sources/ple/ops_ple_prefix.json').read_bytes())
        baseline = json.loads((ROOT/'sources/prefix4/ops_propagation.json').read_bytes())
        if trace['token_sha_i32']!=baseline['token_sha_i32']:
            raise ValueError('PLE and bank propagation documents differ')
        stats = {(r['method'],r['scope'],r['metric']):r['value'] for r in rows if r['run']=='ple/ops_ple_prefix'}
        packed = []
        for bits,mem in trace['memory'].items():
            mode = 'q'+bits
            packed.append([mode,mem['packed_bytes'],f"{mem['seconds']:.3f}",
                           *[f"{stats[mode,layer,'NMSE выхода']:.6f}" for layer in ['L01','L02','L03']],
                           f"{stats[mode,'L03','Совпадение top8']:.2%}"])
        heads = {(r['method'],r['metric']):r['value'] for r in rows if r['run']=='ple/ple_heads'}
        sections['E'] = '''<h3>Как ошибка PLE распространяется до L03</h3>
        <p>На GPU поочерёдно упакованы все 160 003 584 строки при 1, 2 и 3 битах. Полученные строки L01 на четырёх технических документах и четырёх книгах точно совпали с отдельным кодированием и декодированием запрошенных строк. Остальные веса исходные, слои загружаются последовательно. Приведены размер буферов PLE, время их построения, NMSE выхода относительно точной таблицы и доля совпадающих назначений на L03.</p>''' + table(
            ['PLE','Байт','Сборка, с','L01','L02','L03','Общие top8 L03'],packed) + '''<h3>Смешанная точность PLE на 17 документах</h3>
            <p>По четырём документам calibration выбраны головы для перевода с q1 на q2, первой выбрана голова 2. Вариант q1_hot хранит дополнительно 223 170 точных строк train, увеличивая бюджет на 29,46 МБ. На dev он снижает относительную L2 выхода L01 сильнее, чем повышение точности двух голов. Смешанные размеры расчётные, качество измерено по запрошенным строкам с CPU.</p>''' + table(
            ['Метод','Байт','Средняя L2 L01','Общие top8','Top8 целиком'],[
            [method,heads[method,'Бюджет'],*[f"{heads[method,f]:.5f}" for f in ('out','overlap','unchanged')]]
            for method in ('q1','q1_hot','q1_ridge','mixed1','mixed2','mixed4','mixed8','mixed12','q2')]) + sections['E']
    if any(r['run']=='b7/teacher_full03' for r in rows):
        grid = []
        for f in sorted([*(ROOT/'sources/b7').glob('bank_L*.json'), *(ROOT/'sources/middle').glob('bank_L20_B7.json')]):
            d = json.loads(f.read_bytes())
            layer = d['args']['layer']
            n = len(d['inputs']['dev']['docs'])
            name = f"controls_L{layer:02d}_allocate_"+('pilot_' if n==4 else '')+'dev.jsonl'
            source = ROOT/'sources'/('L20' if layer==20 else 'prefix4' if layer==3 and n==4 else 'b7')/name
            ctrl = next(r for r in map(json.loads,source.read_bytes().splitlines()) if r['method']=='dp6')
            if ctrl['sha256']!=d['inputs']['dev']['sha256']:
                raise ValueError('DP6 dev mismatch')
            grid.append([f'L{layer:02}',n,'B7' if d['args'].get('dp6') else 'q3/q4',d['args']['k'],
                         f"{ctrl['moe_nmse']:.6f}",f"{d['trained']['moe_nmse']:.6f}",
                         f"{d['trained_diagonal']['moe_nmse']:.6f}",d['bytes']])
        sections['B'] = '''<h3>Обучение поверх распределения битов DP6</h3>
        <p>В пилоте B7 использованы центры с разрядностью от 2 до 6 бит. На L00 общие связи дают меньшую NMSE суммы, чем независимая подгонка центров. На L03 разница с независимым контролем около 0,000002 в пользу последнего. На L20 обучение увеличило NMSE у B7 с 0,012791 до 0,013138. По сравнению с DP6 разность составила +0,000362, парный 95%-й интервал [+0,000212, +0,000600] по рангам 7 и 250 из 256. Раздельная подгонка дала почти такую же ошибку. На расширенном L03 у K176 с фиксированным распределением q3/q4 ошибка больше, чем у DP6. Парный интервал разности на 17 документах составляет [+0,010174, +0,012734]. B7 в этих двух строках расширенной оценки не проверялся.</p>''' + table(
            ['Слой','Dev, док.','Схема','K','DP6','Общие','Раздельные','Байт файла'],grid)+sections['B']
    if any(r['run']=='long4/ops_cache4' for r in rows):
        sections['E'] = long_prefix(rows)+sections['E']
    if any(r['run']=='long4/infer_chunks4' for r in rows):
        chunks = {(r['method'],r['metric']):r['value'] for r in rows if r['run']=='long4/infer_chunks4'}
        sections['E'] += '<h3>Размер блока при 8K</h3><p>На четырёх слоях после одного прогрева выполнено по одному измерению для каждого размера блока. Такой объём измерений даёт предварительную оценку чувствительности к размеру блока. Для варианта q1 с переводом головы 2 на q2 отдельная проверка размещения показала 4 265 137 930 байт на CUDA, без таблицы PLE на CPU.</p>' + table(
            ['Блок','Prefill, с','Шаг, мс','Пик allocated, Б','Пик reserved, Б'],
            [[m,f"{chunks[m,'prefill']:.3f}",f"{chunks[m,'step_ms']:.3f}",chunks[m,'peak_allocated'],chunks[m,'peak_reserved']] for m in ('chunk 128','chunk 256','chunk 512')])
    if any(r['run']=='prefix16/infer_slice16' for r in rows):
        profile = []
        prompt_sha = set()
        for tag,label in [('chunks16','Обычный'),('slice16','По головам')]:
            run = 'prefix16/infer_'+tag
            events = list(map(json.loads,(ROOT/'sources'/(run+'.jsonl')).read_bytes().splitlines()))
            prompt_sha.add(next(r['sha256'] for r in events if r['event']=='prompt'))
            loaded = next(r for r in events if r['event']=='loaded')
            if loaded['registered_cuda']!=6960887832 or loaded['ple_cpu_bytes'] or loaded['registered_cpu']:
                raise ValueError('prefix placement')
            stats = {(r['scope'],r['method'],r['metric']):r['value'] for r in rows if r['run']==run}
            for n in (2048,8192):
                for chunk in (256,512):
                    def value(metric):
                        return stats[f'depth=16 n={n}',f'chunk {chunk}',metric]
                    profile.append([n,chunk,label,f"{value('prefill'):.3f}",f"{value('step_ms'):.2f}",
                                    f"{value('peak_allocated')/1e9:.3f}",f"{value('peak_reserved')/1e9:.3f}"])
        if len(prompt_sha)!=1:
            raise ValueError('profile prompts differ')
        sections['E'] = '''<h3>16 слоёв на GPU · память внимания</h3>
        <p>Префикс L00–L15 с экспертами q2, PLE q1 и прочими квантуемыми матрицами q4 занял 6 960 887 832 байта тензоров CUDA. Два режима проверены на одном документе train при batch 1. Для каждой пары длины и размера блока выполнен один прогрев и два замера. Восемь готовых токенов подавались последовательно без выходной головы.</p>''' + table(
            ['Контекст','Блок','Режим','Prefill, с','Шаг, мс','Пик allocated, ГБ','Пик reserved, ГБ'],sorted(profile)) + '''<p>При 8K и блоке 512 обработка внимания группами по две головы снизила пик reserved на 4,396 ГБ. Медиана шага выросла с 48,75 до 50,47 мс. На 8 200 позициях кэш занимал 95 381 616 байт CUDA и 144 байта CPU. Отдельная проверка на четырёх слоях дала нулевой max_abs в девяти сравнениях с обычным вниманием. Сверка по четырём слоям не гарантирует совпадения на большей глубине.</p>''' + sections['E']
    if any(r['run']=='network/network_pilot' for r in rows):
        table31=[]
        prompts=set()
        for suffix,label in [('','q1 GPU'),('cpu','FP8 CPU')]:
            run='network/infer_slice31'+suffix
            events=list(map(json.loads,(ROOT/'sources'/(run+'.jsonl')).read_bytes().splitlines()))
            prompts.add(next(x['sha256'] for x in events if x['event']=='prompt'))
            loaded31=next(x for x in events if x['event']=='loaded')
            for n in (2048,8192):
                d={r['metric']:r['value'] for r in rows if r['run']==run and r['scope']==f'depth=31 n={n}' and r['method']=='chunk 256'}
                table31.append([n,label,loaded31['registered_cuda'],loaded31['ple_cpu_bytes'],f"{d['prefill']:.3f}",f"{d['step_ms']:.2f}",d['peak_allocated'],d['peak_reserved']])
        if len(prompts)!=1:
            raise ValueError('prompt mismatch')
        sections['E'] = '''<h3>Первый проход 40 слоёв учителя</h3>
        <p>Послойная загрузка с CPU, text-only. На двух документах dev (300000, документация и 300001, Python) сумма NLL по 510 целям дала PPL 2,52504. Верно предсказано 400 токенов. Это проверка вычисления метрик, выборка слишком мала для вывода о качестве сжатия.</p>
        <h3>31 слой · PLE на GPU и точная выборка с CPU</h3>
        <p>Один и тот же текст train, блок 256, эксперты q2, прочие квантуемые матрицы q4. Восемь заданных токенов после prefill без выходной головы. Время дано по медиане после прогрева, память в байтах. Различаются и размещение PLE, и точность строк.</p>''' + table(['Контекст','PLE','CUDA','PLE CPU','Prefill, с','Шаг, мс','Пик allocated','Пик reserved'],table31)+sections['E']
    if any(r['run']=='replay/ops_replay21' for r in rows):
        sections['E'] = '<p>Проверка потокового учителя до L20 на техническом документе 300000 и книге 350000 дала точное совпадение с Transformers по 42 выходам, итоговому смешиванию и NLL. При повторе до L39 на тех же двух документах совпали все 80 выходов и итоговое смешивание. Оба пути дали суммы NLL 194,764424 и 60,795156 соответственно. В следующем пилоте второй документ другой. На самом L20 упакованный B7 занимает 267 704 320 байт, NMSE 0,013141, относительная L2 к развёрнутой версии 0,0000161.</p>'+sections['E']
        sections['A'] += '<h3>L20 · чувствительность к составу выборки</h3><p>На фиксированных 17 документах dev увеличение train с 8 до 82 сократило число назначений экспертам без обучающих примеров с 495 до нуля из 34 816. В плане DP6 пилота вне центров остались 1 613 назначений. При повторном выборе центров и карт K176 по 17 документам калибровки вместо четырёх p²-взвешенная относительная L2 S4 снизилась с 0,13940 до 0,08983. Простое сохранение выбранных центров дало 0,13924 и 0,08970. Выигрыш объясняется покрытием центрами уже до обучения.</p>'
    if any(r['run']=='middle/size20' for r in rows):
        runs=json.loads((ROOT/'sources/middle/size20.json').read_bytes())['runs']
        sections['B'] += '<h3>L20 · объём обучения и ранняя остановка</h3><p>При фиксированных центрах и начальной карте K176 исходная NMSE суммы по 17 dev равна 0,040625. Шаг выбирался по 13 документам калибровки вне четырёх, использованных для карты. Разность на выбранных шагах для 82 и 8 документов составляет −0,000327 с парным интервалом [−0,000395, −0,000265]. На 495 назначениях экспертам, не встречавшимся в пилоте, ошибка экспертов осталась около 0,5064 в обоих случаях.</p>'+table(['Train','Cal 0','16','32','64','128','Шаг','Dev выбранный','Dev 128'],[[n,*[f"{r['calibration'][str(i)]:.6f}" for i in (0,16,32,64,128)],r['selected_step'],*[f"{r[k]['moe_nmse']:.6f}" for k in ('selected','last')]] for n,r in runs.items()])
    if any(r['run']=='L20/teacher_middle' for r in rows):
        sections['A'] += '<h3>Середина сети · L20</h3><p>Эксперты с хотя бы одним маршрутом — 209 в train и 170 в dev. Повторные выходы учителя совпали на всех 32 768 назначениях. Ни одна из 95 функционально подобранных пар не прошла порог 0,90. При K80 центры покрывают 96,37% энергии. На остальных экспертах L2 равна 1,0014 при S4 и 1,0070 для плотной карты. Замена нулём даёт 1,0.</p>'
        sections['B'] = '<p>На L20 подгонка обоих банков увеличила ошибку. Независимая диагональная подгонка дала 0,027864 у K176 и 0,028272 у K192. На том же dev общий линейный базис shared64 дал 0,821637 против 0,031053 у mixed64. Общие группы каналов ширины 4 и 16 дали 0,7464 и 0,8452, частные при близком размере — 0,2187 и 0,2053. При полном переборе 4⁴ парных выборок документов с возвращением (границы по рангам 7 и 250 из 256 в порядке возрастания, без интерполяции) 95%-й интервал разности ширина 4 минус 16 для общего банка составил [−0,10966, −0,08766]. При ширине 4 разность между общим и частным вариантами составила +0,52768 [+0,47592, +0,56967]. При этом общий банк ограничен 128 каналами на эксперта, а частный выделял до 512. Разница отражает и распределение каналов, и совместное использование. Для разности общий w4 минус адаптивный q2/q3 точный перебор даёт [+0,63977, +0,67615]. Монте-Карло с 2 000 выборками, seed 1919 и рангами 50 и 1 950 даёт верхнюю границу +0,67305.</p>'+sections['B']
        sections['E'] += '<p>На L20 для 1 024 токенов упакованные K176 и K192 дали NMSE суммы 0,027871 и 0,028276. Относительная L2 при сверке с развёрнутыми банками составила 0,0000182 и 0,0000766.</p>'
        html=html.replace('<h2>Сколько места',network_report(rows,sections)+early_network_html()+depth_html()+refit_html()+ablate_html()+domain_html()+m12_html()+floor_html()+ple_only_html()+gpu_html(rows)+'<h2>Сколько места')
        sections['D']+='<p>В совместном прогоне №330 совпали все 105 наборов метрик на 21 документе с №268 и №308, а также 96 ответов SQL с №268. Все пять вариантов дали 22 верных ответа из 24. В №329 сверены 3 681 токен и маска выбора SQL на 20 базах dev.</p>'+adaptation_html()
        sections['A']+=late_audit()
        sections['B']=full_bank_html()+mixed_pilot_html()+sections['B']
        layer_comparison(sections,[(0,'packed','L00/teacher_early.json'),(3,'prefix4','prefix4/teacher_first.json'),(20,'L20','L20/teacher_middle.json'),(37,'L37','L37/teacher_all.json')])
    for k,(title,desc) in AREAS.items():
        html += f'<h2 id="{k}">{k} · {title}</h2><p>{desc}</p>'
        html += sections.get(k,'')
        if k=='E' and any(r['run']=='ops_weights' for r in rows):
            env = json.loads((ROOT/'sources/preflight.json').read_bytes())
            weights = json.loads((ROOT/'sources/ops_weights.json').read_bytes())
            html += f"""<h3>Контроль по весам L00</h3>
            <p>В Transformers {env['transformers']} набор ключей текстовой сети совпал с индексом. Проверка имён не подтверждает загрузку всех шардов. Маршрутизатор выбирает {env['topk']} экспертов с нормированием. SHA256 реализации <code>{env['modeling_sha256']}</code>.</p>
            <p>{weights['gpu']}, torch {env['torch']}, PID {weights['pid']}. Загрузка и проверка трёх матриц каждого из 256 экспертов заняли {weights['seconds']:.3f} с. Пики allocated / reserved составили {weights['allocated']/GIB:.3f} / {weights['reserved']/GIB:.3f} ГиБ.</p>
            <p>Для каждой матрицы измерено ‖Q(W) − W‖_F / ‖W‖_F после деквантования. Бюджет включает один двухбайтовый масштаб на 128 весов. Ошибка выходов и PPL в этом опыте не измерялись.</p>"""
            tab = []
            for bits in [2,3,4]:
                q = [r for r in weights['rows'] if r['bits']==bits]
                rel = {r['matrix']:r['relative_frobenius'] for r in q}
                tab.append([bits,*[f"{rel[m]:.2%}" for m in ('gate','up','down')],sum(r['payload'] for r in q)])
            html += table(['Бит','Gate','Up','Down','Расчёт, байт за слой'],tab)
        data = [[STAGES[r['stage']]]+[r[f] for f in FIELDS[2:9]] for r in rows if r['area']==k]
        html += '<details><summary>Все метрики ('+str(len(data))+')</summary>'+table(['Статус','Запуск','Охват','Сплит','Метод','Метрика','Значение','Ед.'],data)+'</details>' if data else '<p><em>Результаты пока не внесены в реестр.</em></p>'
    if (ROOT/'sources/final/release.json').is_file():
        if __package__:
            from .heldout import render
        else:
            from heldout import render
        html=html.replace('<nav>', '<nav><a href="#heldout">Итоговый тест</a>').replace('<h2 id="quality">',render(table)+'<h2 id="quality">')
    html += '<h2>Источники измерений</h2><details><summary>Файлы сводок и контрольные суммы SHA256</summary>'
    for run,src,sha in sorted(set((r['run'],r['source'],r['sha256']) for r in rows)):
        html += '<p><code>'+escape(f'{run} · {src} · SHA256 {sha}')+'</code></p>'
    return {ROOT/'metrics.csv':out.getvalue(), ROOT.parent/'REPORT-MOSAIC-19.html':html+'</details></main></html>\n'}

if __name__=='__main__':
    for path,content in build().items():
        if sys.argv[1:]==['--check']:
            if path.read_bytes()!=content.encode():
                raise SystemExit(f'Stale: {path.name}')
        elif not sys.argv[1:]:
            path.write_bytes(content.encode())
        else:
            raise SystemExit('usage: build.py [--check]')
