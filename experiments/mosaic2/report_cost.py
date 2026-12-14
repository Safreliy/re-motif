"""Training and inference records. Display measured GPU times, not operation proxies."""
import json
from statistics import median

from .report_data import D, diagnostics, checkpoint, require
from .report_pilot import name, table, details, fmt, bytes_for, METHOD, PRIMARY, BASE, SECOND, NAMES
from .report_results import FINAL, ABLATIONS, FAMILY, sample, SIZES


def cost(groups):
    cases = FINAL+ABLATIONS
    prices,train,diag,paths=[],[],[],[]
    for key in cases:
        g=sample(groups,key)[0]
        prices.append([name(key),g['params'],g['bank_bits'],g['map_bits'],
                       *[bytes_for(g,n) for n in (1,16,100)]])
    for size in SIZES:
        for key in FINAL:
            g=sample(groups,key,size=size)[0]
            batch=[row[0] for row in g['grid']]
            src=[checkpoint(r['source']) for r in batch]
            train.append(['×'.join(map(str,size)),name(key),g['map_bits'],
                          fmt(median(r['seconds'] for r in src),3),
                          fmt(median(r['peak_bytes'] for r in src)/2**20,2),
                          fmt(median(r['seconds'] for r in batch),3),
                          fmt(median(r['peak_bytes'] for r in batch)/2**20,2)])
    for key in FINAL:
        for method in ('transfer','random'):
            for g in sample(groups,key,method):
                v,s,d=zip(*diagnostics(g))
                show=lambda numbers:' / '.join(fmt(x,3) for x in numbers)
                diag.append([name(key),METHOD[method],FAMILY[g['family']],fmt(g['mean']),
                             fmt(g['soft_mean']),show(v),show([100*x for x in s]),
                             show([1e6*x for x in d])])
    for r in json.loads((D/'audit_paths.json').read_text()):
        missing=[sum(v>0 for k,v in r['missing'].items() if k.startswith(f+'-test'))
                 for f in ['local','remote']]
        paths.append([NAMES[r['geometry']],f"{r['W']}×{r['L']}",r['layout_seed'],
                      f"{r['reach']}/{r['W']**2}",*missing])
    bench={}
    for r in map(json.loads,(D/'raw/bench/bench.jsonl').read_text().splitlines()):
        key=(r['geometry'],r['address'],r['k'])
        ref=sample(groups,key,r['method'],(r['W'],r['L']))[0]['grid'][0][0]
        require(ref['checkpoint']==r['checkpoint'] and abs(ref['nmse']-r['measured_nmse'])<1e-5,
                'Benchmark predictions')
        require(median(r['times_us'])==r['median_us'],'Timing mismatch')
        bench[r['W'],r['L'],key,r['method'],r['engine'],r['batch']]=r
    require(len(bench)==126,'Missing GPU timing')
    times=[]
    for w,l in SIZES:
        for key,m in ([(k,'transfer') for k in cases]+
                      [(BASE,'independent'),(ABLATIONS[2],'independent'),(BASE,'mlp')]):
            label=name(key) if m=='transfer' else ('MLP' if m=='mlp' else NAMES[key[0]]+' · свои веса')
            for mode in (['dense'] if m=='mlp' else ['dense','decode']):
                a,b=[bench[w,l,key,m,mode,n] for n in (1,512)]
                times.append([f'{w}×{l}',label,'Готовые' if mode=='dense' else 'Сборка',
                              a['mac'],a['dense_mac'],fmt(a['median_us'],2),fmt(b['median_us'],2),
                              fmt(b['peak_bytes']/2**20,2),fmt(b['extra_bytes']/1024,1)])
    th='W×L|Сеть|Матрицы|Граф MAC|Ядро MAC|1, мкс|512, мкс|Пик, МиБ|Δ, КиБ'
    return f'''<div class="tag">06 &nbsp; / &nbsp; Ресурсы и диагностика</div>
<h2>Короткая карта, плотное вычисление</h2>
<p class="lead">Основной кандидат занимает 328 байт для одной задачи и 1 228 байт для 16 задач. На RTX 5070 Ti один вызов при W16/L4 с заранее собранными матрицами занял 58,70 мкс. С декодированием карты — 191,11 мкс, у компактной MLP — 29,36 мкс.</p>
{table('W16/L4|Весов|Банк, бит|Карта, бит|1 задача, Б|16 задач, Б|100 задач, Б',prices)}
<p>Адресация строками при W16/L4 требует 120 категориальных выборов, то есть 1 920 обучаемых логитов для K16. После фиксации остаются только индексы. Для B с правками к 90 выборам типа добавлены 30 выборов позиции из восьми, всего 1 680 логитов. Формы, маршруты растущего шага и пропуски выбраны правилом графа и не адаптируются на программе. Определение графа входит в общий заголовок M2.</p>
<h3>Инференс на одной сети</h3>
{table(th,[r for r in times if r[0]=='16×4' and r[1] in (name(PRIMARY),name(SECOND),name(BASE),'MLP')])}
<p class="note">Вход уже на GPU. Столбцы 1 и 512 — микросекунды на вызов для соответствующего числа строк, FP32. Медиана 11 серий по 50 вызовов после 30 прогревов, синхронизация раз в серию. Память для 512 строк — пик общих выделений PyTorch и прирост сверх исходного состояния. Одна карта local-test-00, seed 10.</p>
{details('Все 126 измерений, включая перенос',table(th,times))}
<p>В режиме сборки веса выбираются по индексам int64 на GPU и заново складываются в плотную матрицу. Для независимых весов остаётся только сборка. В другом режиме матрицы с нормировкой подготовлены заранее. В графе учитываются все отдельные вклады. Плотное ядро умножает и нулевые элементы, в том числе 1 024 MAC вместо 240 на B и 1 920 на двухстадийных вариантах. Активации, нормировка и сборка в MAC не включены.</p>
<h3>Обучение банка и новой карты</h3>
{table('W×L|Граф|Карта, бит|Банк, с|Пик, МиБ|Адаптация, с|Пик, МиБ',train)}
<p class="note">Медианы по пяти seed. Один пакет объединяет 32 программы обеих семей. Слева 600 шагов на source W16/L4, справа 200 шагов адаптации. Повторённое время одного банка при переносе платится один раз.</p>
<h3>Где теряется точность</h3>
<p>Для главной пары на локальных программах мягкий выбор снижает ошибку обученного банка с 0,1880 до 0,1308. Мягкая смесь требует логитов и вычисления всех вариантов. Сравнение при фиксированных битах использует только жёсткую карту.</p>
{details('Жёсткая и мягкая NMSE, дисперсии и насыщение',table('Сеть|Банк|Семья|Жёсткая|Мягкая|Var(h)|Насыщено, %|Var(∇h) × 10⁶',diag)+
'<p class="note">W16/L4, значения через косую черту идут по слоям от входа. На 32 примерах адаптации считаем дисперсию активаций после tanh, долю |h| &gt; 0,95 и дисперсию градиентов суммы NMSE программ по h. Дисперсии сначала вычислены внутри программы, затем усреднены. Обе NMSE измерены на запросах.</p>')}
<p>Растущий шаг при W32/L4 охватывает 951 пару из 1 024 и все зависимости учителей. Ухудшение на дальних программах при удвоении ширины нельзя объяснить отсутствием пути. Напротив, при W16/L4 у B для каждой дальней программы отсутствует как минимум один необходимый путь.</p>
{details('Сколько программ требуют отсутствующих путей',table('Граф|W×L|Seed графа|Доступно пар|Локальных из 16|Дальних из 16',paths)+
'<p class="note">Сопоставлены фактические пути и отклики учителя на единичный импульс. Для графов только из пилота это структурная диагностика на программах test, без подгонки карт и измерения test NMSE.</p>')}'''
