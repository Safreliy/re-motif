"""Closed-test comparisons, all derived from program-level records."""
from collections import Counter
from statistics import fmean

from .report_data import comparison, find, FAMILIES, D, checkpoint, diagnostics
from .report_pilot import (table, name, details, family_pair, fmt, percent, bytes_for,
                           PRIMARY, SECOND, BASE, METHOD, NAMES)

FAMILY = dict(local='Локальные',remote='Дальние')
SIZES = [(16,4),(32,4),(16,8)]
FINAL = [PRIMARY,SECOND,BASE]
ABLATIONS = [('B','row',16),('B','edge',16),('dilate','tile',16),
             ('deep','tile',16),('stages','tile',16)]


def sample(groups,key=PRIMARY,method='transfer',size=(16,4)):
    return family_pair(groups,key,'test',method,None,*size)


def interval(p):
    a,b = p['ci_delta']
    return f'[{fmt(a)}…{fmt(b)}]'


def verdict(p):
    return 'Порог пройден' if p['passes'] else 'Порог не пройден'


def graphic(model):
    # Actual exported placement × coefficient uses. Only one type in orange.
    w=len(model['x'][0])
    top = Counter(model['indices']).most_common(1)[0][0]
    edges,dots=[],[]
    def x(i): return 18+444*i/(w-1)
    def y(t): return 18+66*t
    for t,l in enumerate(model['layers']):
        for i,j,s,c,a,_ in l['edges']:
            hot=model['indices'][s]==top
            tone='#bb491d' if hot else '#166356'
            alpha=.96 if hot else .19
            edges.append((hot,f'<path d="M{x(i)} {y(t)}L{x(j)} {y(t+1)}" stroke="{tone}" opacity="{alpha}" stroke-width="{2 if hot else 1}"/>'))
    for t in range(len(model['layers'])+1):
        for i in range(w):
            dots.append(f'<circle cx="{x(i)}" cy="{y(t)}" r="4" fill="#153f44"/>')
    return ('<figure><svg viewBox="0 0 480 300" role="img" aria-label="Растущий шаг, реальная карта">'+
            ''.join(p for _,p in sorted(edges))+''.join(dots)+'</svg><figcaption>'+
            f'Карта local-test-00, seed 10. Терракотовым выделены вклады типа {top}, '
            f'выбранного {model["indices"].count(top)} раз. <a href="#lab">Разобрать сеть ↓</a></figcaption></figure>')


def main_results(groups,model,interpretation):
    cards,rows,examples=[],[],[]
    for a,r in zip(sample(groups),sample(groups,method='random')):
        p=comparison(r,a)
        f=FAMILY[a['family']]
        cards.append(f'''<div class="card"><div class="tag">{f} программы</div>
<div class="stat">{fmt(r['mean'])} → {fmt(a['mean'])}</div>
Снижение NMSE <b>{percent(p['relative'])}</b><br>
<span class="{'good' if p['passes'] else 'loss'}">{verdict(p)}</span></div>''')
        rows.append([f,fmt(p['control']),fmt(p['transfer']),fmt(p['delta']),interval(p),
                     percent(p['relative']),verdict(p)])
        order=sorted(a['programs'],key=lambda j:r['programs'][j]-a['programs'][j])
        for key in [order[-1],order[0]]:
            examples.append([key,'Больше всего' if key==order[-1] else 'Меньше всего',
                             fmt(r['programs'][key]),fmt(a['programs'][key]),
                             fmt(r['programs'][key]-a['programs'][key])])
    cover = f'''<div class="cover"><div><div class="tag">re-motif &nbsp; / &nbsp; Neural Mosaic II</div>
<h1>Геометрия,<br>память и дальние связи</h1>
<p class="lead">Можно ли выучить 64 числа один раз и решать новые задачи, меняя только карту из 480 бит?</p>
</div>{graphic(model)}</div><div class="grid">{''.join(cards)}</div>
<p class="note">Новый закрытый тест · случайный → обученный банк на одном графе · 32 примера · W16/L4. Меньшая ошибка лучше.</p>'''
    controls=[]
    for key in FINAL:
        for f in range(2):
            gs=[sample(groups,key,m)[f] for m in ('transfer','random','rms','shuffle','joint')]
            controls.append([name(key),FAMILY[gs[0]['family']],*[fmt(g['mean']) for g in gs]])
    free=[]
    for key,method,label in [(BASE,'independent','Свои веса B'),
                             (('dilate','tile',16),'independent','Свои веса, растущий шаг'),
                             (BASE,'mlp','MLP 16→16→16')]:
        a,b=sample(groups,key,method)
        free.append([label,fmt(a['mean']),fmt(b['mean']),a['params'],32*a['params'],a['mac']])
    test=f'''<div class="tag">01 &nbsp; / &nbsp; Подтверждение · новый test</div>
<h2>Что даёт обучение банка</h2>
<p class="lead">{interpretation}</p>
<p>Главный кандидат зафиксирован в коммите defd32d до открытия test. Он соединяет пары с шагом 1, 2, 4 и 8 и хранит два четырёхбитных индекса на размещение. Каждый выбирает одну строку матрицы из 16 типов. На всех уровнях один словарь 16 × 4. Случайный и обученный банки заморожены. Масштаб ×0,5 для каждой стороны выбран на validation из трёх значений.</p>
{table('Семья|Случайный|Обученный|Разность D|95 % ДИ для D|Снижение|Решение',rows)}
<p>NMSE делит сумму квадратов ошибок на энергию цели. Нулевой прогноз даёт 1. Для каждой семьи берём среднее по 16 новым программам и пяти банкам. D — ошибка случайного банка минус ошибка обученного. Порог требует снижения не менее 10 % от среднего случайного и положительной нижней границы интервала D.</p>
{details('Как устроены задачи и парное сравнение','''<p>Локальный учитель трижды применяет трёхточечный фильтр. Дальний сначала смешивает соседей, затем берёт два удалённых значения и центральное. Лаг равен 5, 6 или 7 при ширине 16 и удваивается при ширине 32. За пределами входа стоят нули. После каждого фильтра учитель применяет u/√(1+u²). Параметры программ скрыты от сети. Смещений нет.</p>
<p>Банк обучается на смеси из 16 + 16 других программ по 256 примеров за 600 обновлений. Для новой задачи у двух методов одинаковое начальное состояние карты, определяемое seed банка, программой и размером графа. Даём 32 примера и 200 шагов Adam. Жёсткая карта выбирает максимум логитов, в обратном проходе используется градиент мягкого выбора. Температура линейно снижается с 1 до 0,25.</p>
<p>На программу приходится 512 независимых запросов. Парный bootstrap независимо выбирает с возвращением банки и программы и берёт их декартово произведение, 20 000 повторов с PCG64(91273). Интервалы по 2,5-му и 97,5-му процентилям приблизительны при пяти банках, без поправки на множественные сравнения. Каждая семья оценивается отдельно. Выборка обучения банка фиксирована.</p>''')}
<h3>Что меняют сами коэффициенты</h3>
{table('Граф и адрес|Семья|Обученный|Случайный|По RMS|Перемешан|С нуля',controls)}
<p class="note">RMS согласован для каждого типа общего банка, который повторяется по слоям. Перемешивание независимо переставляет каждый коэффициент между типами. На дальних задачах двухиндексный банк превосходит контроль RMS на 9,55 %, ниже первичного ориентира 10 %. В последнем столбце банк и карта обучены совместно на одной новой задаче, стоимость её весов уже нельзя разделить между программами.</p>
<p>У двух индексов выигрыш сохраняется относительно RMS и перемешивания. У четырёх индексов на дальних программах случайный банк даже немного лучше обученного, 0,4133 против 0,4161. Совместное обучение заметно точнее замороженного банка на тех же 32 примерах, особенно на локальных программах.</p>
<h3>Сравнение со свободными весами</h3>
{table('Модель|Локальные|Дальние|Весов|Бит на задачу|MAC',free)}
<p class="note">Отдельные веса хранятся в FP32 для каждой задачи. Плотная MLP и растущий шаг обеспечивают доступ к удалённым входам. B при четырёх переходах охватывает лишь часть требуемых пар.</p>
<h3>Где вклад обучения наибольший и наименьший</h3>
{table('Программа|Снижение|Случайный|Обученный|D',examples)}
<p class="note">Крайние программы выбраны после оценки по среднему D пяти банков. У основного кандидата все 32 программных средних положительны. Отдельные запуски проигрывают. На remote-test-12 с seed 13 обученный банк дал 0,5827 против 0,4941 у случайного. У четырёх индексов есть проигрыш и в среднем по банкам на remote-test-08, 0,3755 против 0,3393.</p>'''
    return cover,test


def transfer(groups, interpretation):
    rows,abl,deep,compression=[],[],[],[]
    for size in SIZES:
        label='×'.join(map(str,size))
        for key in FINAL:
            for g,c in zip(sample(groups,key,size=size),sample(groups,key,'random',size)):
                p=comparison(c,g)
                rows.append([label,name(key),FAMILY[g['family']],g['map_bits'],fmt(g['mean']),
                             fmt(c['mean']),fmt(100*p['relative'],3)+" %",interval(p)])
        for i,f in enumerate(FAMILIES):
            fixed = [sample(groups,key,'matched',size)[i] for key in (BASE,PRIMARY,SECOND)]
            row,edge,tile,d,s=[sample(groups,key,'transfer',size)[i] for key in ABLATIONS]
            base,primary,second = fixed
            for key,a,b in [('Строки',row,primary),('Рёбра',edge,second),('Плитка',base,tile)]:
                p=comparison(a,b)
                abl.append([label,FAMILY[f],key,a['map_bits'],fmt(a['mean']),fmt(b['mean']),
                            fmt(p['delta']),interval(p)])
            denom=base['mean']-edge['mean']
            compression.append([label,FAMILY[f],"B",fmt(base['mean']),fmt(row['mean']),fmt(edge['mean']),
                                percent((base['mean']-row['mean'])/denom) if denom>0 else 'не определена'])
            denom=tile['mean']-second['mean']
            compression.append([label,FAMILY[f],"Растущий шаг",fmt(tile['mean']),fmt(primary['mean']),fmt(second['mean']),
                                percent((tile['mean']-primary['mean'])/denom) if denom>0 else 'не определена'])
            deep.append([label,FAMILY[f],fmt(d['mean']),fmt(s['mean']),fmt(base['mean']),
                         d['map_bits'],s['map_bits']])
    return f'''<div class="tag">05 &nbsp; / &nbsp; Подтверждение · перенос и абляции</div>
<h2>Тот же банк на другой сети</h2>
<p class="lead">{interpretation}</p>
<p>Везде использованы словари с W16/L4. Новая карта строится с нуля. При W32/L4 меняется ширина и набор входов, при W16/L8 сохраняются исходные входы и меняется только глубина. Пара 16×4 приведена для отсчёта. Первичное сравнение одно для каждой семьи, остальные вторичны.</p>
{table('W×L|Модель|Семья|Карта, бит|Обученный|Случайный|Снижение|95 % ДИ для D',rows)}
<h3>Заменить только топологию</h3>
<p>Здесь и далее все обученные банки стартовали с ×1. У финалистов это дополнительный запуск matched. В каждой строке одинаковы адресация, число весов и цена карты. Положительная разность означает преимущество растущего шага.</p>
{table('W×L|Семья|Адрес|Биты|B|Растущий шаг|B − шаг|95 % ДИ',abl)}
<h3>Сжатие внутри одного графа</h3>
{test_curve(groups)}
{table('W×L|Семья|Граф|Плитка|Строки|Рёбра|Доля выигрыша',compression)}
<p class="note">Доля равна (плитка − строки) / (плитка − рёбра) по NMSE при K16. При нулевом или отрицательном знаменателе отношение теряет смысл. Малый положительный знаменатель делает оценку нестабильной.</p>
<p>При W16/L4 строки сохраняют 76,7 % выигрыша рёбер на B в локальной семье. На дальних задачах B раздельный выбор рёбер проиграл единому индексу. На растущем шаге строки сохраняют 77,6 % локального и 70,1 % дальнего выигрыша.</p>
<h3>Связывать ли адреса двух стадий</h3>
{table('W×L|Семья|2→2→2|Раздельно|B|Вместе, бит|Раздельно, бит',deep)}
<p>У сборки и раздельных стадий идентичная разводка и по восемь коэффициентов на тип. Связывание индексов сокращает карту вдвое. На W16/L4 эти два графа дают путь только для 74 из 256 пар, B для 124. Поэтому прямое сравнение с B смешивает доступ к входам и внутреннюю структуру. Связанный вариант уступил раздельным стадиям на обеих семьях при всех трёх размерах. Преимущества по переносу у него не видно.</p>
{complete_table(groups)}'''


def test_curve(groups):
    out=[]
    for i,title in enumerate(('Локальные','Дальние')):
        svg=['<svg viewBox="0 0 500 274" font-size="13" fill="#17373a" role="img" aria-label="Цена карты и ошибка на новом тесте">']
        for n in range(5):
            y=228-50*n
            svg.append(f'<path d="M51 {y}H478" stroke="#d0d9d4"/><text x="42" y="{y+4}" text-anchor="end">{fmt(n/4,2)}</text>')
        for geo,color in [('B','#ae451a'),('dilate','#126858')]:
            points=[]
            for j,a in enumerate(('tile','row','edge')):
                key=(geo,a,16)
                g=sample(groups,key,'matched' if key in FINAL else 'transfer')[i]
                x=66+400*(g['map_bits']-240)/720
                y=228-200*g['mean']
                points.append(f'{x},{y}')
                if geo=='B':
                    svg.append(f'<text x="{x}" y="252" text-anchor="middle">{g["map_bits"]}</text>')
                dy=-9 if geo=='B' and i==1 or geo=='dilate' and i==0 else 19
                svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>'
                           f'<text x="{x}" y="{y+dy}" text-anchor="middle" fill="{color}">{fmt(g["mean"],3)}</text>')
            svg.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="2.5"/>')
        svg.append('<text x="270" y="271" text-anchor="middle">бит на карту</text></svg>')
        out.append(f'<figure class="card"><h3>{title} · NMSE</h3>{"".join(svg)}</figure>')
    return ('<div class="grid">'+''.join(out)+'</div><p class="note"><b class="loss">● Перекрытие B</b>　'
            '<b class="good">● Растущий шаг</b>　W16/L4, ×1, K16. Слева направо — плитка, строки, рёбра. '
            'Каждая точка соответствует отдельному обучению словаря.</p>')


def complete_table(groups):
    rows=[]
    for size in SIZES:
        for key in FINAL+ABLATIONS:
            for m in ('transfer','matched','random','rms','shuffle','joint','independent','mlp'):
                if key not in FINAL and m!='transfer' and not (key==ABLATIONS[2] and m=='independent'):
                    continue
                if key in FINAL and key!=BASE and m in ('independent','mlp'):
                    continue
                a,b=sample(groups,key,m,size)
                label='MLP' if m=='mlp' else name(key) if m!='independent' else NAMES[key[0]]
                rows.append(['×'.join(map(str,size)),label,METHOD.get(m,'Доп. банк'),fmt(a['scale'],1),
                             fmt(a['mean']),fmt(b['mean']),fmt(a['soft_mean']),fmt(b['soft_mean']),
                             a['map_bits'],a['params']])
    return details('Все методы и размеры на test',
                   table('W×L|Граф|Метод|Масштаб|Лок.|Дальн.|Мягк. лок.|Мягк. дальн.|Карта, бит|Весов',rows)+
                   '<p class="note">Дополнительный банк соответствует matched. Для независимых весов и MLP нет карты. MLP всегда имеет два перехода, L обозначает серию сравнения. У joint собственный банк на каждую задачу.</p>')
