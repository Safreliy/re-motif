"""Validation tables and SVG rate–distortion plots."""
from html import escape
from statistics import fmean

from .report_data import FAMILIES, find, reach

NAMES = dict(B='Перекрытие B', A='Шахматный сдвиг', dilate='Растущий шаг', bridge='Мосты',
             perm='Перестановка', skip='Пропуск', tri='3→3', rect='2→3 и 3→2',
             fork='1→2 и 2→1', mix='Смесь 2→2 и 3→3', deep='2→2→2', stages='Две стадии')
ADDR = dict(tile='плитка',row='строки',edge='рёбра',patch='правки')
METHOD = dict(transfer='Обученный',random='Случайный',rms='По RMS',shuffle='Перемешан',
              independent='Свои веса',joint='С нуля',mlp='MLP')
PRIMARY = ('dilate','row',16)
SECOND = ('dilate','edge',16)
BASE = ('B','tile',16)
AXES = ['B','A','dilate','bridge','perm','skip','tri','rect','fork','mix','deep','stages']


def fmt(x,d=4):
    return f'{x:.{d}f}'.replace('.',',').replace('-','−')


def percent(x):
    return fmt(100*x,1)+' %'


def name(key):
    geo,address,k = key
    return f'{NAMES.get(geo,geo)} · {ADDR.get(address,address)} {k}'


def table(header, rows):
    def line(row, tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(s))}</{tag}>' for s in row)+'</tr>'
    return ('<div class="scroll"><table><thead>'+line(header.split('|'),'th')+'</thead><tbody>'+
            ''.join(line(r,'td') for r in rows)+'</tbody></table></div>')


def details(label, content):
    return f'<details><summary>{label}</summary>{content}</details>'


def family_pair(groups,key,phase='val',method='transfer',scale=1.,w=16,l=4):
    geo,addr,k = key
    return [find(groups,phase=phase,geometry=geo,address=addr,k=k,W=w,L=l,method=method,
                 family=f,**({} if scale is None else dict(scale=scale))) for f in FAMILIES]


def costs(g):
    return [g['map_bits'],g['bank_bits'],g['params'],g['mac']]


def bytes_for(g,n):
    return 12+(g['bank_bits']+n*g['map_bits']+7)//8


def xy(pairs, i):
    """Separate y ranges so that small differences on the remote panel are legible."""
    points = [(g[i]['map_bits'],g[i]['mean'],g[i]['address'],g[i]['k']) for g in pairs]
    lo,hi = ((0,.45) if i==0 else (.92,1.04))
    assert all(lo<=v<=hi for _,v,_,_ in points)
    def x(b): return 66+(b-240)/720*405
    def y(v): return 236-(v-lo)/(hi-lo)*211
    svg = ['<svg viewBox="0 0 510 285" role="img" aria-label="NMSE в зависимости от бит карты B" font-size="13" fill="#233538">']
    for j in range(4):
        v = lo+j*(hi-lo)/3
        svg.append(f'<text x="54" y="{y(v)+4}" text-anchor="end">{fmt(v,2)}</text>'
                   f'<path d="M66 {y(v)}H480" stroke="#d0d9d4"/>')
    for b in (240,480,960):
        svg.append(f'<text text-anchor="middle" x="{x(b)}" y="258">{b}</text>')
    svg.append('<text x="275" y="281" text-anchor="middle">бит на карту</text>')
    for mode,color,mark in [('tile','#156e62','circle'),('row','#b74419','square'),
                            ('edge','#3f4a93','diamond'),('patch','#845280','cross')]:
        series = sorted((b,v,k) for b,v,a,k in points if a==mode)
        coords = ' '.join(f'{x(b)},{y(v)}' for b,v,k in series)
        svg.append(f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="2"/>')
        shape = dict(circle='<circle r="5"/>',square='<rect x="-5" y="-5" width="10" height="10"/>',
                     diamond='<path d="M0 -6L6 0L0 6L-6 0Z"/>',
                     cross='<path d="M-6 0H6M0 -6V6" stroke="currentColor" stroke-width="3"/>')[mark]
        for b,v,k in series:
            svg.append(f'<g transform="translate({x(b)} {y(v)})" color="{color}" fill="{color}">'
                       f'<title>{ADDR[mode]} K{k} · {b} бит · {fmt(v)}</title>{shape}</g>')
    return ''.join(svg)+'</svg>'


def pilot(groups, models, old):
    rows = []
    for geo in AXES:
        key = geo,'tile',16
        a,b = family_pair(groups,key)
        m = models[key+(16,4,'local')]
        rows.append([NAMES[geo],fmt(a['mean']),fmt(b['mean']),fmt((a['mean']+b['mean'])/2),
                     percent(reach(m)),len(m['layers']),*costs(a)])
    scale_rows = []
    for key in (BASE,PRIMARY,SECOND):
        for method in ('transfer','random'):
            values = [fmean(g['mean'] for g in family_pair(groups,key,method=method,scale=s))
                      for s in (.25,.5,1.)]
            scale_rows.append([name(key),METHOD[method],*map(fmt,values)])
    combos = []
    for key in (PRIMARY,SECOND):
        a,b = family_pair(groups,key)
        combos.append([name(key),fmt(a['mean']),fmt(b['mean']),fmt((a['mean']+b['mean'])/2),*costs(a)])
    return f'''<div class="tag pilot">03 &nbsp; / &nbsp; Разведка · validation</div>
<h2>Геометрия меняет доступ к данным</h2>
<p>Сначала мы воспроизвели старый тест e54ede2. На 32 примерах B16 дала {fmt(old['transfer'],6)}, случайный банк ×0,5 дал {fmt(old['half'],6)}. Это отдельный контроль кода. Все таблицы этого раздела построены на новой выборке validation.</p>
<p>На каждой оси меняли одну часть конструкции. Здесь W16, L4, единый индекс из 16 вариантов на размещение, начальный масштаб ×1. Балл усредняет две семьи поровну. На семью приходятся восемь программ и два банка. Чем меньше NMSE, тем лучше.</p>
{table('Граф|Локальные|Дальние|Балл|Охват|tanh|Карта, бит|Банк, бит|Весов|MAC',rows)}
<p class="note">Охват — доля достижимых пар вход–выход в одной показанной раскладке. В столбце tanh указано число последовательных переходов. MAC считает взвешенные рёбра, включая совпадающие. Пропуск прибавляет 48 фиксированных сложений при W16/L4.</p>
<div class="grid"><div class="card"><h3>Форма</h3><p>Запись p→q означает p входов и q выходов. Смешанный граф W16/L4 содержит 32 плитки 2→2 и 14 плиток 3→3. В развилках и слияниях число весов на размещение меньше, поэтому при близком числе связей карте нужно больше адресов.</p></div>
<div class="card"><h3>Внутренняя глубина</h3><p>В 2→2→2 средние два нейрона принадлежат одной сборке. На четырёх переходах помещаются две сборки по глубине. Стадии используют тот же граф и банк с отдельным выбором каждой половины. Это удваивает карту со 120 до 240 бит и снижает локальную ошибку.</p></div>
<div class="card"><h3>Дальность</h3><p>Растущий шаг соединяет пары на расстояниях 1, 2, 4, 8 по кольцу. В мостах две из пятнадцати входных пар каждого слоя меняются местами через полширины. Случайная перестановка меняет порядок всех пар, сохраняя степени. Раскладка привязана к seed банка.</p></div></div>
<h3>Два сочетания и выбор масштаба</h3>
<p>По среднему баллу среди альтернатив B выиграл растущий шаг. Для него проверили лучшие способы адресации B до 480 и 960 бит. До подбора масштаба получились следующие значения.</p>
{table('Сочетание|Локальные|Дальние|Балл|Карта, бит|Банк, бит|Весов|MAC',combos)}
<p>Каждой стороне дали три попытки на тех же программах. Для всех шести строк минимум пришёлся на ×0,5. Эти данные использованы для выбора и исключены из подтверждающего теста.</p>
{table('Конструкция|Банк|×0,25|×0,5|×1',scale_rows)}'''


def rates(groups):
    pairs = [family_pair(groups,('B',a,k)) for a,ks in
             [('tile',[16,256]),('row',[4,16,256]),('edge',[2,4,16]),('patch',[16])] for k in ks]
    rows = []
    for a,b in sorted(pairs,key=lambda pair:pair[0]['map_bits']):
        rows.append([ADDR[a['address']],a['k'],fmt(a['mean']),fmt(b['mean']),a['map_bits'],
                     a['bank_bits'],*[bytes_for(a,n) for n in (1,16,100)]])
    base,row,edge = [family_pair(groups,('B',a,16))[0]['mean'] for a in ('tile','row','edge')]
    return f'''<div class="tag pilot">04 &nbsp; / &nbsp; Адресация · validation</div>
<h2>Сколько стоит независимость рёбер</h2>
<p class="lead">На локальной validation два индекса строк вернули {percent((base-row)/(base-edge))} выигрыша четырёх индексов рёбер при половине цены их карты. Все три банка содержали 16 типов.</p>
<p>Базовый B содержит 15 размещений на слой, всего 60. Адрес выбирает либо всю плитку, либо строку для одного получателя, либо коэффициент отдельного ребра. В каждом случае положение коэффициента в матрице фиксировано. В правках к 60 индексам добавлены 30 замен и по 3 бита выбора одного из восьми рёбер. Итого 240 + 120 + 90 = 450 бит.</p>
<div class="grid"><figure class="card"><h3>Локальные · NMSE</h3>{xy(pairs,0)}</figure><figure class="card"><h3>Дальние · NMSE</h3>{xy(pairs,1)}</figure></div>
<p><span class="good">● Плитка</span>　<span class="loss">■ Строки</span>　<span style="color:#3f4a93">◆ Рёбра</span>　<span style="color:#845280">✚ Правки</span></p>
<p class="note">Шкалы по вертикали разные. Точки соединены только внутри способа адресации. При движении по линии меняется K и вместе с ним размер банка. Для единого индекса при 960 битах потребовалось бы K = 65 536. Эту точку пропустили из-за размера банка и логитов. На дальних программах B не располагает всеми нужными путями.</p>
{table('Адрес|K|Локальные|Дальние|Карта, бит|Банк, бит|1 задача, Б|16 задач, Б|100 задач, Б',rows)}
<p>Для одной цены карты существенна и цена словаря. В частности, плитка K256 и строки K16 обходятся в 480 бит на задачу, но словарь плиток в 16 раз больше. Для N задач размер файла M2 в байтах равен 12 + ⌈(банк в битах + N × карта в битах) / 8⌉. В заголовок входят размеры, тип графа и адресации, seed разводки, версия, разрядность индекса и число задач.</p>'''
