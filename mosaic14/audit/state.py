"""Validate saved model diagnostics and adaptive routing counts from the raw export."""
from collections import Counter
from hashlib import sha256
import json
import re

if __package__:
    from .paired import evaluation, near, require, MAIN
else:
    from paired import evaluation, near, require, MAIN


def check_digest(root,name,record,scored=None):
    digest = record['checkpoint_sha256']
    require(re.fullmatch('[0-9a-f]{64}',digest),'invalid checkpoint hash '+name)
    snapshot = root/name/'restored.json'
    if snapshot.exists():
        saved = json.loads(snapshot.read_bytes())
        require(saved['name']==name and digest==saved['checkpoint_sha256'],
                'probe differs from restored checkpoint '+name)
    if scored is not None:
        require(digest==scored[name]['checkpoint_sha256'],'probe differs from freeze '+name)


def restored(row, run):
    cfg = json.dumps(run['config'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    require(row['config']==run['config'] and sha256(cfg).hexdigest()==row['config_sha256'],
            'restored configuration')
    require(re.fullmatch('[0-9a-f]{64}',row['checkpoint_sha256']) and
            row['seed']==run['seed'] and row['step']==run['curve'][-1]['step'] and
            row['tokens']==run['tokens'] and row['train_s']==run['seconds'],'restored identity')
    before, after = run['docs'], row['restored']['docs']
    require([(d['id'],d['n_tokens']) for d in before]==[(d['id'],d['n_tokens']) for d in after],
            'restored articles')
    evaluation(row['restored'])
    near(row['dev_before'],run['ppl'])
    near(row['dev_after'],row['restored']['ppl'])
    error = max(abs(a['nll_sum']-b['nll_sum']) for a,b in zip(before,after))
    near(error,row['max_doc_delta_nll'])
    require(row['exact']==(before==after),'restored exact flag')
    return error


def possible_counts(initial, final, switches, boundaries, steps, address):
    """Possible visits to one address over all schedules with the logged switch count."""
    states = {(initial, 0, 0)}
    last = 0
    for point in boundaries:
        updated = set()
        for current, changes, visits in states:
            visits += (point-last) * (current == address)
            updated.add((current, changes, visits))
            if changes < switches:
                updated.add((current ^ 1, changes + 1, visits))
        last, states = point, updated
    return {n + (steps-last)*(current == address)
            for current, changes, n in states if current == final and changes == switches}


def balanced_history(switches, initial, final, decisions):
    """One minority address moves among three layers. Switch counts are vertex degrees."""
    require(len(switches)==3 and all(type(v) is int and v>=0 for v in switches),
            'C balanced counts')
    total = sum(switches)
    # A move changes two layers. With three vertices all nonisolated vertices
    # of a loopless multigraph are connected. Euler trail parity fixes its ends.
    require(total%2==0 and max(switches)<=total//2<=decisions and
            (not total or switches[initial]>0) and
            all(v%2==((i==initial) != (i==final)) for i,v in enumerate(switches)),
            'C balanced history')


def routing(start,end):
    initial, g = start['graph'],end['graph']
    routes = g['routes']
    steps = end['step']
    require(g['steps']==steps and routes==end['routes'] and
            g['candidates']==initial['candidates'] and g['mode']==initial['mode'],'C graph')
    require(len(routes)==len(g['candidates'])==len(initial['routes'])==len(g['switches'])==6,
            'C layers')
    for field in ('warmup','interval','freeze'):
        require(g[field] == initial[field], 'C schedule')
    boundaries = range(g['warmup'],min(steps,g['freeze']),g['interval'])
    decisions = len(boundaries)
    if g['mode']=='fixed':
        decisions = 0
    for prior,active,allowed,count in zip(initial['routes'],routes,g['candidates'],g['switches']):
        require(active[0] in allowed[:2] and active[1:]==allowed[2:],'C route')
        require(0<=count<=decisions and count%2==int(prior!=active),'C switches')
    live = Counter(v for layer in routes for v in layer)
    require(g['live_calls']==[live[i] for i in range(8)] and g['unused']==8-len(live),'C live')
    freq = g['train_calls']
    require(len(freq)==8 and all(v>=0 for v in freq),'C counts')
    for i in (0,4):
        require(freq[i]+freq[i+1]==3*steps and freq[i+2]==freq[i+3]==3*steps,'C call budget')
        if g['mode'] == 'slow':
            totals = {0}
            for prior, active, allowed, count in zip(initial['routes'], routes, g['candidates'], g['switches']):
                if allowed[0] != i:
                    continue
                counts = possible_counts(prior[0], active[0], count, boundaries, steps, i)
                totals = {a+b for a in totals for b in counts}
            require(freq[i] in totals, 'C impossible switch history')
        if g['mode']=='balanced':
            layers = [j for j,c in enumerate(g['candidates']) if c[0]==i]
            before = [initial['routes'][j][0] for j in layers]
            after = [routes[j][0] for j in layers]
            require(before.count(i+1)==after.count(i+1)==1,'C balanced quota')
            balanced_history([g['switches'][j] for j in layers],
                             before.index(i+1),after.index(i+1),decisions)
    if g['mode'] in ('fixed','balanced'):
        require(freq==[steps*n for n in initial['live_calls']] and
                initial['live_calls']==g['live_calls'],'C frequencies')
    return [decisions,sum(g['switches']),','.join(str(v[0]) for v in routes),
            ', '.join(str(i) for i in range(8) if not live[i]) or '—',*[freq[i] for i in (0,1,4,5)]]


def route_pairs(data, graphs, table):
    rows = []
    grid = (1024,2048,3072,4096)
    for seed in MAIN:
        slow, fixed = (f'c_{mode}_{seed}' for mode in ('slow','fixed'))
        if slow not in graphs or fixed not in graphs:
            continue
        a,b = data[slow],data[fixed]
        for name,mode in ((slow,'slow'),(fixed,'fixed')):
            run = data[name]
            require(run['seed']==seed and not run['wall'] and run['seq']==256
                    and graphs[name]['mode']==mode and run['config']['lr']==.0015
                    and [(p['step'],p['tokens']) for p in run['curve']]==[(s,s*8192) for s in grid],
                    'C paired schedule '+name)
        require(a['data']==b['data'] and [(d['id'],d['n_tokens']) for d in a['docs']]==
                [(d['id'],d['n_tokens']) for d in b['docs']], 'C paired dev')
        g = graphs[slow]
        inactive = [str(i) for i,n in enumerate(g['live_calls']) if not n]
        delta = [f"{100*(x['ppl']/y['ppl']-1):+.3f}" for x,y in zip(a['curve'],b['curve'])]
        timed = graphs.get('wall_'+slow)
        changed = '—'
        if timed is not None:
            require(timed['mode']=='slow' and g['candidates']==timed['candidates']
                    and len(g['routes'])==len(timed['routes'])==6,'C paired routes')
            changed = sum(a[0]!=b[0] for a,b in zip(g['routes'],timed['routes']))
        rows.append([seed, sum(g['switches']), 8-len(inactive), ', '.join(inactive) or '—', changed, *delta])
    if not rows:
        return ''
    return ('<h3>C · Маршруты и качество при равных токенах</h3>'
            '<p>Показаны смены адресов за всё обучение и активные адреса в конце у slow. '
            'Столбец «Другой адрес за 48 с» показывает, в скольких из шести слоёв конечный выбор '
            'первой стадии slow изменился при переходе к бюджету по времени на том же seed. '
            'Прочерк означает, что второй запуск пока недоступен. '
            'В последних четырёх столбцах положительное число означает более высокую dev PPL у slow '
            'относительно fixed на том же шаге и seed. Конечная карта не показывает, какие адреса '
            'использовались на каждом раннем шаге. Причину различий в качестве по этой таблице установить нельзя.</p>'
            + table(['Seed','Смен','Активно из 8','Выпали','Другой адрес за 48 с',*[f'Шаг {s}, %' for s in grid]],rows))


def state_section(root,data,table):
    saved, maps, graphs = [], [], {}
    main101 = []
    for name,run in sorted(data.items()):
        path = root/name/'restored.json'
        if path.exists():
            record = json.loads(path.read_bytes())
            require(record['name']==name,'restored name')
            delta = restored(record,run)
            if run['seed']==101 and not run['wall'] and run['seq']==256 and not name.startswith('extra_'):
                main101.append(record)
            saved.append([name,len(run['docs']),f"{run['ppl']:.5f}",f"{record['dev_after']:.5f}",
                          f'{delta:.6g}','да' if record['exact'] else 'нет'])
        if run['config']['model']['kind']=='adaptive':
            lines = (root/name/'metrics.jsonl').read_bytes().splitlines()
            end = json.loads(lines[-1])
            maps.append([name,*routing(json.loads(lines[0]),end)])
            graphs[name] = end['graph']
    html = ''
    if maps:
        html += route_pairs(data, graphs, table)
        html += """<h3>C · Какие адреса остались в работе</h3>
<p>В каждом слое первая стадия выбирает один из двух адресов. Вторая всегда использует
оба своих адреса. В таблице указаны шесть конечных выборов первой стадии по порядку слоёв.
Последние четыре столбца показывают число вызовов за всё обучение по адресам 0, 1, 4 и 5.
Адрес, отсутствующий в конце, мог участвовать в ранних обновлениях.</p>"""
        indexed = {r[0]:r for r in maps}
        keys = ['c_slow_197_0.0015','c_slow_197_0.003']
        if all(k in indexed and indexed[k][4]=='0, 5' for k in keys):
            html += '<p>На seed 197 при обеих ставках все слои первой стадии в каждой группе пришли к одному выбору. В конце используются шесть из восьми адресов. Банк хранит все восемь.</p>'
        html += '<p>Для slow проверено, что зарегистрированные частоты достижимы при заданных моментах выбора, числе смен и конечной карте. Несколько историй выбора могут давать одни и те же частоты.</p>'
        html += table(['Запуск','Решений','Смен','Первая стадия','Неактивны','0','1','4','5'],maps)
    if saved:
        html += """<h3>Восстановление из сохранённых весов</h3>
<p>Оператор загрузил конечное состояние в новую модель и повторил оценку на dev.
Сверены конфигурация, шаг и число целей. В таблице приведён максимум абсолютного
расхождения сумм NLL по статьям. Совпадение относится только к проверенным запускам.</p>"""
        if main101:
            count = len(main101)
            docs = sum(len(r['restored']['docs']) for r in main101)
            exact = sum(r['exact'] for r in main101)
            size = sum(r['bytes'] for r in main101)
            html += (f'<p>При равных токенах на seed 101 проверено {count} состояний d256 '
                     f'({docs} записей по статьям). Полное совпадение у {exact} из {count}. '
                     f'Суммарный размер файлов с состоянием обучения по журналам оператора '
                     f'составил {size:,} байт.</p>').replace(',', ' ')
        html += table(['Запуск','Статьи','PPL до','PPL после','Макс. |Δ|','Точное совпадение'],saved)
    return html
