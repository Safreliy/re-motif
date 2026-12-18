"""Controlled width sweep. Validate references independently of model code."""
import json
from math import log, exp
from .ledger import read, score
from .chart import plot
from .maps import check

WIDTHS = (512,640,768,896,1024,1536)


def per_token(w):
    return 6*(4096*1024+12*(4*1024**2+513*1024+3*w*1024))


def estimate(start,end,x,a,b):
    if not start <= x <= end or start >= end:
        raise ValueError('Budget outside measured interval')
    return exp(log(a)+(log(b)-log(a))*(x-start)/(end-start))


def sweep(root,records):
    indexed = {r['run']:r for r in records if r['status']=='complete'}
    if not all(f'w{w}g05' in indexed for w in WIDTHS):
        return []
    rows = []
    paired = None
    for w in WIDTHS:
        run = f'w{w}g05'
        p = root/run
        r = indexed[run]
        meta = read(p/'meta.json')
        signature = [meta[k] for k in ('init_rest_sha256','stream_sha256','files')]
        if paired is not None and paired != signature:
            raise ValueError('Unpaired sweep')
        paired = signature
        info = read(p/'ffn.json')
        check(info)
        k = w//128
        if (r['params']!=73425920 or r['tokens']!=16777216 or r['dev_tokens']!=321863
                or r['seed']!=180701 or r['lr']!=.0005 or r['ffn_lr'] is not None or r['graph']
                or r['variant']!=f'width_bank:w{w}' or info['width']!=w or info['tile']!=128
                or info['active_bank']!=18874368 or info['counts']!=[48]*3):
            raise ValueError(run)
        for t,refs in enumerate(ref for layer in info['maps'] for ref in layer):
            if refs!=[(t+(t//48)*(1+j*(k+1)))%48 for j in range(3)]:
                raise ValueError('Unexpected physical references '+run)
        times = {m['step']:m['seconds'] for m in map(json.loads,(p/'metrics.jsonl').read_text().splitlines())}
        dev = read(p/'dev_1024.json')
        if dev['tokens']!=321863 or times[2048]!=r['seconds']:
            raise ValueError('Unmatched curve')
        rows.append(dict(run=run,width=w,seconds=r['seconds'],ppl=r['dev_ppl'],tok_s=r['tok_s'],
                         cost=per_token(w)*r['tokens'],mid_time=times[1024],mid_ppl=score(dev)))
    for row in rows:
        for axis in ['seconds','cost']:
            cap = min(v[axis] for v in rows)
            start = row['mid_time'] if axis=='seconds' else row['cost']/2
            row[axis+'_ppl'] = estimate(start,row[axis],cap,row['mid_ppl'],row['ppl'])
    return rows


def render(root,records,table):
    rows = sweep(root,records)
    if not rows:
        return ''
    sec = rows[0]['seconds']
    flop = rows[0]['cost']/1e15
    a,b = rows[1:3]
    midway = estimate(b['mid_time'],b['seconds'],a['seconds'],b['mid_ppl'],b['ppl'])
    return (f'<h2>C · Шесть ширин на одном бюджете весов</h2>'
            '<p>Пилоты по 2048 шагов с LR 0,0005 и seed 180701. Совпадают хеши файлов, потока '
            'и начальных параметров за пределами FFN. У каждой роли 48 фрагментов с 128 каналами. '
            'Проверены все индексы и кратности. При частичном повторе вторые обращения приходятся на поздние слои.</p>'
            '<p class="flow">512 каналов без повторов дали лучшую PPL и максимальную скорость в этой сетке. '
            'При ширине 512 порядок инициализации и сборка весов соответствуют банку. '
            'Основной плотный контроль narrow проверяется отдельно.</p>'
            + table(['Ширина','Фрагм./слой','Кратность','Целей/с','Время, с','PPL за 2048',
                     f'PPL за {sec:.2f} с',f'PPL за {flop:.3f} PFLOP'],
                    [[r['width'],r['width']//128,r['width']/512,round(r['tok_s']),f'{r["seconds"]:.2f}',
                      f'{r["ppl"]:.3f}',*[f'{r[k]:.3f}'+(' *' if i else '') for k in ('seconds_ppl','cost_ppl')]]
                     for i,r in enumerate(rows)])
            +'<p>* Интерполяция NLL между 1024 и 2048 шагами до бюджета ширины 512. '
             'У контрольной точки взят фактический результат.</p>'
            +plot({'2048 шагов':[(r['width'],r['ppl']) for r in rows]},'Ширина FFN')
            +plot({'Скорость обучения':[(r['width'],r['tok_s']/1000) for r in rows]},'Ширина FFN',
                  ylabel='тыс. целей/с ↑')
            +f'<p>Среди промежуточных ширин 768 лидирует по целям. Для проверки B выбрали 640, '
             f'поскольку на общем времени трёх промежуточных ширин ({a["seconds"]:.3f} с) '
             f'у 640 измерено {a["ppl"]:.3f}, у 768 оценено {midway:.3f}. '
             f'Этот порядок чувствителен к интерполяции. Для 768 последние {b["seconds"]-a["seconds"]:.3f} с '
             'восстановлены по среднему наклону за всю вторую половину обучения.</p>')


def controls(root,records,table):
    data = {r['run']:r for r in records if r['status']=='complete'}
    pairs = [('np05','w512g05','narrow',512),('mp05','w1024g05','bank:matrix',1024)]
    out = []
    for base,frag,variant,width in pairs:
        if not {base,frag}<=data.keys():
            continue
        a,b = data[base],data[frag]
        meta = [read(root/name/'meta.json') for name in (base,frag)]
        if any(meta[0][k]!=meta[1][k] for k in ('files','stream_sha256','init_rest_sha256')):
            raise ValueError('Unpaired '+base)
        if (a['variant']!=variant or any(r['seed']!=180701 or r['lr']!=.0005 or r['steps']!=2048
                or r['graph'] or r['params']!=73425920 or r['ffn_lr'] is not None for r in (a,b))):
            raise ValueError('Wrong control '+base)
        out.append(f'<h3>Контроли ширины {width}</h3>')
        if width==512:
            out.append('<p>Оба варианта плотные. У np05 каждый слой хранит готовые матрицы GU и D. '
                       'У w512g05 каждый слой получает четыре уникальных фрагмента каждой роли. '
                       'Они выбираются через index_select, G и U объединяются перед проекцией. '
                       'Нормальные распределения инициализации одинаковы, однако np05 инициализируется по слоям, '
                       'а w512g05 по ролям. При одном seed значения FFN различаются. После переноса весов '
                       'на CPU при d=16 в FP64 выходы и градиенты всех 12 FFN совпали в пределах 10⁻¹². '
                       'Разница пилотов не измеряет эффект повторного использования.</p>')
        else:
            out.append('<p>Каждая матрица используется дважды. У mp05 сдвиги G, U, D равны '
                       '0, 1, 2 целым матрицам, у w1024g05 — 1, 10, 19 фрагментам. '
                       'Одновременно с гранулярностью меняются сочетания троек.</p>')
        out.append(table(['ID','Вариант','PPL за 2048','Время, с','Целей/с','Пик, GiB'],
                         [[r['run'],r['variant'],f'{r["dev_ppl"]:.4f}',f'{r["seconds"]:.2f}',
                           round(r['tok_s']),f'{r["peak_bytes"]/2**30:.3f}'] for r in (a,b)]))
        folder = root/frag
        mid = next(r for r in map(json.loads,(folder/'metrics.jsonl').read_text().splitlines())
                   if r['step']==1024)
        predicted = estimate(mid['seconds'],b['seconds'],a['seconds'],
                             score(read(folder/'dev_1024.json')),b['dev_ppl'])
        out.append(f'<p>Вторая реализация при равных целях дала '
                   f'{100*(b["dev_ppl"]/a["dev_ppl"]-1):+.3f}% по PPL при '
                   f'{100*(b["seconds"]/a["seconds"]-1):+.3f}% времени. '
                   f'На отметке {a["seconds"]:.3f} с её PPL по интерполяции составила '
                   f'{predicted:.4f} ({100*(predicted/a["dev_ppl"]-1):+.3f}% относительно {base}).</p>')
        if width == 512:
            out.append('<p>Разрыв между двумя плотными реализациями при равном числе целей '
                       'больше разрыва между ширинами 640 и 768. По одному seed нельзя '
                       'отделить вклад инициализации от влияния реализации.</p>')
    return ''.join(out)


def cross_checks(root,records,table):
    data = {r['run']:r for r in records if r['status']=='complete'}
    out = []
    for reference,target in [('w640g05','w640_untied'),('w512g05','w640_gate'),('w512_gate','w640_gate')]:
        if not {reference,target}<=data.keys():
            continue
        a,b = data[reference],data[target]
        ma,mb = [read(root/n/'meta.json') for n in (reference,target)]
        if any(ma[k]!=mb[k] for k in ('init_rest_sha256','stream_sha256','files')):
            raise ValueError('Unpaired '+target)
        if any(r['steps']!=2048 or r['seed']!=180701 or r['lr']!=.0005 or r['ffn_lr'] is not None
               or r['target_seconds'] or r['graph'] or r['probe_a'] for r in (a,b)):
            raise ValueError('Unexpected budget '+reference)
        cap = min(a['seconds'],b['seconds'])
        def value(r):
            if r['seconds']==cap:
                return r['dev_ppl']
            folder = root/r['run']
            mid = next(t['seconds'] for t in map(json.loads,(folder/'metrics.jsonl').read_text().splitlines())
                       if t['step']==1024)
            return estimate(mid,r['seconds'],cap,score(read(folder/'dev_1024.json')),r['dev_ppl'])
        if target=='w640_untied':
            info = read(root/target/'ffn.json')
            if (info['counts']!=[60]*3 or info['width']!=640 or b['params']-a['params']!=4718592
                    or any(i!=1 for counts in info['refs'].values() for i in counts)):
                raise ValueError('Expected private copies')
            a,b = b,a
            out.append('<h3>Что дают общие веса при фиксированной ширине 640?</h3>'
                       '<p>В развязанном контроле каждая ссылка получает собственную обучаемую копию '
                       'с тем же начальным значением. Число матричных операций совпадает. '
                       'Банк экономит 4 718 592 веса и их состояния AdamW. Развязанный контроль '
                       'превышает лимит параметров и исключён из отбора.</p>')
        elif reference=='w512g05':
            out.append('<h3>Сохраняется ли выигрыш gate против плотной сети?</h3>'
                       '<p>В первой паре одновременно меняются ширина, повтор каналов и модуляция. '
                       'Эта пара не изолирует эффект повторного использования.</p>')
        else:
            out.append('<h3>Обе ширины с gate</h3>')
        out.append(table(['ID','Параметры','Шагов','Секунды','PPL по целям',f'PPL за {cap:.3f} с'],
                         [[r['run'],r['params'],r['steps'],f'{r["seconds"]:.3f}',f'{r["dev_ppl"]:.4f}',
                           f'{value(r):.4f}'+(' *' if r['seconds']>cap else '')] for r in (a,b)]))
        out.append(f'<p>Изменение второй строки к первой по PPL на равных целях '
                   f'{100*(b["dev_ppl"]/a["dev_ppl"]-1):+.3f}%, по времени '
                   f'{100*(value(b)/value(a)-1):+.3f}%. Звёздочкой отмечена интерполяция NLL.</p>')
        if target=='w640_untied':
            out.append('<p>Разница по времени мала и зависит от интерполяции. '
                       'Условный 95% интервал по документам из анализа C составляет от −0,665% до +0,138%. '
                       'На одном seed это не подтверждает преимущество связывания.</p>')
    return ''.join(out)
