"""Check registered recipes against timed run metadata and display actual costs."""
import json
from hashlib import sha256
from .widths import per_token
from html import escape
from math import isclose, exp
from .ledger import read
from .maps import check


def window_rates(metrics):
    times = {0: 0.0}
    for record in metrics:
        times[record['step']] = record['seconds']
    rates = []
    for end in range(512, max(times)+1, 512):
        if end not in times or not times[end] > times[end-512]:
            raise ValueError(f'Invalid window at step {end}')
        rates.append(round(512*8192/(times[end]-times[end-512])))
    return rates


def registration(path,runs,rows,table,final):
    if not path.exists():
        if final.exists():
            raise ValueError('Missing pre-training freeze manifest')
        return ''
    frozen = read(path)
    selection = path.with_name("selection.csv")
    if sha256(selection.read_bytes()).hexdigest()!=frozen["selection_sha256"]:
        raise ValueError("Selection changed after freeze")
    trials = {r['run']:r for r in rows}
    recipes = frozen['recipes']
    bank = frozen['bank_map']
    check(bank)
    if not all(max(bank['refs'][role])>1 for role in 'GUD'):
        raise ValueError('No reuse in frozen bank')
    if bank!=read(runs/frozen['bank_source']/'ffn.json'):
        raise ValueError('Changed bank map')
    if final.exists():
        contrast = read(final)['contrast']
        if any(frozen[k]!=contrast[k] for k in ['baseline','candidate','pairs']):
            raise ValueError('Unregistered contrast')
    ids = []
    comparisons = []
    rates = {}
    for s in [180711,180712,180713]:
        for i,name in enumerate(frozen['pairs'][str(s)]):
            ids.append(name)
            r = trials.get(name)
            if not r or r['status']!='complete':
                if final.exists():
                    raise ValueError('Missing final result '+name)
                continue
            config = read(runs/name/'args.json')
            if any(config.get(k)!=recipes[i].get(k) for k in ('variant','lr','ffn_lr','local_lr')):
                raise ValueError('Changed recipe '+name)
            if (r['target_seconds']!=420 or r['seed']!=s or not r['sha256'] or r['probe_a']
                    or r['graph'] or r['deterministic'] or config['eval_every'] or r['tokens']!=8192*r['steps']):
                raise ValueError('Invalid final budget '+name)
            result = read(runs/name/'result.json')
            metrics = [json.loads(line) for line in (runs/name/'metrics.jsonl').read_text().splitlines()]
            rates[name] = window_rates(metrics)
            if (not result['budget_met'] or metrics[-1]['seconds']!=r['seconds']
                    or metrics[-1]['step']!=r['steps'] or any(m['seconds']>=420 for m in metrics[:-1])
                    or (config['batch'],config['context'],config['save'],config['stop_at'])!=(16,512,True,0)):
                raise ValueError('Inconsistent final timer '+name)
            if i and bank!=read(runs/name/'ffn.json'):
                raise ValueError('Invalid bank '+name)
        left,right = ids[-2:]
        if all(t in trials and trials[t]['status']=='complete' for t in (left,right)):
            a,b = (read(runs/t/'meta.json') for t in (left,right))
            if any(a[k]!=b[k] for k in ('stream_sha256','init_rest_sha256','files','graph','deterministic')):
                raise ValueError('Unpaired final training')
            d,w = trials[left],trials[right]
            ratio = w['tokens']/d['tokens']
            comparisons.append([s,f'{d["dev_ppl"]:.4f}',f'{w["dev_ppl"]:.4f}',
                                f'{100*(w["dev_ppl"]/d["dev_ppl"]-1):+.3f}%',
                                f'{100*(ratio-1):+.3f}%',
                                f'{100*(ratio*per_token(bank["width"])/per_token(512)-1):+.3f}%'])
    order = [j['id'] for j in frozen['jobs']]
    if len(set(ids))!=6 or order!=[ids[i] for i in (0,1,3,2,4,5)]:
        raise ValueError('Unexpected pair order')
    out = ['<h3>Фиксация рецептов до обучения трёх пар</h3>',
           f'<p>Время UTC {escape(frozen["created_utc"])}. В пакете {len(frozen["package"])} файлов. '
           f'SHA-256 документа фиксации <code style="overflow-wrap:anywhere">{sha256(path.read_bytes()).hexdigest()}</code></p>',
           table(['Сторона','Вариант','Основной LR','FFN','Локальный LR'],[
               [label,spec['variant'],spec['lr'],spec.get('ffn_lr') or spec['lr'],spec.get('local_lr')]
               for label,spec in zip(['Dense','Банк'],recipes)])]
    measured = []
    for name in order:
        r = trials.get(name)
        if r and r['status']=='complete':
            measured.append([name,r['steps'],r['tokens'],f'{r["seconds"]:.3f}',round(r['tok_s']),
                             f'{r["prepare_s"]:.3f}',f'{r["wall_seconds"]-r["seconds"]:.2f}',
                             f'{r["peak_bytes"]/2**30:.3f}'])
    if measured:
        out.append(table(['ID','Шаги','Целей','Обучение, с','Целей/с','Подг., с','Вне обучения, с','Пик GiB'],measured))
        out.append('<p>Расписание по времени, синхронизация CUDA на каждом шаге. '
                   'Время вне обучения включает подготовку, сохранение и проверку на dev. '
                   'При разных скоростях общий только начальный отрезок потока примеров.</p>')
        out.append('<h3>Скорость во время обучения</h3><p>Порядок по манифесту — '
                   + ' → '.join(map(escape,order)) + '.</p>')
        out.append(table(['№','Запуск','Полных окон','Мин., токенов/с','Макс., токенов/с','Последнее окно','Остаток, шагов'],
                         [[i,name,len(rates[name]),min(rates[name]),max(rates[name]),rates[name][-1],
                           trials[name]['steps']%512] for i,name in enumerate(order,1) if name in rates]))
        out.append('<p>По metrics.jsonl каждое неперекрывающееся окно из 512 шагов содержит '
                   '4 194 304 токена. Скорость равна этому числу, делённому на разность показаний '
                   'таймера на границах окна, начиная с нуля. Неполный остаток входит в среднюю '
                   'скорость запуска. Причина колебаний скорости неизвестна. Все запуски сохранены '
                   'и включены в анализ. ABBA на обученных весах измеряется отдельно.</p>')
        out.append('<details><summary>Все полные окна по порядку, токенов/с</summary>'
                   +table(['Запуск','Скорость от первого окна к последнему'],
                          [[name,' · '.join(map(str,rates[name]))] for name in order if name in rates])
                   +'</details>')
    if comparisons:
        out.append('<h3>Прямые пары на dev · 420 с</h3>'
                   '<p>Изменения банка относительно dense за общий бюджет времени. Число целей и '
                   'расчётные FLOP при этом различаются. Итоговая оценка на sealed15 показана отдельно.</p>')
        out.append(table(['Seed','PPL dense','PPL банка','Δ PPL','Δ целей','Δ FLOP'],comparisons))
    if len(comparisons)==3:
        dense,bank_rows = ([trials[x] for x in ids[offset::2]] for offset in [0,1])
        def pooled(group):
            return exp(sum(r['dev_nll_sum'] for r in group)/sum(r['dev_tokens'] for r in group))
        a,b = pooled(dense),pooled(bank_rows)
        x,y = [sum(r['tokens'] for r in group) for group in [dense,bank_rows]]
        out.append(f'<p>По сумме NLL и числу целей dev за три запуска PPL dense равна {a:.4f}, '
                   f'банка {b:.4f} ({100*(b/a-1):+.3f}%). Всего при обучении dense обработано '
                   f'{x} целей, банка {y} ({100*(y/x-1):+.3f}%).</p>')
    return ''.join(out)


def thresholds(f):
    last = f['rows'][-1]
    for row in f['rows']:
        if not isclose(100*(row['ppl_candidate']/row['ppl_base']-1),row['delta_pct'],abs_tol=1e-8):
            raise ValueError('PPL effect mismatch')
    parts = []
    for target in (5,10):
        if last['hi_pct']<=-target:
            phrase = 'весь интервал соответствует цели'
        elif last['lo_pct']<=-target:
            phrase = 'порог входит в интервал'
        else:
            phrase = 'весь интервал выше порога'
        parts.append(f'Для снижения на {target}% {phrase}.')
    return '<p>'+' '.join(parts)+'</p>'


def audit_results(runs, final):
    if not final.exists():
        return ''
    from .ledger import score
    f = read(final)
    manifest = runs/'weights-manifest.json'
    digest = sha256(manifest.read_bytes()).hexdigest()
    dev = read(runs/'dev-result.json')
    sealed = read(runs/'sealed-result.json')
    frozen = final.with_name('freeze.json')
    if (any(x['manifest_sha256']!=digest for x in [dev,sealed,f]) or
            read(manifest)['freeze_sha256']!=sha256(frozen.read_bytes()).hexdigest()
            or frozen.read_bytes()!=(runs/'freeze.json').read_bytes()):
        raise ValueError('Evaluation manifest mismatch')
    for row in f['rows'][:-1]:
        for name,key in zip(f['contrast']['pairs'][str(row['seed'])],['ppl_base','ppl_candidate']):
            value = sealed['scores'][name]
            if (dev['scores'][name]!=read(runs/name/'result.json')['dev']
                    or len(value['docs'])!=128 or value['tokens']!=690241
                    or not isclose(score(value),row[key],rel_tol=1e-12)):
                raise ValueError('Evaluation mismatch '+name)
    result = ('<p>После повторной загрузки всех шести моделей результаты по каждому из 60 документов '
              'dev совпали с исходными. Затем проведена одна оценка на sealed15. SHA-256 манифеста весов '
              f'<code style="overflow-wrap:anywhere">{digest}</code></p>')
    if (runs/'stop.json').exists():
        stop = read(runs/'stop.json')
        if (not stop['stop'] or stop['owner_or_children'] or stop['project_python'] or
                stop['sealed_sha256']!=sha256((runs/'sealed-result.json').read_bytes()).hexdigest()):
            raise ValueError('Stop record mismatch')
        result += (f'<p>По stop.json к {escape(stop["utc"])} процессы проекта остановлены. '
                   f'Свободно на C {stop["free_c_bytes"]/2**30:.3f} GiB.</p>')
    return result
