"""Recompute pilot interventions from per-document, per-repeat and per-batch data."""
import json
import math
from statistics import median, fmean

if __package__:
    from .state import check_digest
    from .paired import evaluation, require, near, MAIN, paired
else:
    from state import check_digest
    from paired import evaluation, require, near, MAIN, paired


def probe_plan():
    plan = [('base',[])] + [('drop',[i]) for i in range(8)]
    for i in (0,1):
        plan.extend([('drop_type',list(range(i,8,2))),('swap_addresses',[i,i+4,i+2,i+6])])
    return plan+[('swap_gates',list(range(8))),('swap_matched',list(range(8))),('restored',[])]


def hetero(d, pilot, table, full=False):
    n = 60 if full else 8
    require(d['probe_version']==2 and d['split']=='dev' and d['docs']==(0 if full else 8) and
            d['config']==pilot['config'] and d['data_sha256']==pilot['data'], 'probe identity')
    require([(x['op'],x['ids']) for x in d['rows']]==probe_plan(),'B interventions')
    base,*rest = d['rows']
    require(base['op']=='base' and rest[-1]['op']=='restored' and
            base['docs']==rest[-1]['docs'] and base['docs']==pilot['docs'][:n] and len(base['docs'])==n,'restore')
    ref = evaluation(base)
    rows = []
    impacts = {}
    for row in rest:
        delta = evaluation(row)-ref
        require([v['n_tokens'] for v in row['docs']]==[v['n_tokens'] for v in base['docs']], 'articles')
        near(delta,row['delta_nats'])
        change = math.expm1(delta)*100
        near(change,row['ppl_change_pct'])
        wins = sum(a['nll_sum']>b['nll_sum'] for a,b in zip(row['docs'],base['docs']))
        impacts[row['op']] = change
        rows.append([row['op'],', '.join(map(str,row['ids'])) or '—',f'{change:+.3f}',f'{wins}/{n}'])
    if full:
        require(d['step']==4096 and pilot['seed'] in MAIN and len(rest)==15,'B long probe')
        if pilot['seed']!=101:
            return ''
        return (f"""<h3>B · Вмешательства после 4 096 шагов, seed 101</h3>
<p>На полном dev исходная PPL равна {base['ppl']:.4f}. Обмен активациями GELU и SiLU
изменил её на {impacts['swap_gates']:+.3f}%. При обмене 128 каналами внутри каждой пары
вместе с соответствующими входными и выходными весами изменение составило
{impacts['swap_matched']:+.3f}%. Чувствительность к активации здесь выше, чем в пилоте.
Одновременно изменились seed, LR, длительность обучения и набор статей.
Вмешательство в обученную модель не устанавливает преимущества смешанного банка
перед однородным. После восстановления исходных весов совпали все 60 потерь.</p>"""
                +table(['Вмешательство','Адреса','Δ PPL, %','Статей с ухудшением'],rows))
    return (f"""<h3>B · Чувствительность к перестановкам</h3>
<p>На восьми статьях dev ({base['n_tokens']} целей, PPL {base['ppl']:.3f}) сильнее всего
из одиночных отключений повлияло удаление адреса 3. Перестановка адресов внутри
одного типа резко увеличила потерю, обмен активациями почти ничего не изменил.
Чётные адреса используют GELU ширины 128, нечётные — SiLU ширины 256.
Ширина и активация меняются вместе, поэтому по отключениям нельзя приписать
разницу одной активации. После восстановления потери совпали по каждой статье.</p>"""
            +table(['Вмешательство','Адреса','Δ PPL, %','Статей с ухудшением'],rows))


def adaptive(d, table):
    g = d['graph']
    require(g['mode']=='slow' and g['steps']==512 and d['bf16_autocast'] and
            d['gpu']=='NVIDIA GeForce RTX 5070 Ti','profile identity')
    require(sum(g['train_calls'])==512*18 and sum(g['live_calls'])==18,'active calls')
    require(d['packed_bytes']-d['bank_bytes']==d['extra_vs_bank'],'storage')
    rows = []
    for c in d['cases']:
        times = []
        for mode in ('indexed','packed'):
            samples = c['raw_us'][mode]
            require(len(samples)==d['repeats'] and all(0<x<math.inf for x in samples),'timings')
            times.append(median(samples))
            near(times[-1],c['median_us'][mode])
        rows.append([c['batch'],c['length'],*(f'{v:.1f}' for v in times),
                     f'{times[0]/times[1]:.3f}',c['max_abs']])
    return (f"""<h3>C · Стоимость упаковки на RTX 5070 Ti</h3>
<p>Измерены шесть вызовов FFN на одном входном тензоре в BF16, без внимания и KV-кэша.
Медианы по {d['repeats']} сериям из {d['inner']} повторов. Ускорение — отношение времени
индексного доступа ко времени упакованного. Подготовка заняла {d['pack_ms']:.2f} мс.
Банк занимает {d['bank_bytes']/2**20:.2f} МиБ, копии — {d['packed_bytes']/2**20:.2f} МиБ,
вместе с картой — {d['both_bytes']/2**20:.2f} МиБ. Результаты относятся только к FFN.</p>"""
            +table(['Пакет','Длина','Индекс, мкс','Упаковка, мкс','Ускорение ×','Макс. |Δ|'],rows))


def forks(path, table):
    rows = []
    seconds = 0
    for line in path.read_text().splitlines():
        record = json.loads(line)
        for event in record.get('events',[]):
            if 'causal' not in event:
                continue
            c = event['causal']
            seconds += c['seconds']
            trials = {t['rule']:t for t in c['trials']}
            require(len(c['trials'])==len(trials)==5 and c['batch_tokens']==8192 and
                    c['adapt_tokens']==5*64*8192 and c['score_tokens']==8*8*8192,'fork budget')
            def score(values):
                require(len(values)==8 and all(0<x<math.inf for x in values),'batch scores')
                return fmean(values)
            base = score(trials['unchanged']['nll'])
            for rule in ('repeat_unchanged','loss','gradient','random'):
                t = trials[rule]
                value = score(t['nll'])
                prune = '—' if rule=='repeat_unchanged' else f"{score(t['pruned_nll'])-value:+.5f}"
                rows.append([record['step'],rule,f'{value:.5f}',f'{value-base:+.5f}',prune])
    require(len(rows)==8,'fork count')
    return (f"""<h3>D · Продолжения из общего состояния</h3>
<p>В двух точках пилота пять ветвей получили по 64 одинаковых шага адаптации и восемь
следующих пакетов train для оценки. Суммарно эти пробы заняли {seconds:.2f} с.
Δ относительно первой неизменённой ветви измерена в натах на токен. Последняя колонка
показывает изменение при возврате старого адреса после адаптации. Положительное значение
означает ухудшение. Даже повтор без разделения даёт ненулевую разницу.
По двум точкам устойчивое преимущество правила выбора установить нельзя.</p>"""
            +table(['Шаг','Ветвь','NLL','Δ к контролю','Δ при возврате'],rows))


def diagnostics(root, data, table):
    html = ''
    b = root/'b_probe_223.json'
    c = root/'profile_c_223.json'
    if b.exists() and 'b_pilot_223' in data:
        probe = json.loads(b.read_bytes())
        check_digest(root,'b_pilot_223',probe)
        html += hetero(probe,data['b_pilot_223'],table)
    if c.exists():
        html += adaptive(json.loads(c.read_text()),table)
    if 'evo_causal_223' in data:
        html += forks(root/'evo_causal_223'/'metrics.jsonl',table)
    return html


def full_probe(root,data,table,scored):
    records = []
    html = ''
    for seed in MAIN:
        path = root/f'b_probe_{seed}.json'
        if not path.exists():
            continue
        name = f'b_mixed_{seed}'
        probe = json.loads(path.read_bytes())
        require(data[name]['seed']==seed and data[name]['tokens']==4096*8192,'B seed or budget')
        check_digest(root,name,probe,scored)
        html += hetero(probe,data[name],table,True)
        records.append((data[name],probe))
    if not records:
        return ''
    html += (f'<p>Дополнительные вмешательства на dev проверены для {len(records)} из 6 seed. '
             'План расширен после просмотра seed 101. Эти опыты не входят в закрытую оценку.</p>')
    if len(records)!=6:
        return html
    baseline = [run for run,_ in records]
    results = []
    for j,(op,ids) in enumerate(probe_plan()[1:-1],1):
        modified = []
        for run,probe in records:
            item = probe['rows'][j]
            modified.append(dict(run,docs=item['docs'],ppl=item['ppl'],nll=evaluation(item)))
        comp = paired(modified,baseline)
        values = [p['delta_pct'] for p in comp['pairs']]
        worse = sum(x['nll_sum']>y['nll_sum'] for a,b in zip(modified,baseline)
                    for x,y in zip(a['docs'],b['docs']))
        count = sum(len(a['docs']) for a in baseline)
        results.append([op,', '.join(map(str,ids)),*[f'{v:+.2f}' for v in values],
                        f"{comp['delta_pct']:+.2f}",
                        '[{:+.2f}, {:+.2f}]'.format(*comp['seed_ci_pct']),
                        '[{:+.2f}, {:+.2f}]'.format(*comp['doc_ci_pct']),
                        f"{sum(v>0 for v in values)}/6",f"{worse}/{count}"])
    return html + """<h3>B · Повторяемость вмешательств</h3>
<p>Изменение PPL в процентах относительно исходной модели каждого seed.
Положительные значения означают ухудшение при вмешательстве. Обе границы интервала
по статьям рассчитаны при совместном пересэмплировании одних и тех же документов.
В последнем столбце подсчитаны пары seed и статьи с ростом NLL. Одни и те же 60 статей
повторяются для шести seed, поэтому 360 пар нельзя считать независимыми.</p>""" + table(
        ['Вмешательство','Адреса',*map(str,MAIN),'Δ PPL, %','95% seed','95% статьи','Хуже, seed','Хуже, пары'],results)
