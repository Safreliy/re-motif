"""Explicit long-run LR and architecture contrasts, no winner selection."""
from .ledger import read

V1 = {
    'n075': ('narrow', .00075), 'n05': ('narrow', .0005),
    'm075': ('bank:matrix', .00075), 'm05': ('bank:matrix', .0005),
    'mg05': ('bank:matrix_gate', .0005),
}


def controls(root, records, table):
    rows = {r["run"]:r for r in records if r["run"] in V1 and r["status"] == "complete"}
    if not {'n05','n075'} <= set(rows):
        return ''
    measurements = []
    reference = None
    for name,r in rows.items():
        if ((r['variant'],r['lr']) != V1[name] or r['seed'] != 180701 or r['steps'] != 8192
                or r['target_seconds'] or r['tokens'] != 67108864 or r['dev_tokens'] != 321863
                or r['ffn_lr'] is not None or r['local_lr'] is not None or r['graph'] or r['probe_a']):
            raise ValueError('Unexpected control '+name)
        result = read(root/name/'result.json')
        key = result["files"], [(d["doc_id"],d["tokens"]) for d in result["dev"]["docs"]]
        if reference is None:
            reference = key
        elif reference != key:
            raise ValueError('Data mismatch '+name)
    for a,b,what in [
            ('n075','n05','LR плотной сети'),
            ('m075','m05','LR исходного банка'),
            ('n075','m075','Банк при LR 0,00075'),
            ('n05','m05','Банк при LR 0,0005'),
            ('m05','mg05','Gate при LR 0,0005')]:
        if {a,b} <= set(rows):
            first, second = rows[a], rows[b]
            def delta(k):
                return f'{100*(second[k]/first[k]-1):+.2f}%'
            measurements.append([what,a,b,f'{first["dev_ppl"]:.4f}',f'{second["dev_ppl"]:.4f}',
                                 delta("dev_ppl"),delta("seconds")])
    change = 100*(rows['n05']['dev_ppl']/rows['n075']['dev_ppl']-1)
    return ('<h2>Какую часть эффекта может объяснить LR?</h2>'
            f'<p class="flow">Замена 0,00075 на 0,0005 в одной только плотной сети дала {change:+.2f}% '
            'по dev PPL за 8192 шага. Поэтому сравнение банка с плотной сетью при разных LR '
            'не позволяет выделить эффект общих матриц.</p>'
            '<p>Все строки относятся к seed 180701 и 67 108 864 целям. Изменение равно отношению '
            'второго результата к первому минус единица, в процентах. Отрицательное значение означает '
            'снижение PPL или сокращение времени. Хеши входных файлов и длины документов сверены. '
            'Для ранней версии тренера совпадение потока примеров и начальных весов вне FFN '
            'проверялось реконструкцией на CPU после старта.</p>'
            +table(['Контраст','I','II','PPL I','PPL II','Δ PPL','Δ времени'],measurements)
            +'<p>При переходе от narrow к matrix активная ширина удваивается. '
            'Вклад повторного использования требует отдельной проверки с развязанными копиями.</p>')


def local_pilots(root,records,table):
    from .ledger import score
    from .widths import estimate
    import json
    controls = {r['run']:r for r in records if r['status']=='complete'}
    if 'w640g05' not in controls:
        return ''
    base = controls['w640g05']
    candidates = [base]+[r for name,r in controls.items() if
        (name.startswith('w640_b_') or name=='w640_gate') and r['steps']==2048]
    if len(candidates)<2:
        return ''
    def pair(run):
        m = read(root/run/'meta.json')
        return [m[k] for k in ('stream_sha256','init_rest_sha256','files')]+[read(root/run/'ffn.json')['maps']]
    signature = pair(base['run'])
    cap = min(r['seconds'] for r in candidates)
    rows = []
    for r in candidates:
        p = root/r['run']
        if (pair(r['run'])!=signature or r['seed']!=base['seed'] or r['lr']!=base['lr']
                or r['ffn_lr']!=base['ffn_lr'] or r['graph'] or r['target_seconds'] or r['probe_a']):
            raise ValueError('Unpaired local pilot '+r['run'])
        mid = next(row for row in map(json.loads,(p/'metrics.jsonl').read_text().splitlines())
                   if row['step']==1024)
        first = score(read(p/'dev_1024.json'))
        value = estimate(mid['seconds'],r['seconds'],cap,first,r['dev_ppl'])
        if r is base:
            baseline = value
        rows.append([r['run'],r['params']-base['params'],r['local_lr'],f'{first:.3f}',f'{r["dev_ppl"]:.3f}',
                     f'{r["seconds"]:.2f}',f'{value:.3f}'+(' *' if cap<r['seconds'] else ''),
                     f'{100*(value/baseline-1):+.2f}%'])
    return ('<h2>B · Локальные преобразования при ширине 640</h2>'
            '<p>Seed 180701, одна карта весов, базовый LR 0,0005. Строка w640g05 задаёт контроль без модуляции. '
            'Указаны дополнительные обучаемые параметры и фактическое время с преобразованиями. '
            'Звёздочка означает линейную интерполяцию NLL между шагами 1024 и 2048. '
            'Эффект относится к сочетанию механизма и его локального LR.</p>'
            +table(['ID','Доп. веса','Лок. LR','PPL 1024','PPL 2048','Секунды',f'PPL за {cap:.2f} с','Δ к контролю'],rows)
            +'<p>Сравнения коротких пилотов служат для отбора. Возможность свернуть линейную '
            'поправку в индивидуальную D не устраняет фактических расходов во время обучения.</p>')


def gate_panel(root,records,table):
    from .ledger import score
    from .widths import estimate
    import json
    data = {r['run']:r for r in records if r['status']=='complete'}
    names = ('w512g05','w512_gate','w640g05','w640_gate')
    if not set(names)<=data.keys():
        return ''
    cap = min(data[n]['seconds'] for n in names)
    end, common = [],[]
    for n in names:
        folder = root/n
        r = data[n]
        if 'gate' in n:
            if (r['local_lr']!=.00075 or read(folder/'ffn.json')['maps']!=
                    read(root/(n[:4]+'g05')/'ffn.json')['maps']):
                raise ValueError('Gate pilot mismatch')
        t = next(v['seconds'] for v in map(json.loads,(folder/'metrics.jsonl').read_text().splitlines())
                 if v['step']==1024)
        end.append(r['dev_ppl'])
        common.append(estimate(t,r['seconds'],cap,score(read(folder/'dev_1024.json')),end[-1]))
    def delta(values,i,j):
        return f'{100*(values[j]/values[i]-1):+.3f}%'
    return ('<h3>Помогает ли gate без повторов?</h3>'
            '<p>Локальный LR 0,00075. Карты внутри каждой ширины одинаковы. '
            'При 512 без повторов gate тоже снижает PPL на равных токенах. '
            'Ниже время общее для всех четырёх запусков, поэтому срез отличается от сравнения только при 640.</p>'
            +table(['Контраст','Δ PPL на 2048 шагах',f'Δ PPL за {cap:.3f} с *'],
              [[title,delta(end,i,j),delta(common,i,j)] for title,i,j in [
                  ('Gate при 512',0,1),('Gate при 640',2,3),('640 против 512 с gate',1,3)]])
            +'<p>* Интерполяция между шагами 1024 и 2048 для всех, кроме w512g05. '
            'При одном seed и столь редких оценках порядок на общем времени предварительный.</p>')


def lr_panel(root,records,table):
    import math
    out = []
    for variant in ('narrow','bank:matrix','width_bank:w640','width_bank:w640_gate'):
        pilots = [r for r in records if r['variant']==variant and r['status']=='complete' and
                  r['seed']==180701 and r['steps']==2048 and not r['target_seconds'] and not r['graph']]
        if len(pilots)<2:
            continue
        signature = None
        for r in pilots:
            folder = root/r['run']
            meta = read(folder/'meta.json')
            paired = [meta[k] for k in ('files','init_rest_sha256','stream_sha256')]
            if variant!='narrow':
                paired.append(read(folder/'ffn.json')['maps'])
            if signature is not None and signature!=paired:
                raise ValueError('Unpaired LR pilot '+r['run'])
            signature = paired
            for group,stats in meta['groups'].items():
                key = 'lr' if group=='rest' else 'local_lr' if group=='local' else 'ffn_lr'
                if not math.isclose(stats['lr_scale']*r['lr'],r[key] or r['lr']):
                    raise ValueError('LR mismatch '+r['run'])
        single = [r for r in pilots if r['ffn_lr'] is None and r['local_lr'] is None]
        best = min([r['dev_ppl'] for r in single],default=None)
        out.append(f'<h3>{variant}</h3>'+table(['ID','Остальное','FFN','Лок.','PPL','Δ к общему','Целей/с'],
            [[r['run'],r['lr'],r['ffn_lr'] or r['lr'],r['local_lr'],f'{r["dev_ppl"]:.4f}',
              f'{100*(r["dev_ppl"]/best-1):+.2f}%' if best else None,
              round(r['tok_s']) if r['tok_s'] else None] for r in sorted(pilots,key=lambda x:x['dev_ppl'])]))
    if not out:
        return ''
    runs = {r['run']:r for r in records if r['status']=='complete'}
    if {'w640f025','w640f05'}<=runs.keys():
        a,b = runs['w640f05'],runs['w640f025']
        if (a['lr'],b['lr'],a['ffn_lr'],b['ffn_lr'])!=(.00075,.00075,.0005,.00025):
            raise ValueError('Expected fixed rest LR')
        out.append('<p class="flow">У w640f05 и w640f025 остальная модель обучалась при LR 0,00075. '
                   'В этих условиях снижение LR банка с 0,0005 до 0,00025 изменило PPL на '
                   f'{100*(b["dev_ppl"]/a["dev_ppl"]-1):+.2f}%. '
                   'По этой паре нельзя судить об эффекте того же снижения при LR остальной модели 0,0005.</p>')
    if 'w640_gate' in runs:
        out.append('<p>Рецепт w640_gate объединяет A, B и C. Ширина 640 даёт 1,25 обращения на фрагмент '
                   'в среднем. Банк и остальная модель получают LR 0,0005, локальный gate — 0,00075. '
                   'Чтобы выделить эффект локального LR, требуется сравнение с тем же gate при общем LR.</p>')
    return ('<h2>A · Общий и раздельный LR</h2><p>2048 шагов, seed 180701. На каждой карте '
            'база для относительного изменения — лучший из показанных общих LR. '
            'Проверены множители групп AdamW. Время проб с измерением градиентов исключено из сравнения скорости. '
            'Перенос результата на длинное расписание требует отдельной проверки.</p>'+''.join(out))


def paired_grid(records,table):
    rows = {}
    for r in records:
        if (r['status']=='complete' and r['seed']==180701 and r['steps']==2048 and
                r['variant'] in ('narrow','bank:matrix') and not r['target_seconds'] and not r['graph']):
            key = r['lr'], r['ffn_lr'] or r['lr']
            row = rows.setdefault(key,{})
            if r['variant'] in row:
                raise ValueError('Duplicated pilot '+r['run'])
            row[r['variant']] = r
    common = [k for k in sorted(rows) if len(rows[k])==2]
    if len(common)<3:
        return ''
    out = []
    for key in common:
        a,b = [rows[key][v] for v in ('narrow','bank:matrix')]
        out.append([*key,a['run'],b['run'],f'{a["dev_ppl"]:.3f}',f'{b["dev_ppl"]:.3f}',
                    f'{100*(b["dev_ppl"]/a["dev_ppl"]-1):+.2f}%'])
    return ('<h3>Общие точки сетки · 2048 шагов</h3>'
            '<p>Показаны только настройки, завершённые для обеих архитектур. '
            f'По {len(common)} запусков и {len(common)*16777216:,} целей на сторону. '
            'Подбор ширины и специализации в этот счёт не входит.</p>'
            +table(['LR остальное','LR FFN','ID dense','ID matrix','PPL dense','PPL matrix','Δ банка'],out)
            +'<p>На 8192 шагах обе модели предпочли 0,0005 значению 0,00075. По условию, '
            'записанному до завершения этой пары для matrix, вместо 0,001 добавлена симметричная '
            'проверка 0,0005 для остальной модели и 0,00025 для FFN. Среди первых трёх общих LR '
            'на 2048 шагах обе модели достигли минимума у нижнего края 0,00025. '
            'Это основание расширить сетку до 0,000125 для обеих сторон.</p>')


def probes(root,records,table):
    from statistics import median
    updates,depth = [],[]
    for r in records:
        if not r['probe_a'] or r['status']!='complete':
            continue
        for step in (1,256,r['steps']):
            probe = read(root/r['run']/f'probe_{step}.json')
            for label,g in probe['groups'].items():
                updates.append([r['run'],step,label,f'{g["lr"]:.4g}',f'{g["clipped_grad_l2"]:.4g}',
                                f'{g["update_l2"]:.4g}',f'{g["update_l2"]/g["weight_l2"]:.3g}',
                                f'{g["fixed_grad_l2"]:.4g}'])
            for role,report in probe['depth'].items():
                cs = [p['cosine'] for p in report['pairs'] if p['cosine'] is not None]
                if not cs or not report['relative_sum_error']<1e-5:
                    raise ValueError('Depth gradient audit '+r['run'])
                active = sum(p['cosine'] is not None and p['cosine']<0 and
                             max(p['norms'])>2*min(p['norms']) for p in report['pairs'])
                depth.append([r['run'],step,role,len(cs),sum(c<0 for c in cs),active,f'{min(cs):.4f}',
                              f'{median(cs):.4f}',f'{max(cs):.4f}',f'{report["relative_sum_error"]:.3g}'])
    if not updates:
        return ''
    out = ('<h3>Фактический шаг AdamW и градиенты по глубине</h3>'
           '<p>Измерены L2-нормы градиента после ограничения и фактического изменения весов. '
           'Относительное обновление делит норму изменения на норму весов перед шагом. '
           'Последняя колонка — норма нового градиента после шага на фиксированном первом батче. '
           'Умножение градиента на константу не равнозначно смене LR AdamW из-за нормировки по моментам.</p>'
           +table(['ID','Шаг','Группа','LR','∥g clip∥','∥ΔW∥','∥ΔW∥/∥W∥','∥g фикс.∥'],updates))
    if depth:
        out += ('<p>Для каждой общей матрицы измерены косинусы двух вкладов с разных глубин '
                'на фиксированном батче. Проверена относительная ошибка суммы вкладов против полного '
                'градиента. Порог 10⁻⁵. Нулевые нормы исключаются из подсчёта косинусов.</p>'
                +table(['ID','Шаг','Роль','Пар','Отриц.','Ограничение','Мин.','Медиана','Макс.','Ошибка суммы'],depth))
        last = [line for line in depth if line[0]=='mf05' and line[1]==2048]
        if last:
            pairs,negative,active = (sum(line[i] for line in last) for i in (3,4,5))
            out += ('<p>Столбец «Ограничение» показывает, у скольких пар косинус отрицателен '
                    'и норма большего вклада превышает меньшую более чем вдвое. '
                    f'На шаге 2048 отрицательных косинусов {negative} из {pairs}, '
                    f'оба условия выполнены для {active} из {pairs}. Порог 3 из 18 не достигнут. '
                    'Для обучения сохранена обычная сумма. Эффект альтернативного ограничения '
                    'на PPL в этом опыте не измерялся. Три снимка на одном батче не исключают конфликтов на других данных.</p>')
    return out


def pilot_winners(root,records,table):
    paired = [r for r in records if r['status']=='complete' and r['steps']==2048
              and r['variant'] in ('narrow','bank:matrix') and r['seed']==180701
              and not r['target_seconds'] and not r['graph']]
    if len(paired)<14:
        return ''
    def signature(r):
        meta = read(root/r['run']/'meta.json')
        return [meta[k] for k in ('stream_sha256','init_rest_sha256','files')]
    baseline = signature(paired[0])
    if any(signature(r)!=baseline or r['tokens']!=16777216 for r in paired):
        raise ValueError('Unpaired LR screen')
    results = []
    for variant in ('narrow','bank:matrix'):
        pilots = [r for r in paired if r['variant']==variant]
        global_lr = {r['lr']:r for r in pilots if r['ffn_lr'] is None}
        grouped = [r for r in pilots if r['ffn_lr'] is not None]
        if len(global_lr)!=4 or len(grouped)!=3:
            raise ValueError('Unbalanced LR pilots')
        g,h = (min(rs,key=lambda r:r['dev_ppl']) for rs in (global_lr.values(),grouped))
        if any(r['dev_ppl']<=global_lr[r['lr']]['dev_ppl'] for r in grouped):
            raise ValueError('Review LR finding')
        results.append([variant,g['run'],h['run'],f'{100*(h["dev_ppl"]/g["dev_ppl"]-1):+.2f}%',
                        f'{sum(r["wall_seconds"] for r in pilots)/60:.2f}'])
    return ('<p>На нижней границе 0,000125 качество ухудшилось у обеих моделей. В каждой сетке из '
            'четырёх общих и трёх раздельных режимов лучший общий LR равен 0,00025. '
            'Лучший раздельный режим использует 0,0005 для остальной модели и 0,00025 для FFN. '
            'В каждом из шести сопоставлений снижение только LR FFN ухудшило PPL относительно общего '
            'LR с той же скоростью обучения остальной модели.</p>'
            +table(['Модель','Лучший общий','Лучший раздельный','Δ раздельного','7 запусков, мин'],results)
            +'<p>Для длинной проверки выбраны все четыре рецепта по конечному dev NLL на 2048 шагах. '
            'Время поиска суммирует wall_seconds, включая оценки и диагностику. Бюджет равен по числу '
            'настроек и токенам, но стоимость в секундах различается.</p>')
