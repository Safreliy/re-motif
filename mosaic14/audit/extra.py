"""Dev-only paired 48-second routing control (#7942)."""
import json

if __package__:
    from .paired import MAIN, paired, require
    from .cohort import identity
    from .stages import selection
else:
    from paired import MAIN, paired, require
    from cohort import identity
    from stages import selection


def extra_wall(root, data, table):
    if not any(k.startswith('extra_wall_c_fixed_') for k in data):
        return ''
    events = root/'events.jsonl'
    starts = [r[2] for r in map(json.loads,events.read_bytes().splitlines())
              if r[1]=='start'] if events.exists() else []
    rows, slow, fixed = [], [], []
    for i,seed in enumerate(MAIN):
        a,b = f'wall_c_slow_{seed}',f'extra_wall_c_fixed_{seed}'
        if a not in data or b not in data:
            continue
        x,y = data[a],data[b]
        for name,r in [('c_slow',x),('c_fixed',y)]:
            tune = data[name+'_197_0.0015']
            require(r['seed']==seed and r['wall']==48 and r['config']['lr']==.0015
                    and identity(r['config'])==identity(tune['config'])
                    and r['budget']==tune['budget'], 'extra wall settings')
        order = 'не проверен'
        if starts.count(a)==starts.count(b)==1:
            gap = starts.index(b)-starts.index(a)
            order = 'slow → fixed' if gap>0 else 'fixed → slow'
            if gap != (-1)**i:
                order += ' (отклонение)'
        slow.append(x)
        fixed.append(y)
        delta = paired([x],[y])['delta_pct']
        match = [data.get(f'{name}_{seed}') for name in ('c_slow','c_fixed')]
        equal = '—'
        if all(match):
            for main,timed in zip(match,(x,y)):
                require(main['seed']==seed and not main['wall'] and main['tokens']==4096*8192
                        and identity(main['config'])==identity(timed['config'])
                        and main['data']==timed['data'], 'C cross-budget identity')
            equal = f"{paired([match[0]],[match[1]])['delta_pct']:+.3f}"
        rows.append([seed,order,f"{x['ppl']:.3f}",f"{y['ppl']:.3f}",f'{delta:+.3f}',equal,
                     x['tokens'],y['tokens'],f"{x['seconds']:.3f}",f"{y['seconds']:.3f}"])
    if not rows:
        return ''
    html = """<h3>Дополнительная проверка C за 48 с · только dev</h3>
<p>Сравниваем адаптивную карту с фиксированной при LR 0,0015. В обеих моделях по три
вызова на слой. План предполагает соседние запуски с чередованием порядка.
Разность PPL рассчитана для slow относительно fixed. Для того же seed рядом приведена
разность при 4 096 шагах. Между режимами меняются и объём данных, и расписание LR.
Значения PPL, число целей и длительность относятся к серии по времени. Дополнительные запуски fixed
не входят в закрытую оценку.</p>""" + table(
        ['Seed','Порядок','PPL slow','PPL fixed','Δ 48 с, %','Δ 4 096 шагов, %','Целей slow','Целей fixed','Сек. slow','Сек. fixed'],rows)
    if len(rows)==6:
        result = paired(slow,fixed)
        a,b = result['seed_ci_pct']
        c,d = result['doc_ci_pct']
        html += (f"<p>По шести парам Δ PPL {result['delta_pct']:+.2f}%, 95% по seed "
                 f"[{a:+.2f}, {b:+.2f}]%, по статьям [{c:+.2f}, {d:+.2f}]%. "
                 f"Отношение скоростей обучения {result['speed_ratio']:.3f}×.</p>")
    return html


COMBO = ('b_mixed', 'evo_loss', 'evo_gradient', 'evo_random')


def combo_selection(dev, group):
    """Use only the 24 named d256 endpoints matched to the LR grid."""
    from statistics import fmean
    means = {}
    shape = None
    for model in COMBO:
        values = []
        for seed in MAIN:
            key = f'{model}_{seed}'
            if key not in dev:
                continue
            run = dev[key]
            require(group.get(model, {}).get(seed) is run and run['seed'] == seed
                    and run['seq'] == 256 and not run['wall'] and run['tokens'] == 4096*8192,
                    'combo source mismatch '+key)
            docs = run['docs']
            signature = run['data'], tuple((d['id'],d['n_tokens']) for d in docs)
            require(shape is None or shape == signature, 'combo documents '+key)
            shape = signature
            values.append(run['nll'])
        if len(values) == len(MAIN):
            means[model] = fmean(values)
    if len(means) != len(COMBO):
        return None
    return min(means, key=lambda name: (means[name],name)), means


def combo_section(dev,group,table):
    decision = combo_selection(dev,group)
    intro = """<h3>Резерв · выбор основы для LayerNorm на dev</h3>
<p>Дополнительный опыт запланирован после первых трёх серий и части четвёртой.
Выбираем минимум средней конечной NLL на токен за шесть seed при одинаковом числе токенов.
При равенстве берём первое имя по алфавиту. Повторное использование seed для проверки
комбинации ограничивает выводы. Резерв исключён из закрытой оценки.</p>"""
    if decision is None:
        count = sum(f'{model}_{seed}' in dev for model in COMBO for seed in MAIN)
        return intro + f'<p>Проверено {count} из 24 запусков. Выбор отложен до полной серии.</p>'
    winner, means = decision
    html = intro + table(['Модель','Средняя dev NLL','Выбрана для combo'],
                         [[name,f'{means[name]:.9f}','да' if name==winner else '—'] for name in COMBO])
    grid, runs = combo_grid(dev, winner)
    if grid:
        html += table(['Резерв','PPL при 0,0015','PPL при 0,003','Δ, %','Выбор'],grid)
    if runs:
        rows = []
        for name in ('hier_both','a_layer_norm',winner):
            control = [group[name][r['seed']] for r in runs]
            result = paired(runs,control)
            ci = '—'
            if len(runs)==len(MAIN):
                lo,hi = result['seed_ci_pct']
                ci = f'[{lo:+.2f}, {hi:+.2f}]'
            rows.append([name,len(runs),f"{result['delta_pct']:+.2f}",ci])
        html += table(['Контроль','Пар на dev','Δ PPL combo, %','95% по шести seed, %'],rows)
    return html


def combo_grid(dev, winner):
    extra = {k:v for k,v in dev.items() if k.startswith('extra_combo_')}
    if not extra:
        return [], []
    source = dev[winner+'_197_0.0015']
    cfg = source['config']
    base = dict(cfg, model=dict(cfg['model'], stage_norm='layer'), save=False)
    cells = {f'extra_combo_197_{lr}':lr for lr in (.0015,.003)}
    for key,lr in cells.items():
        if key in extra:
            require(extra[key]['config']==dict(base,lr=lr), 'combo grid config '+key)
    grid = selection(extra)
    runs = []
    for seed in MAIN:
        key = f'extra_combo_{seed}'
        if key in extra:
            run = extra[key]
            require(grid and run['config']==dict(base,seed=seed,lr=grid[0][-1])
                    and run['seed']==seed, 'combo selected LR or config '+key)
            runs.append(run)
    require(len(extra)==len(runs)+len(cells.keys() & extra.keys()), 'unknown combo run')
    for key,run in extra.items():
        require(run['data']==source['data'] and
                [(d['id'],d['n_tokens']) for d in run['docs']]==
                [(d['id'],d['n_tokens']) for d in source['docs']], 'combo dev '+key)
    return grid,runs


RESERVE = {
    'c_balanced': ('c_fixed', dict(mode='balanced')),
    'c_replay': ('c_fixed', dict(replay223=True)),
    'b_aligned': ('b_mixed', dict(align_channels=True)),
}


def reserve_config(dev, name, seed):
    from copy import deepcopy
    source, changes = RESERVE[name]
    cfg = deepcopy(dev[f'{source}_{seed}']['config'])
    cfg.update(save=False,lr=.0015)
    cfg['model']['options'].update(changes)
    return cfg


def reserve_pairs(dev, table):
    for name in RESERVE:
        for s in MAIN:
            key = f'extra_{name}_{s}'
            if key in dev:
                run = dev[key]
                require(run['config']==reserve_config(dev,name,s) and run['seed']==s
                        and run['tokens']==4096*8192 and not run['wall'] and run['seq']==256,
                        'reserve settings '+key)
    rows = []
    for model,ref in [('extra_c_balanced','extra_c_replay'),('extra_c_balanced','c_fixed'),
                      ('extra_c_replay','c_fixed'),('extra_b_aligned','b_mixed')]:
        seeds = [s for s in MAIN if f'{model}_{s}' in dev and f'{ref}_{s}' in dev]
        if not seeds:
            continue
        a,b = ([dev[f'{name}_{s}'] for s in seeds] for name in (model,ref))
        result = paired(a,b)
        ci = '—'
        if len(seeds)==len(MAIN):
            lo,hi = result['seed_ci_pct']
            ci = f'[{lo:+.2f}, {hi:+.2f}]'
        rows.append([model.removeprefix('extra_'),ref.removeprefix('extra_'),
                     ', '.join(map(str,seeds)),
                     ', '.join(f"{p['delta_pct']:+.2f}" for p in result['pairs']),
                     f"{result['delta_pct']:+.2f}",ci,f"{result['speed_ratio']:.3f}"])
    if not rows:
        return ''
    return """<h3>Резерв B и C · только dev</h3>
<p>В balanced распределение вызовов сохраняется при смене адресов. В replay карта
зафиксирована с начала обучения по результату пилота 223. На других seed конечная
карта balanced может отличаться от replay. В B проверяем выравнивание ширины каналов.
Все модели обучены при LR 0,0015. В каждой строке учитываем только завершённые пары.
Отрицательное изменение PPL и отношение скоростей выше единицы в пользу первой модели.
Среднее изменение рассчитано по разностям NLL.</p>""" + table(
        ['Модель','Контроль','Seed','Δ PPL по seed, %','Средняя Δ, %','95% по шести seed, %',
         'Скорость ×'],rows)
