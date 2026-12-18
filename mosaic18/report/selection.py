"""Read dev-only matched budgets exported from analysis.selection18."""
from collections import defaultdict
import csv
from math import exp, isclose, isfinite


def budgets(path, records):
    index = {r['run']:r for r in records}
    groups = defaultdict(dict)
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                name = row['run']
                rec = index[name]
                if (rec['status'] != 'complete' or rec['target_seconds'] or
                    rec['seed'] >= 180711 or rec['variant'] != row['variant'] or
                    rec['seed'] != int(row['seed']) or rec['steps'] != int(row['steps']) or
                    rec['params'] != int(row['params']) or str(rec['graph']) != row['graph']):
                    raise ValueError('Stale selection for '+name)
                axis = row['axis']
                if axis not in ('seconds','tokens','flop') or (axis == 'seconds' and rec['probe_a']):
                    raise ValueError('Invalid comparison for '+name)
                lo, cap, hi, ppl, nll = (float(row[k]) for k in ['low','cap','high','ppl','nll'])
                if not (0 < lo <= cap <= hi and isfinite(hi) and isfinite(ppl) and nll >= 0
                        and str(lo != hi) == row['interpolated'] and isclose(exp(nll),ppl)):
                    raise ValueError('Invalid interpolation for '+name)
                if axis == 'tokens' and (cap != rec['tokens'] or not isclose(ppl,rec['dev_ppl'])):
                    raise ValueError('Endpoint mismatch for '+name)
                key = (rec['seed'],rec['steps'],axis,cap)
                if name in groups[key]:
                    raise ValueError('Duplicate selection for '+name)
                groups[key][name] = (ppl,lo,hi)
    return groups


def render(path, records, table):
    groups = budgets(path, records)
    if not groups:
        return ''
    out = ['<h2>Dev при одинаковом бюджете</h2>',
           '<p>Звёздочка отмечает линейную интерполяцию средней NLL между двумя оценками '
           'перед переходом к PPL. Для точных наблюдений границы совпадают. '
           'Срез по секундам использует расписание по шагам. Его нельзя считать прямым обучением за 420 секунд.</p>',
           '<p>Расчётная стоимость в FLOP на цель равна 6 × [4096d + 12 × (4d² + 513d + 3wd + e)], '
           'где d = 1024, w — ширина FFN, e добавляет d для gate и 8(w + d) для поправки ранга 8. '
           'Оценка учитывает причинный треугольник внимания, без поэлементных операций и перемещений данных.</p>']
    out.append(decomposition(path.with_name("decomposition.csv"),groups,table))
    unit = dict(flop='PFLOP',seconds='с',tokens='целей')
    matched = []
    for (seed,steps,axis,cap),runs in sorted(groups.items()):
        if (seed,steps) != (180701,8192) or not {"n05","m05"} <= runs.keys():
            continue
        a,b = runs["n05"],runs["m05"]
        label = f'{cap/1e15:.4f}' if axis == 'flop' else f'{cap:g}' if axis == 'seconds' else str(int(cap))
        matched.append([f'{label} {unit[axis]}',f'{a[0]:.4f}',f'{b[0]:.4f}',
                        f'{100*(b[0]/a[0]-1):+.3f}%',
                        "интерполяция" if a[1]!=a[2] or b[1]!=b[2] else "измерение"])
    if matched:
        out.append('<h3>Общий LR 0,0005 · matrix без gate против narrow</h3>'
                   '<p>На seed 180701 при равном числе целей разница мала. При выравнивании затрат '
                   'доля расписания, пройденная более дорогой моделью, меньше. '
                   'Поэтому интерполяции отражают также разницу в фазе обучения.</p>'
                   +table(['Бюджет','n05','m05','Δ PPL банка','Метод'],matched))
    for (seed,steps,axis,cap),runs in sorted(groups.items()):
        def number(x):
            return f'{x/1e15:.4f}' if axis == 'flop' else f'{x:.2f}' if axis == 'seconds' else str(int(x))
        out.append(f'<details open><summary>{number(cap)} {unit[axis]} · {steps} шагов расписания · seed {seed}</summary>')
        out.append(table(['ID','PPL','Нижняя точка','Верхняя точка'],
                         [[name,f'{ppl:.4f}'+(' *' if lo != hi else ''),number(lo),number(hi)]
                          for name,(ppl,lo,hi) in sorted(runs.items(),key=lambda x:x[1][0])]))
        out.append('</details>')
    return ''.join(out)


def decomposition(path, groups, table):
    if not path.exists():
        return ''
    from math import log, expm1
    terms = {
        "dense_lr": ("1 · LR плотной сети", "n05", "n075"),
        "matrix_vs_dense_05": ("2 · Переход к matrix", "m05", "n05"),
        "gate_on_matrix_05": ("3 · Добавление gate", "mg05", "m05"),
        "xvii_contrast": ("Сумма 1–3 · схема XVII", "mg05", "n075"),
        "gated_vs_dense_05": ("Сумма 2–3 · общий LR", "mg05", "n05"),
        "matrix_lr": ("LR банка", "m05", "m075"),
        "matrix_vs_dense_075": ("Банк при 0,00075", "m075", "n075"),
        "lr_interaction": ("Взаимодействие LR и банка", "m05", "m075", "n075", "n05")
    }
    cells = {}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            axis, name = row['axis'],row['effect']
            group = groups[180701,8192,axis,float(row['cap'])]
            values = [group[k] for k in terms[name][1:]]
            computed = sum((-1)**i*log(x[0]) for i,x in enumerate(values))
            interp = any(lo!=hi for _,lo,hi in values)
            if (not isclose(computed,float(row['delta_nll']),abs_tol=1e-11)
                    or not isclose(100*expm1(computed),float(row['relative_pct']),abs_tol=1e-9)
                    or str(interp)!=row['interpolated']):
                raise ValueError('Incorrect contrast '+name)
            cells[name,axis] = computed, f'{100*expm1(computed):+.3f}%'+(' *' if interp else '')
    if not cells:
        return ''
    result = [[fields[0], f'{cells[key,"tokens"][0]:+.6f}'] +
              [cells[key,axis][1] for axis in ('tokens','seconds','flop')]
              for key,fields in terms.items()]
    return ('<h3>Откуда взялось преимущество в сравнении по схеме XVII</h3>'
            '<p class="flow">На seed 180701 при равном числе целей matrix с gate и LR 0,0005 '
            'опередил narrow с LR 0,00075. После перехода narrow на 0,0005 преимущество исчезло. '
            'Эти пять запусков не дают основания приписывать прежний выигрыш банку.</p>'
            + table(['Изменение','Δ NLL/цель при 8192','Δ PPL по целям','По секундам','По FLOP'],result)
            + '<p>Путь от n075 к mg05 проходит через n05 и m05. Складываются разности средней NLL, '
            'процентные эффекты перемножаются как отношения PPL. Взаимодействие сравнивает эффект смены LR '
            'у matrix и narrow. Это описание одного seed. Переход от n05 к m05 меняет также активную ширину.</p>')


def search_costs(path, records, table):
    if not path.exists():
        return ''
    index = {r['run']:r for r in records if r['seed']==180701 and r['status']=='complete'}
    seen = set()
    values = []
    with path.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            ids = row['ids'].split()
            if seen.intersection(ids) or len(set(ids))!=len(ids) or len(ids)!=int(row['count']):
                raise ValueError('Invalid search group')
            seen.update(ids)
            for field,key in [('targets','tokens'),('train_seconds','seconds'),('wall_seconds','wall_seconds')]:
                if not isclose(float(row[field]),sum(index[x][key] for x in ids)):
                    raise ValueError('Search cost mismatch '+field)
            values.append([row['group'],len(ids),row['targets'],round(float(row['train_seconds'])/60,2),
                           round(float(row['wall_seconds'])/60,2),round(int(row['train_flop'])/1e15,2)])
    if seen!=set(index):
        raise ValueError('Incomplete search ledger')
    return ('<h3>Стоимость подбора на dev · seed 180701</h3>'
            '<p>Для narrow и matrix проверили по семь коротких и четыре длинных рецепта LR. '
            'Каждая сторона получила 385 875 968 целей. Дополнительных архитектурных запусков '
            'у банков больше. Отдельно показан контроль с развязанными копиями.</p>'
            +table(['Группа','Запусков','Целей','Обучение, мин','Полное время, мин','PFLOP'],values)
            +'<p>Суммы по analysis/search.csv. Полное время включает оценивание и диагностику. '
            'Таймер обучения исключает блоки проб A вместе с обновлением оптимизатора на трёх шагах '
            'nf05 и mf05. Расчёт FLOP по числу целей исключает добавочную диагностику.</p>')
