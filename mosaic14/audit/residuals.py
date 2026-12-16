"""Check dev-only residual interventions and per-layer summaries for A."""
import json
import math
from statistics import median
if __package__:
    from .paired import MAIN, require, near, evaluation, paired
    from .state import check_digest
else:
    from paired import MAIN, require, near, evaluation, paired
    from state import check_digest


def verify(probe,run,norm):
    cfg = run['config']
    require(probe['version']==1 and probe['split']=='dev' and probe['config']==cfg
            and probe['data_sha256']==run['data'] and cfg['model']['kind']=='hier'
            and cfg['model'].get('stage_norm','rms')==norm and cfg['steps']==4096
            and run['tokens']==4096*8192 and not run['wall'],'A configuration')
    rows = probe['rows']
    require(set(rows)=={'original','swap_norm','remove_skip'},'A actions')
    require(rows['original']['docs']==run['docs'] and len(run['docs'])==60,'A baseline')
    near(evaluation(rows['original']),run['nll'])
    depth = probe['depth']
    ids = [d['id'] for d in run['docs'] if d['n_tokens']>=run['seq']][:cfg['batch']]
    require(depth['doc_ids']==ids and depth['n_tokens']==run['seq']*len(ids)
            and 0<depth['nll']<math.inf,'A depth windows')
    layers = depth['layers']
    require(len(layers)==6,'A layers')
    for layer in layers:
        require(all(0<=layer[k]<math.inf for k in ('residual','x','a','inner','b','grad_residual',
                'grad_a','grad_b')) and 0<=layer['mean_energy_fraction']<=1.000001,'A measurements')
    near(depth['grad_ratio'],layers[0]['grad_residual']/layers[-1]['grad_residual'])
    result = {}
    for key in ('swap_norm','remove_skip'):
        row = rows[key]
        require([d['n_tokens'] for d in row['docs']]==[d['n_tokens'] for d in run['docs']],
                'A articles')
        result[key] = dict(run,docs=row['docs'],ppl=row['ppl'],nll=evaluation(row))
    return result


def residual_section(root,data,table,scored):
    path = root/'a_probe.json'
    if not path.exists():
        return ''
    probes = json.loads(path.read_bytes())
    models = [('hier_both','rms'),('a_layer_norm','layer')]
    require(set(probes)=={f'{m}_{s}' for m,_ in models for s in MAIN},'A probe coverage')
    effects, signals, multiples = [], [], []
    windows = set()
    for model,norm in models:
        baseline,changed,depths = [],[],[]
        for seed in MAIN:
            name = f'{model}_{seed}'
            probe,run = probes[name],data[name]
            require(seed==run['seed'],'A seed')
            check_digest(root,name,probe,scored)
            baseline.append(run)
            changed.append(verify(probe,run,norm))
            depths.append(probe['depth'])
            windows.add(tuple(probe['depth']['doc_ids']))
        for op,title in [('swap_norm','Смена нормы'),('remove_skip','Отключение skip')]:
            result = paired([c[op] for c in changed],baseline)
            if op=='remove_skip':
                multiples.append(f"{math.exp(result['delta_nll']):.2f}".replace('.',','))
            effects.append([model,title,f"{result['delta_pct']:+.2f}",
                            '[{:+.2f}, {:+.2f}]'.format(*result['seed_ci_pct']),
                            '[{:+.2f}, {:+.2f}]'.format(*result['doc_ci_pct']),
                            f"{sum(p['delta_pct']>0 for p in result['pairs'])}/6"])
        for i in range(6):
            values = [median(d['layers'][i][key] for d in depths) for key in
                      ('residual','a','b','grad_residual','grad_a','grad_b','mean_energy_fraction')]
            signals.append([model,i+1,*[f'{v:.4g}' for v in values]])
    require(len(windows)==1,'different A windows')
    n = len(next(iter(windows)))
    return f"""<h3>A · Изменение обученных моделей</h3>
<p>Без адаптации отключение внутреннего остаточного пути увеличило PPL в {multiples[0]} раза
у hier_both и в {multiples[1]} раза у a_layer_norm. В отдельном пилоте без этого пути
модель обучалась с нуля. Сверены все 720 исходных значений NLL по статьям.</p>
<p>На 60 статьях dev сравниваем веса каждой модели до и после замены внутренней
нормировки RMSNorm ↔ LayerNorm или отключения внутреннего остаточного пути.
Положительная Δ PPL означает ухудшение. Эти опыты показывают чувствительность
уже обученных весов. Эффект обучения с другой нормировкой оценивается отдельно.</p>""" + table(
        ['Модель','Изменение','Δ PPL, %','95% seed','95% статьи','Хуже'],effects
    ) + f"""<details><summary>Сигналы и градиенты по глубине</summary>
<p>Медианы по шести seed. На модель взято по одному окну из {n} статей dev,
всего {n*256} целей. Приведены среднеквадратичные значения остаточного потока,
выходов стадий A и B и их градиентов. Последний столбец показывает долю энергии
среднего по каналам в сумме входа и выхода первой стадии.</p>""" + table(
        ['Модель','Слой','Поток','A','B','∇ потока','∇ A','∇ B','Доля'],signals)+'</details>'
