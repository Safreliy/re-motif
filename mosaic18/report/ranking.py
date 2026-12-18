"""Independent dev replay of fixed-step trajectories at a 420 second cut."""
from collections import defaultdict
from math import exp,isclose
import json
from .ledger import read,score,export
from .widths import per_token


def at_time(points, budget=420):
    points = sorted(points)
    for left,right in zip(points,points[1:]):
        lo,t0,v0 = left
        hi,t1,v1 = right
        if lo>=hi or t0>=t1:
            raise ValueError("Non-increasing observations")
        if t0<=budget<=t1:
            weight = (budget-t0)/(t1-t0)
            return dict(lo=lo,hi=hi,t0=t0,t1=t1,alpha=weight,nll=(1-weight)*v0+weight*v1)
    raise ValueError('Budget not bracketed')


def rank(runs,records):
    results = defaultdict(list)
    hashes = {}
    for r in records:
        if (r['status']!='complete' or r['seed']>=180711 or r['target_seconds'] or
                r['steps']!=8192 or r['probe_a'] or r['dev_tokens']!=321863):
            continue
        path = runs/r['run']
        meta = read(path/'meta.json')
        if hashes.setdefault(r['seed'],meta['files'])!=meta['files']:
            raise ValueError('Different long-run inputs')
        times = {m['step']:m['seconds'] for m in map(json.loads,(path/'metrics.jsonl').read_text().splitlines())}
        points = [(8192,r['seconds'],r['dev_nll_sum']/r['dev_tokens'])]
        for file in path.glob('dev_[0-9]*.json'):
            step = int(file.stem[4:])
            dev = read(file)
            score(dev)
            if dev['tokens']!=r['dev_tokens']:
                raise ValueError(file)
            points.append((step,times[step],dev['nll_sum']/dev['tokens']))
        sample = at_time(points)
        cost = per_token(512)
        if r['variant']=='narrow':
            role = 'dense'
        else:
            info = read(path/'ffn.json')
            cost = per_token(info['width'])+6*info['gate_params']
            if info.get('modulation')=='rank8':
                cost += 6*12*8*(1024+info['width'])
            repeated = all(max(info['refs'][role])>1 for role in 'GUD')
            role = 'повторы' if repeated else 'без повторов'
        if abs(r['params']/73425920-1)>.01:
            role = 'вне бюджета'
        cap = per_token(512)*67108864
        flop = at_time([(step,step*8192*cost,nll) for step,_,nll in points],cap)
        results[r['seed']].append(dict(seed=r['seed'],run=r['run'],role=role,params=r['params'],
            **sample,ppl420=exp(sample['nll']),end=r['dev_ppl'],seconds=r['seconds'],
            flop_total=cost*67108864,flop_cap=cap,flop_lo=flop['lo'],flop_hi=flop['hi'],
            flop_alpha=flop['alpha'],flop_ppl=exp(flop['nll'])))
    return {seed:sorted(rows,key=lambda v:(v['nll'],v['params'],v['run'])) for seed,rows in results.items()}


def render(runs,records,table,reference,destination):
    out = []
    ranked = rank(runs,records)
    manifest = destination.parent/'analysis/freeze.json'
    if manifest.exists():
        frozen = read(manifest)
        long = ranked[180701]
        if {r['run'] for r in long}!=set(reference[180701,8192,'seconds',420.]) or len(long)!=11:
            raise ValueError('Incomplete long trajectories')
        for role,key in [('dense','dense_source'),('повторы','bank_source')]:
            if next(r['run'] for r in long if r['role']==role)!=frozen[key]:
                raise ValueError('Freeze differs from selection '+key)
    if ranked:
        export([r for rows in ranked.values() for r in rows],destination)
    for seed,rows in ranked.items():
        check = reference.get((seed,8192,'seconds',420.),{})
        for r in rows:
            if r['run'] in check:
                ppl,lo,hi = check[r['run']]
                if not (isclose(ppl,exp(r['nll'])) and isclose(lo,r['t0']) and isclose(hi,r['t1'])):
                    raise ValueError('420 s replay mismatch '+r['run'])
        out.append(f'<h3>Длинные траектории · seed {seed}</h3>'
                   '<p>Ранжирование по оценке средней NLL на 420-й секунде тренировки с расписанием '
                   'на 8192 шага. Доля показывает положение между соседними оценками по времени. '
                   'Это отбор на dev. В итоговых парах расписание привязано к секундам.</p>')
        out.append(table(['ID','Роль','Шаги','Окно, с','Доля','NLL на цель','PPL за 420 с *','PPL за 8192'],[
            [r['run'],r['role'],f'{r["lo"]}–{r["hi"]}',f'{r["t0"]:.1f}–{r["t1"]:.1f}',f'{r["alpha"]:.3f}',
             f'{r["nll"]:.6f}',f'{exp(r["nll"]):.4f}',f'{r["end"]:.4f}'] for r in rows]))
        out.append('<p>* Линейная интерполяция NLL. Строки показаны по мере завершения обучения. '
                   'Среди кандидатов с повторным использованием проверяется наличие повторов во всех трёх ролях.</p>')
        out.append(table(['ID','Всего PFLOP','Предел PFLOP','Шаги','Доля','PPL при равных FLOP'],[
            [r['run'],f'{r["flop_total"]/1e15:.4f}',f'{r["flop_cap"]/1e15:.4f}',
             f'{r["flop_lo"]}–{r["flop_hi"]}',f'{r["flop_alpha"]:.3f}',
             f'{r["flop_ppl"]:.4f}'+(' *' if 0<r['flop_alpha']<1 else '')] for r in rows]))
        out.append('<p>Предел равен расчётной стоимости 8192 шагов narrow. Звёздочкой отмечена '
                   'интерполяция по числу шагов при постоянной стоимости одной цели в каждой модели.</p>')
        by = {r['run']:r for r in rows}
        effects = []
        for a,b in [('n05','long640'),('m05','long640'),('long640','long640gate'),
                    ('longnp025','longnr05f025'),('longmp025','longmr05f025'),
                    ('longnp025','longmp025'),('longnp025','long640gate')]:
            if a in by and b in by:
                effects.append([a,b]+[f'{100*(by[b][k]/by[a][k]-1):+.3f}%'
                                        for k in ('end','ppl420','flop_ppl','seconds')])
        if effects:
            out.append('<h3>Длинные сравнения</h3><p>Изменение второй модели относительно первой. '
                       'Последняя колонка показывает разницу времени на все 8192 шага.</p>'
                       +table(['База','Модель','Δ PPL по целям','На 420 с *','По FLOP','Δ времени'],effects))
        out.append(lr_comparisons(rows,table))
    return ''.join(out)


def lr_comparisons(rows,table):
    by = {r['run']:r for r in rows}
    result = []
    for side,group in [('n','narrow'),('m','matrix')]:
        candidates = [side+'05',side+'075','long'+side+'p025']
        grouped = 'long'+side+'r05f025'
        if grouped not in by or not all(name in by for name in candidates):
            continue
        for axis,label in [('ppl420','420 с *'),('end','8192 шага')]:
            chosen = min(candidates,key=lambda name: by[name][axis])
            a,b = by[chosen][axis],by[grouped][axis]
            result.append([group,label,chosen,f'{a:.4f}',grouped,f'{b:.4f}',f'{100*(b/a-1):+.3f}%'])
    if not result:
        return ''
    return ('<h3>Раздельный LR против лучшего общего на той же карте</h3>'
            '<p>Лучший общий LR выбран заново для каждого бюджета среди завершённых длинных проверок. '
            'В раздельном режиме LR вне FFN равен 0,0005, внутри FFN — 0,00025. '
            'Звёздочка отмечает интерполяцию NLL по времени.</p>'
            +table(['Сеть','Бюджет','Общий','PPL','Раздельный','PPL','Δ раздельного'],result)
            +'<p>Для matrix ранжирование зависит от бюджета. На 420 с лучший результат '
            'дала раздельная настройка, к 8192 шагам — общий LR 0,0005. '
            'Среди семи длинных запусков с повторным использованием лучшая оценка на 420 с '
            'у ширины 640 без gate с общим LR 0,0005. Преимущество группового LR на одном '
            'из срезов matrix не переносится автоматически на другой банк.</p>')
