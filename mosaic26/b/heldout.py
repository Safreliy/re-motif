"""Validate public paired aggregates against the 41 frozen weights. No document data."""
import json
from hashlib import sha256
from math import expm1, isclose, isfinite, sqrt
from statistics import fmean, stdev

FREEZE='1e828895079e95e4d34304a19d983021f81957e3739bdfb1152a9bfe13e9aa64'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(a,b):
    require(isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),f'{a} differs from {b}')


def verify(plan_bytes, raw):
    require(sha256(plan_bytes).hexdigest()==FREEZE,'wrong freeze')
    plan=json.loads(plan_bytes)
    exported=json.loads(raw)
    def summaries(obj):
        if isinstance(obj,dict):
            if {'primary','secondary','primary_extension','direct'}<=obj.keys():
                yield obj
            for item in obj.values():
                yield from summaries(item)
        elif isinstance(obj,list):
            for item in obj:
                yield from summaries(item)
    data,=summaries(exported)
    for obj in (exported,data):
        require(obj.get('complete',True) is True,'partial export')
        for key in ('completed_checkpoints','total_checkpoints','ready_checkpoints'):
            require(obj.get(key,41)==41,'wrong checkpoint count')
        require(obj.get('freeze_sha256',FREEZE)==FREEZE,'wrong freeze reference')
    compact='split_sha256' not in data
    if compact:
        require(data['completed_checkpoints']==41 and sha256(raw).hexdigest()=='64b1bf9cbf68bb6ca05377bf1b33d1d1648e9ae0d5ceab6bda00b1eb83e7e032','unverified compact export')
    else:
        require(data['split_sha256']==plan['data']['test']['sha256'],'split')
    require(data['freeze_sha256']==FREEZE,'binding')
    require(data['test_execution']=='cpu_fp32' and data['confirmatory_seed_count'] is True,'mode')
    require((data['bootstrap_seed'],data['bootstrap_repeats'])==(26026,10000),'bootstrap')
    weights={(r['candidate'],r['seed']):r['weight_sha256'] for r in plan['runs']}
    seen={}
    def score(k,s,h,v):
        require((weights[k,s]==h or (compact and h is None)) and isfinite(v) and v>0,'wrong checkpoint or score')
        close(seen.setdefault((k,s),v),v)

    def check(row,seeds,pair=None):
        require(row['docs']==64 and row['bytes_per_start']==262144,'panel size')
        require(set(row['starts'])==set(map(str,seeds)),'seeds')
        w=dict(zip(pair,[1,-1])) if pair else {'ab':1,'tree':-1,'spec':-1,'mid':1}
        require(row['weights']==w,'contrast')
        if pair:
            require(row['pair']==pair,'pair')
        delta=[]
        for seed in seeds:
            start=row['starts'][str(seed)]
            if pair:
                for side,k in zip(('left','right'),pair):
                    score(k,seed,start.get(side+'_sha256'),start[side+'_nll'])
            else:
                for k in w:
                    score(k,seed,start.get('weight_sha256',{}).get(k),start['nll'][k])
            delta.append(sum(seen[k,seed]*v for k,v in w.items()))
            close(delta[-1],start['delta_nll'])
        if pair:
            for side,k in zip(('left','right'),pair):
                close(row[side+'_nll'],fmean(seen[k,s] for s in seeds))
            close(row['delta_byte_ppl_percent'],100*expm1(fmean(delta)))
        close(row['delta_nll'],fmean(delta))
        lo,hi=row['article_ci95']
        require(isfinite(lo) and isfinite(hi) and lo<=hi and 0<=row['article_p_two_sided']<=1,'article statistics')
        n=len(seeds)
        if n>1:
            close(row['seed_sd'],stdev(delta))
        if n>=3:
            half={3:4.303,5:2.776}[n]*stdev(delta)/sqrt(n)
            for x,y in zip(row['seed_t_ci95'],[fmean(delta)-half,fmean(delta)+half],strict=True):
                close(x,y)
        else:
            require(row['seed_t_ci95'] is None,'unexpected interval')

    check(data['primary'],plan['seeds'],plan['primary'])
    for name,seeds in [('additional_starts',[28,29]),('all_starts',[25,26,27,28,29])]:
        check(data['primary_extension'][name],seeds,plan['primary'])
    for row,pair in zip(data['secondary'],plan['secondary'],strict=True):
        check(row,plan['seeds'],pair)
    check(data['tree_specialization_interaction'],plan['seeds'])
    family=data['secondary']+[data['tree_specialization_interaction']]
    running=0.
    for i,row in enumerate(sorted(family,key=lambda x:x['article_p_two_sided'])):
        running=max(running,min(1.,(len(family)-i)*row['article_p_two_sided']))
        close(row['article_p_holm'],running)
    for row,ref in zip(data['direct'],plan['direct'],strict=True):
        require(all(row[k]==v for k,v in ref.items() if not compact or k in ('pair','metric','control','steps','seed','budget_by_arm')),'direct plan')
        a,b=ref['budget_by_arm']
        close(row['budget_difference_percent'],100*(a/b-1))
        check(row['analysis'],[25],ref['pair'])
    require(len(seen)==41 and seen.keys()==weights.keys(),'incomplete test')
    return data


def num(v,n=6):
    return f'{v:.{n}f}'.replace('.',',')


def interval(values):
    return ' … '.join(map(num,values)) if values else '—'


def summary(data):
    r=data['primary']
    x=data['primary_extension']
    verdict=('Оба интервала ниже нуля.' if max(r['article_ci95'][1],r['seed_t_ci95'][1])<0 else
             'Устойчивое преимущество ABC по обоим интервалам не подтверждено.')
    return (f"На независимом тесте CPU FP32 по 64 статьям на стартах 25–27 NLL модели ABC составила "
            f"{num(r['left_nll'])}, Tree — {num(r['right_nll'])} нат/байт. Разность ABC − Tree равна "
            f"{num(r['delta_nll'])}. 95% интервал по статьям [{interval(r['article_ci95'])}], "
            f"по стартам [{interval(r['seed_t_ci95'])}]. {verdict} На дополнительных стартах 28–29 "
            f"разность равна {num(x['additional_starts']['delta_nll'])}, на всех пяти — "
            f"{num(x['all_starts']['delta_nll'])} нат/байт.")


def section(data,grid,digest,audit):
    p=data['primary']
    x=data['primary_extension']
    groups=[('25–27',p),('28–29',x['additional_starts']),('25–29',x['all_starts'])]
    result='<section id="test"><h2>Независимый тест byte LM</h2><aside>'+summary(data)+'</aside>'
    result+=('<p>После перерыва E повторно использовал 28 сохранённых оценок. Для каждой из 41 модели сверены вариант и старт по списку '
             'из c/main-freeze.json. Контроль Tree выбран по калибровке до теста. Основной вывод относится к трём '
             'исходным парам. Две дополнительные и объединённые пять пар описательны. Меньшая NLL лучше.</p>')
    result+=grid(['Старты','ABC','Tree','ΔNLL','ΔPPL, %','SD стартов','95% по статьям','95% по стартам','p статей'],
                 [[k,*[num(r[t]) for t in ('left_nll','right_nll','delta_nll','delta_byte_ppl_percent','seed_sd')],
                   interval(r['article_ci95']),interval(r['seed_t_ci95']),num(r['article_p_two_sided'])] for k,r in groups])
    result+=grid(['Старт','ABC','Tree','ABC − Tree'],[[s,num(r['left_nll']),num(r['right_nll']),num(r['delta_nll'])]
                 for s,r in sorted(x['all_starts']['starts'].items())])
    result+=('<p>Для 262 144 целевых байтов на старт использована парная перевыборка статей после усреднения '
             'по стартам, 10 000 повторов. Интервал Стьюдента JOINT рассчитывается от трёх стартов. '
             'Интервалы по статьям приводятся без поправки, p для 13 вторичных сравнений скорректированы по Холму.</p>')
    result+='<h3>Вторичные сравнения, старты 25–27</h3>'
    result+=grid(['Разность','ΔNLL','95% по статьям','95% по стартам','p Холма'],
                 [[' − '.join(r['pair']) if 'pair' in r else '(AB − Tree) − (Spec − Mid)',num(r['delta_nll']),
                   interval(r['article_ci95']),interval(r['seed_t_ci95']),num(r['article_p_holm'])]
                  for r in data['secondary']+[data['tree_specialization_interaction']]])
    result+=('<p>При равном объёме текста ABC опережает Dense на 0,006485 нат/байт. Оба интервала '
             'для этой вторичной пары ниже нуля. Относительно Mid, MoE и Spec преимущество по статьям '
             'сохраняется после поправки Холма, но интервалы по стартам включают ноль.</p>'
             '<p>Добавление специализации к Tree даёт −0,000259 нат/байт. Взаимодействие Tree и '
             'специализации не подтверждено. Замена независимых выровненных матриц общим банком '
             'даёт −0,001858. Интервал по стартам достигает +0,000088, поэтому вывод о переносе '
             'чувствителен к инициализации. У остаточной связи преимущества не выявлено.</p>'
             '<p>У ABC на 21,02% меньше параметров, чем у Wide. Верхняя граница разности NLL '
             'по статьям ниже допуска +0,005, но по стартам она достигает +0,015295. Поэтому '
             'сохранение качества в пределах допуска на новых стартах не установлено. '
             'Число параметров характеризует объём весов при одной точности. Пиковая память зависит '
             'также от активаций и оптимизатора.</p>')
    result+='<h3>Сопоставимые бюджеты, только старт 25</h3>'
    result+=grid(['Контроль','Бюджет','Отклонение ABC, %','NLL ABC','NLL контроля','ΔNLL','95% по статьям'],
                 [[r['control'],'Время' if r['metric']=='train_seconds' else 'Активные FLOP',
                   num(r['budget_difference_percent']),num(a['left_nll']),num(a['right_nll']),num(a['delta_nll']),
                   interval(a['article_ci95'])] for r in data['direct'] for a in [r['analysis']]])
    result+=('<p>При близком времени обучения ABC уступает обоим контролям. При близких активных '
             'матричных FLOP ABC опережает Dense, а интервал сравнения с Tree включает ноль. '
             'Экономия от повторного использования внутри ABC не обеспечила общего выигрыша по скорости.</p>')
    return result+('<p>Сравнения бюджетов на одном старте описательны. B сверил SHA сводки и фиксации, средние, '
                   'интервалы стартов и поправку Холма. Интервалы статей взяты из агрегатов E. Отдельные SHA весов и потока в сводке отсутствуют. Их сверка относится к этапу фиксации и исполнению E. '+audit+
                   ' Порядок сверки приведён в JOINT/GIT-CPU-HANDOFF.md. SHA-256 файла e/metrics/byte-lm-test.json '
                   +digest+'.</p></section>')


def publication(e,c,receipt,grid):
    raw=(e/'metrics/byte-lm-test.json').read_bytes()
    digest=sha256(raw).hexdigest()
    require(digest==receipt['test_sha256'],'changed public test file')
    proof=json.loads((e/'metrics/byte-lm-test-receipt.json').read_bytes())
    require(proof['aggregate_sha256']==digest and proof['freeze_sha256']==FREEZE and
            proof['completed_checkpoints']==41 and proof['exit_code']==0 and proof['test_execution']=='cpu_fp32','execution receipt')
    data=verify((c/'main-freeze.json').read_bytes(),raw)
    audit=receipt['audit_c']
    return section(data,grid,digest,audit),summary(data)+' '+audit
