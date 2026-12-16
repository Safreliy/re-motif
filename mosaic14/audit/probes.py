"""Replay D decisions and count train-tail accesses, including repeated scoring."""
from collections import Counter
import json
import math
from random import Random

if __package__:
    from .paired import require, near, evaluation, paired, MAIN
else:
    from paired import require, near, evaluation, paired, MAIN


def gradient_record(grad, candidates):
    a,b = grad['anchors']
    parent = grad['parent']
    require(a < b and (parent,a) in candidates and (parent,b) in candidates
            and grad['site'] in (a,b) and abs(grad['median_cos']) <= 1.00001,
            'D gradient anchors')


def replay(rows):
    start,end = rows[0],rows[-1]
    cfg = start['config']
    opts = cfg['evolution']
    rule = opts['rule']
    n = min(cfg['batch'],opts.get('probe_batch',4))*cfg['model'].get('seq',256)
    offset = 40250412 - 9*(n+1)
    records = [r for r in rows if r['event']=='evolution']
    require(all(len(r['events'])==1 for r in records), 'D event count')
    events = [(r['step'],r['events'][0]) for r in records]
    require([s for s,e in events]==[cfg['steps']//4,cfg['steps']//2,cfg['steps']], 'D schedule')
    require(offset>end['tokens'], 'D probes overlap training')
    routes = sum(start['routes'],[])
    require(Counter(routes)==Counter({i:3 for i in range(8)}),'D initial multiplicities')
    lineage = []
    adapt = score = 0
    unique = 9*n
    seconds = 0.
    changes = []
    for i,(step,e) in enumerate(events):
        require(e['train_offset']==offset+i*4*(n+1) and e['batch_tokens']==n,'D train tail')
        require(0<e['seconds']<end['train_s'],'D probe time')
        seconds += e['seconds']
        if i==2:
            require(records[i]['routes']==end['routes'], 'D intervention routes')
            require(e['op']=='intervene' and len(e['nll'])==len(lineage),'D intervention')
            for edge,t in zip(lineage,e['nll']):
                require(all(t[k]==v for k,v in edge.items()),'D intervention edge')
                changes.append([t[k]-e['baseline'] for k in ('prune','merge','swap')])
            require(e['score_tokens']==n*(1+3*len(lineage)),'D final score count')
            score += e['score_tokens']
            continue
        require(e['op']=='fork' and e['rule']==rule,'D fork')
        probes = e['probes']
        parents = sorted(a for a,count in Counter(routes).items() if count==3)
        if rule=='unchanged' and i:
            parents = parents[1:]
        candidates = [(a,j) for a in parents for j,v in enumerate(routes) if v==a]
        require([(p['parent'],p['site']) for p in probes]==candidates,'D candidates')
        for p in probes:
            near(p['delta_nll'],p['nll']-e['baseline'])
        grad = e['gradient']
        gradient_record(grad, candidates)
        choices = dict(loss=min(range(len(probes)),key=lambda j:probes[j]['nll']),
                       gradient=candidates.index((grad['parent'],grad['site'])),
                       random=Random(cfg['seed']*100+i).randrange(len(probes)))
        require(e['choices']==choices and e['selected']==choices.get(rule),'D choices')
        if rule!='unchanged':
            parent,site = candidates[choices[rule]]
            routes[site] = i+8
            lineage.append(dict(parent=parent,site=site,child=i+8,step=step))
        require(sum(records[i]['routes'],[]) == routes, 'D fork routes')
        require(e['lineage']==lineage and e['active']==len(set(routes)),'D lineage')
        batch_total = n*(len(probes)+1)
        require(e['adapt_tokens']==3*batch_total and e['score_tokens']==batch_total,'D probe count')
        adapt += e['adapt_tokens']
        score += e['score_tokens']
        causal = e.get('causal')
        require(bool(causal)==bool(opts.get('causal')),'D causal flag')
        if causal:
            b = causal['batch_tokens']
            require(b==8192 and causal['train_offset']==offset-(2-i)*72*(b+1)
                    and causal['train_offset']>end['tokens'],'D causal tail')
            require(causal['adapt_tokens']==320*b and causal['score_tokens']==64*b
                    and 0<causal['seconds']<=e['seconds'],'D causal cost')
            for trial in causal['trials']:
                require(trial['selected']==choices.get(trial['rule']),'D continuation')
            adapt += causal['adapt_tokens']
            score += causal['score_tokens']
            unique += 72*b
    require(seconds<end['train_s'] and routes==sum(end['routes'],[]),'D final state')
    require(all(math.isfinite(x) for c in changes for x in c),'D interventions')
    return dict(adapt=adapt,score=score,unique=unique,seconds=seconds,lineage=lineage,changes=changes)


def site_summary(decisions):
    output = []
    for rule in ('gradient','loss','random'):
        series = decisions.get(rule,{})
        if set(series)!=set(MAIN):
            return []
        pairs = [pair for seed in MAIN for pair in series[seed]]
        require(all(len(v)==2 for v in series.values()),'D forks per seed')
        n = len(pairs)
        counts = [sum(site%4<2 for site,_ in pairs),sum(site>=16 for site,_ in pairs),
                  sum(delta>0 for _,delta in pairs)]
        output.append([rule,*(f'{v}/{n}' for v in counts),f'{min(d for _,d in pairs):+.5f}'])
    return output


def probe_section(root,data,table):
    summary, effects, costs = [], [], {}
    decisions = {}
    for name,run in sorted(data.items()):
        if run['config']['model']['kind']!='evolution':
            continue
        rows = list(map(json.loads,(root/name/'metrics.jsonl').read_bytes().splitlines()))
        d = replay(rows)
        if run['seed'] in MAIN and name in {f'evo_{rule}_{run["seed"]}' for rule in ('loss','gradient','random','unchanged')}:
            rule = run['config']['evolution']['rule']
            require(name == f'evo_{rule}_{run["seed"]}', 'D run name')
            cost = (d['unique'], d['adapt'], d['score'])
            require(cost == (9216,144384,49152 if rule=='unchanged' else 55296), 'D main cost')
            costs[rule] = cost
            decisions.setdefault(rule,{})[run['seed']] = [
                (edge['site'],change[0]) for edge,change in zip(d['lineage'],d['changes'])]
        summary.append([name,run['tokens'],d['unique'],d['adapt'],d['score'],
                        f"{d['seconds']:.3f}",f"{100*d['seconds']/run['seconds']:.2f}"])
        for edge,delta in zip(d['lineage'],d['changes']):
            site = edge['site']
            effects.append([name,edge['step'],f"{edge['parent']} → {edge['child']}",
                            f'{1+site//4} / {1+site%4}',*[f'{x:+.5f}' for x in delta]])
    if not summary:
        return ''
    note = ''
    if len(costs) == 4:
        note = """<p>В проверенных основных запусках D все четыре правила использовали 9 216 разных
позиций для проб. На адаптацию пришлось 144 384 дополнительных предъявления токенов,
на оценку при выборе — 48 128. Финальная диагностика заняла ещё 7 168 предъявлений
при двух разделениях и 1 024 у unchanged. Разница в 6 144 приходится на шесть
вмешательств после обучения. Их время входит в измеренную стоимость.</p>"""
    sites = site_summary(decisions)
    if sites:
        note += ('<h3>Где появились новые блоки</h3>'
                 '<p>Каждое правило приняло по два решения на каждом из шести seed. '
                 'Одно решение может одновременно относиться к первой стадии и к слоям 5–6. '
                 'После обучения каждый вызов по очереди возвращали родителю на одном '
                 'отдельном пакете train. Рост NLL показывает зависимость модели от нового '
                 'блока. Для оценки качества выбора на новых данных нужны парные сравнения.</p>'
                 + table(['Правило','Первая стадия','Слои 5–6','NLL выросла','Мин. ΔNLL, нат/токен'],sites))
    return """<h3>D · Цена решений и судьба потомков</h3>
<p>На четверти и половине обучения проверены 24 и 21 варианта разделения.
Каждый вариант и контроль делают три шага адаптации. Пробы используют отдельный хвост train.
Основной бюджет одинаков, суммарная обработка токенов у D выше. Одни и те же позиции
проходят через несколько ветвей. Время проб уже входит во время обучения.
Причинный пилот включает также длинные продолжения.</p>""" + note + """
<details><summary>Дополнительные обращения к train по запускам</summary>""" + table(
        ['Запуск','Основные цели','Разных целей проб','Адаптация','Оценка','Пробы, с','Доля времени, %'],summary
    ) + """</details><details><summary>Разделения и проверка конечного состояния</summary>
<p>Для каждого потомка показана разность NLL в натах на токен после вмешательства
на одном отдельном пакете train. Положительное значение означает ухудшение.
При удалении вызов возвращается родителю, при слиянии родителю передаётся треть
веса потомка, при обмене два адреса меняются местами. Слои и порты считаются с единицы.</p>""" + table(
        ['Запуск','Шаг','Адреса','Слой / порт','Удаление','Слияние','Обмен'],effects) + '</details>'


def check_interventions(record,run,edges):
    require(record['split']=='dev' and record['data_sha256']==run['data']
            and record['steps']==run['config']['steps']==4096
            and record['seed']==run['seed'] and record['lr']==run['config']['lr']==.0015
            and record['rule']==run['config']['evolution']['rule']=='loss'
            and run['tokens']==4096*8192 and not run['wall'],'D dev identity')
    base = record['baseline']
    near(evaluation(base),run['nll'])
    require(base['docs']==run['docs'] and len(base['docs'])==60 and base['n_tokens']==321863,
            'D baseline mismatch')
    require(len(edges)==len(record['interventions'])==2,'D edge count')
    result = {}
    for i,(edge,actual) in enumerate(zip(edges,record['interventions'])):
        require(edge['child']==8+i and edge['step']==1024*(i+1)
                and all(actual[k]==v for k,v in edge.items()),'D dev lineage')
        for op in ('prune','merge','swap'):
            row = actual[op]
            nll = evaluation(row)
            require([d['n_tokens'] for d in row['docs']]==[d['n_tokens'] for d in base['docs']],
                    'D intervention lengths')
            result[edge['child'],op] = dict(run,docs=row['docs'],ppl=row['ppl'],nll=nll)
    return result


def dev_interventions(root,data,table):
    path = root/'evo_probe.json'
    if not path.exists():
        return ''
    records = json.loads(path.read_bytes())
    require(sorted(x['seed'] for x in records)==list(MAIN),'D intervention seed coverage')
    controls = []
    cases = {}
    for record in sorted(records,key=lambda x:x['seed']):
        name = f"evo_loss_{record['seed']}"
        training = list(map(json.loads,(root/name/'metrics.jsonl').read_bytes().splitlines()))
        edges = replay(training)['lineage']
        run = data[name]
        controls.append(run)
        for key,value in check_interventions(record,run,edges).items():
            cases.setdefault(key,[]).append(value)
    rows = []
    labels = dict(prune='Удаление',merge='Слияние',swap='Обмен')
    for (child,op),variants in cases.items():
        comp = paired(variants,controls)
        changes = [pair['delta_pct'] for pair in comp['pairs']]
        rows.append([child,labels[op],*[f'{v:+.2f}' for v in changes],
                     f"{comp['delta_pct']:+.2f}",'[{:+.2f}, {:+.2f}]'.format(*comp['seed_ci_pct']),
                     '[{:+.2f}, {:+.2f}]'.format(*comp['doc_ci_pct']),
                     f"{sum(v>0 for v in changes)}/6"])
    return """<h3>D · Вмешательства в обученные модели на полном dev</h3>
<p>Каждую версию сравниваем с исходной evo_loss того же seed по 60 статьям.
Положительная разность PPL означает ухудшение. Потомок 8 появился на шаге 1 024,
потомок 9 — на шаге 2 048. У первого было больше времени на адаптацию, поэтому
разница между ними не позволяет изолировать качество выбора. Назначение потомков
сверено с журналами разделения, исходные потери совпали с конечными по каждой статье.
Это дополнительная диагностика вне закрытой оценки.</p>""" + table(
        ['Потомок','Действие',*map(str,MAIN),'Δ PPL, %','95% seed','95% статьи','Хуже'],rows)
