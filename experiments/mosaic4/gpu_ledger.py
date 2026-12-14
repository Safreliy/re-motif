"""Rebuild a time-weighted ledger from on-machine telemetry and immutable plan windows."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from gpu_summary import telemetry

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'


from datetime import datetime, timezone


def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='milliseconds')


def label(name):
    fixed={
        'a01':'Валидация Q4 и CNN',
        'a02':'Валидация CNN с аугментацией',
        'a03':'Профиль графов и голова без графа',
        'a04':'Валидация необученной библиотеки',
        'b03':'Точность поиска при смене пакета и формата чисел',
        'p01':'Внешняя валидация 32 карт каждого поиска',
        'p02':'Чистый замер вывода готовых моделей',
        'p03':'Обучение CNN с CUDA Graphs и без захвата',
        'p04':'Имитация полного объёма на повторах source',
        'p05':'Захват поиска карт в CUDA Graphs',
        'rtx':'Повтор декодированных NM4 на RTX',
        'rtx2':'Повтор несовпадающих между CPU и RTX прогнозов',
        'z01':'Валидация CNN и Q4 при K=5',
        'z02':'Контроли на source при K=100',
        'z03':'Контроли на source при K=20',
        'z30':'Вклад отбора и весов на валидации',
        'z40':'Перенос внутри source с исключением пар категорий, dag',
        'z41':'Перенос внутри source с исключением пар категорий, spatial',
        'z42':'Сравнение отбора 80/20 и 5-fold на исключённых задачах, dag',
        'z43':'Сравнение отбора 80/20 и 5-fold на исключённых задачах, spatial',
        'z50':'Перестановка патчей и цветовые абляции на валидации',
        'z60':'Профиль сборки и кеширования графов на source',
        'z70':'Вложенные бюджеты 8–128 карт на исключённых задачах, dag',
        'z71':'Вложенные бюджеты 8–128 карт на исключённых задачах, spatial',
        'z80':'Перенос с обменом весами и случайной таблицей, dag',
        'z81':'Перенос с обменом весами и случайной таблицей, spatial',
        'z90':'Два и четыре поколения библиотеки при одном бюджете, dag',
        'zd0':'Проверка 1200 моделей z90 из NM4 на RTX',
        'ze0':'Сквозной повтор f01, h01, t100 и t200 в чистой папке',
        'zf0':'Четыре циклических сдвига, плоские RGB-патчи',
        'zf1':'Четыре циклических сдвига, dag',
        'zf2':'Четыре циклических сдвига, spatial',
        'za0':'Калибровка времени поиска без повторного обучения головы',
        'za1':'Лимит времени поиска, dag',
        'za2':'Лимит времени поиска, spatial',
        'zb0':'Сравнение числа зон, линейный контроль по патчам',
        'zb1':'Сравнение числа зон и проекции, dag',
        'zb2':'Сравнение числа зон и проекции, spatial',
        'z20':'Поиск spatial на задачах source',
        'z21':'Поиск dag на задачах source',
        'u01':'Валидация 80/20 и пяти блоков',
        'i01':'Обучение и проверка исходного ядра III на source',
        'x02':'Перенос исходного III на RGB при K=100',
        'x03':'Перенос исходного III на RGB при K=20',
        'v01':'Дополнительные seed 5–19, обучение spatial',
        'v02':'Дополнительные seed 5–19, обучение dag'
    }
    if name in fixed:
        return fixed[name]
    if name.startswith("zc"):
        idx=int(name[-1])
        return "Длительность обучения на source, "+("dag" if idx<3 else "spatial")+", "+("повтор 300","60 шагов","1500 шагов")[idx%3]
    if name.startswith('y'):
        return 'Калибровка времени '+('spatial' if name in ('y01','y02') else 'dag')+', K='+('100' if name in ('y01','y03') else '20')
    if name.startswith('z1'):
        j=2*int(name[-1])
        return f'Контроли на source c{j:02} и c{j+1:02} при K=400'
    if name.startswith('t'):
        k={'1':'100','2':'20','3':'5','4':'500','5':'весь train'}[name[1]]
        methods={'0':'Обе пары spatial и dag','1':'Все контроли' if name[1] in '45' else 'Случайная библиотека, фиксированные связи и дискретные карты',
                 '2':'Ограниченные связи, поломки, свободные веса и линейные контроли','3':f'CNN с аугментацией и без, seed {name[-1]}'}
        return methods[name[2]]+', K='+k
    if name.startswith('v'):
        lo=5*(int(name[-1])+1)
        return f'Обе пары, seed {lo}–{lo+4}, K={100 if name[1]=="1" else 20}'
    if name.startswith('w'):
        return 'Сравнение по общему лимиту MAC, K='+('100' if name=='w100' else '20')
    slot={'b':'базовая схема','c':'64 предложения','d':'1500 шагов','e':'ridge 0,01','f':'spatial','g':'mesh','h':'dag'}
    if name[0] in slot:
        return ('Обучение на source, ' if name.endswith('01') else 'Валидация, ')+slot[name[0]]
    raise ValueError(name)


def get(path):
    return json.loads(path.read_bytes())


def records(stem):
    if stem.with_suffix('.jsonl').exists():
        yield from (json.loads(line) for line in stem.with_suffix('.jsonl').read_text().splitlines())
    else:
        yield from (get(p) for p in sorted(stem.glob('[0-9]*.json')))


def aggregates(root):
    groups=defaultdict(list)
    steps={}
    for p in sorted(root.glob('*.done')):
        for row in records(p.with_suffix('')):
            if row.get('method') in ('source','fold_source','deep_source') and 'config' in row:
                variant='grow' if row['config']['grow'] else 'static'
                if row['method']=='deep_source':
                    variant+='_'+str(row['rounds'])
                key=(p.stem,variant,0)
                config=row['config']
                steps[key]=config['steps']
                donors=len(row.get('donors',range(10)))
                rounds=len(row['log'])
                train=donors*config['batch']*config['steps']
                scores=rounds*(donors+2*config['population'])*donors*(160+250)
                groups[key].append((row['seconds'],train+scores,rounds*config['population'],row['peak_bytes']))
            elif p.stem.startswith(('t','x')) and 'log' in row:
                key=('c10' if row['task']=='c10all' else 'c100',row['method'],row['k'])
                log=row['log']
                steps[key]=log.get('steps',0)
                # Include the selection/refit pipeline, exclude additional untied-weight fine-tuning.
                duration=log.get('search_s',log['fit_s'])
                groups[key].append((duration,log['images'],len(log.get('correct',[])),log['peak_bytes']))
    for (series,method,k),rows in sorted(groups.items()):
        seconds,images,candidates,memory=zip(*rows)
        yield dict(series=series,method=method,k=k,runs=len(rows),steps_per_run=steps[series,method,k],seconds=sum(seconds),
                   median_s=statistics.median(seconds),images=sum(images),images_s=sum(images)/sum(seconds),
                   candidates=sum(candidates),candidates_h=sum(candidates)*3600/sum(seconds),
                   peak_bytes=max(memory))


def ledger(root=ROOT,final=False):
    samples=sorted(r for f in root.glob('monitor_*.json') for r in get(f))
    assert all(t[0]<u[0] for t,u in zip(samples,samples[1:]))
    assert all(len(r)==5 and 0<=r[1]<=100 and min(r[2:])>=0 for r in samples)
    events=[]
    for path in list(root.glob('*.done'))+list(root.glob('*.first_failure')):
        event=get(path)
        name=path.stem
        assert hashlib.sha256((root/(name+'.plan')).read_bytes()).hexdigest()==event['sha256']
        assert event['end']>event['start']
        assert (event['code']==0)==(path.suffix=='.done')
        events.append(dict(name=name,label=label(name),start_utc=utc(event["start"]),end_utc=utc(event["end"]),**event,**telemetry(samples,event['start'],event['end'])))
    events.sort(key=lambda x:x['start'])
    gaps=[]
    for a,b in zip(events,events[1:]):
        assert a['end']<=b['start']
        if b['start']>a['end']:
            gaps.append([a['end'],b['start']])
    if final:
        first=get(root/'runner.json')['start']
        last=get(root/'stopped.json')['end']
        assert first<=events[0]['start'] and events[-1]['end']<=last
        gaps=[[first,events[0]['start']],*gaps,[events[-1]['end'],last]]
    else:
        first,last=events[0]['start'],events[-1]['end']
    idle=sum(b-a for a,b in gaps)
    assert abs(idle+sum(row['seconds'] for row in events)-(last-first))<.01
    overall=telemetry(samples,first,last)
    return dict(start=first,end=last,start_utc=utc(first),end_utc=utc(last),latency=get(root/"p02/latency.json"),final=final,overall=overall,idle_s=idle,
                gaps=gaps,samples=samples,queues=events,throughput=list(aggregates(root)))


if __name__=='__main__':
    import sys
    result=ledger(final='--final' in sys.argv)
    (ROOT/'ledger.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(result['overall'],result['idle_s'])
