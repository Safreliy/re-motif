"""Frozen evaluation. Only aggregate small summaries, without text or weights."""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import hashlib
import json
import math
import random

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'sources/final'
PIN='5317'
DIGEST='f831023571d96128bad2413b4a3dbde37f777858ca4a48588755a0a22bd05646'


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sql_drop(a,b):
    """Accuracy of reference b minus candidate a in pp, clustered by DB."""
    blocks=defaultdict(list)
    for x,y in zip(a['rows'],b['rows'],strict=True):
        require(x['id']==y['id'] and x['gold']==y['gold'] and x['db_sha256']==y['db_sha256'],'SQL pair')
        blocks[x['db_sha256']].append(y['correct']-x['correct'])
    choices=Counter((len(v),sum(v)) for v in blocks.values())
    dist={(0,0):1}
    for _ in blocks:
        tmp=Counter()
        for (n,d),weight in dist.items():
            for (k,v),mult in choices.items():
                tmp[n+k,d+v]+=mult*weight
        dist=tmp
    mass=Counter()
    for (n,d),v in dist.items():
        mass[Fraction(100*d,n)]+=v
    def percentile(q):
        count=0
        for key in sorted(mass):
            count+=mass[key]
            if count*40>=q*sum(mass.values()):
                return float(key)
    return [100*(b['correct']-a['correct'])/a['n'],percentile(1),percentile(39)]


def language(group,candidate,reference):
    strata=defaultdict(list)
    for row in sorted(group['rows'],key=lambda r:r['id']):
        a,b=(row['metrics'][k] for k in (candidate,reference))
        require(a['targets']==b['targets'] and 0<a['targets']<=255,'targets')
        strata[row['domain']].append((a['nll']-b['nll'],a['targets']))
    groups=[strata[k] for k in sorted(strata)]
    rows=sum(groups,[])
    def rate(sample):
        return 100*math.expm1(math.fsum(x for x,n in sample)/sum(n for x,n in sample))
    rng=random.Random(1919)
    samples=sorted(rate([rng.choice(g) for g in groups for _ in g]) for _ in range(5000))
    out={'growth':[rate(rows),samples[125],samples[4874]]}
    if len(rows)==4:
        exact=sorted(map(rate,product(rows,repeat=4)))
        out.update(exact=[exact[6],exact[249]],omit=[rate(rows[:i]+rows[i+1:]) for i in range(4)])
    return out


def routed():
    path=ROOT/'final_manifest.json'
    require(sha(path)==DIGEST,'freeze hash')
    manifest=json.loads(path.read_bytes())
    d=json.loads((SRC/'network_frozen_test.json').read_bytes())
    sql=json.loads((SRC/'sql_test.json').read_bytes())
    require(d['frozen_sha256']==manifest['routed']['config_sha256'] and d['split']=='test','configuration')
    require(d['sql_sha256']==sha(SRC/'sql_test.json') and sql['source']==manifest['sql']['source_sha256'],'SQL source')
    require(d['tokenizer']==sql['tokenizer']==manifest['teacher']['tokenizer_sha256'],'tokenizer')
    require(set(d['sql'])==set(manifest['routed']['variants']),'models')
    for key,part in [('tech',d),('prose',d['prose'])]:
        spec=manifest['language'][key]
        lo,hi=spec['ids_inclusive']
        require([r['id'] for r in part['rows']]==list(range(lo,hi+1)) and part['data']==spec['sha256'],'language split')
        require(set(part['summary'])==set(d['sql']),'language models')
    return manifest,d,sql


def validate_sql(result,sql):
    require(result['n']==len(sql['tasks'])==24,'SQL size')
    for row,task in zip(result['rows'],sql['tasks'],strict=True):
        require(row['id']==task['id'] and row['gold']==task['gold'] and row['correct']==int(row['pred']==task['gold']),'SQL label')
        require(task['choices']==[357,417,351,414],'SQL mask')
    require(sum(x['correct'] for x in result['rows'])==result['correct'],'SQL accuracy')


def gpu(manifest,d,sql,variant):
    suffix='k176' if variant=='bank40' else 'm8'
    records=list(map(json.loads,(SRC/f'frozen_test_{suffix}_compacthot.jsonl').read_bytes().splitlines()))
    def one(name):
        x,=[x for x in records if x['event']==name]
        return x
    a=one('start')['args']
    require(str(a['release'])==PIN and a['frozen_split']=='test' and a['ordered_bank'] and a['compact_ple'] and a['hot'] and a['sliced_attn'],'mode')
    require((a['dense'],a['chunk'],a['cap'],a['ple'],a['contexts'])==(4,256,0,1,[]),'precision')
    receipt=one('frozen_inputs')['receipt']
    require(receipt['variants']=={variant:d['manifest']['variants'][variant]},'receipt')
    hot=one('hot_rows')
    for key in ('ids_sha256','rows_sha256'):
        require(hot[key]==manifest['gpu']['ple_artifacts_sha256'][key],'hot rows')
    loaded=one('loaded')
    require(loaded['registered_cpu']==loaded['ple_cpu_bytes']==0,'CPU storage')
    key='gpu_'+suffix
    d['sql'][key]=one('sql')
    validate_sql(d['sql'][key],sql)
    for name,group in [('pilot',d),('prose',d['prose'])]:
        docs=[r for r in records if r['event']=='test' and r['corpus']==name]
        for row,item in zip(group['rows'],docs,strict=True):
            require(row['id']==item['id'] and row['token_sha256']==item['token_sha256'] and row['metrics']['teacher']['targets']==item['targets'],'GPU targets')
            row['metrics'][key]=item
        total,=[r for r in records if r['event']=='total' and r['corpus']==name]
        group['summary'][key]=total
    return loaded['pid']


def check_group(group):
    for key,entry in group['summary'].items():
        docs=[r['metrics'][key] for r in group['rows']]
        n=sum(x['targets'] for x in docs)
        require(n==entry['targets'] and math.isclose(entry['ppl'],math.exp(math.fsum(x['nll'] for x in docs)/n),rel_tol=1e-8),'PPL')
        require(math.isclose(entry['accuracy'],sum(x['correct'] for x in docs)/n),'top1')
        if not key.startswith('gpu_'):
            require(math.isclose(entry['kl'],math.fsum(x['kl_sum'] for x in docs)/n,abs_tol=1e-8),'KL')


def validate():
    m,d,sql=routed()
    for result in d['sql'].values():
        validate_sql(result,sql)
    for group in [d,d['prose']]:
        check_group(group)
    return m,d,sql


def interval(v):
    a,b,c=v
    return f'{a:+.2f} [{b:+.2f}, {c:+.2f}]'


def render(table):
    receipt=json.loads((SRC/'release.json').read_bytes())
    require(receipt['approval_ref']==PIN and receipt['manifest_sha256']==DIGEST,'release')
    audit=[]
    for number,row in enumerate(receipt['runs'],332):
        require(row['job']==str(number) and row['code']==0 and sha(SRC/row['file'])==row['sha256'],'release receipt')
        audit.append([number,row['pid'],row.get('python_pid','—'),row['started'][:19],f"{row['seconds']:.2f}",row['sha256']])
    require(len(audit)==4,'release jobs')
    m,d,sql=validate()
    for variant in ('bank40','m8'):
        gpu(m,d,sql,variant)
    groups=[d,d['prose']]
    for group in groups:
        check_group(group)
    names={'teacher':'Учитель','bank40':'K176','b7':'B7 t4','t4':'DP6 t4','m8':'DP6 m8','gpu_k176':'K176 GPU','gpu_m8':'DP6 m8 GPU'}
    quality=[]
    for k,label in names.items():
        row=[label]
        for group in groups:
            t=group['summary'][k]
            row.extend([f"{t['ppl']:.4f}",f"{t['kl']:.4f}" if 'kl' in t else '—',f"{100*t['accuracy']:.2f}"])
        result=d['sql'][k]
        quality.append(row+[result['correct'],f"{result['nll']:.5f}"])
    pairs=[]
    checks=[]
    for a,b in m['routed']['pairs_candidate_reference']+[['gpu_k176','teacher'],['gpu_m8','teacher'],['gpu_m8','gpu_k176']]:
        tech,books=(language(group,a,b) for group in groups)
        checks.append((a,b,tech,books,sql_drop(d['sql'][a],d['sql'][b])))
        pairs.append([names[a]+' / '+names[b],interval(tech['growth']),interval(books['growth']),
                      ' … '.join(f'{x:+.2f}' for x in books['exact']),
                      ' … '.join(f'{x:+.2f}' for x in (min(books['omit']),max(books['omit']))),
                      interval(sql_drop(d['sql'][a],d['sql'][b]))])
    verify_tables(d,checks)
    stop=json.loads((SRC/'shutdown.json').read_bytes())
    require(stop['stop'] and not (stop['active'] or stop['pending'] or stop['pids']),'shutdown')
    return f"""<h2 id="heldout">Однократная оценка на отложенной выборке</h2>
    <aside><b>Совместная цель не достигнута.</b> Основной банк K176 сжимает экспертов в 3,0039 раза. На GPU рост PPL к учителю составил 38,08% на технических текстах и 132,31% на книгах. У DP6 m8 на GPU рост составил 40,01% и 44,75%. Даже с исходными плотными матрицами и точной PLE все замены экспертов превысили предел 3% в обоих доменах.</aside>
    <p>В SQL учитель и K176 GPU ответили верно на 24 вопроса из 24. Нулевой интервал разности обусловлен отсутствием ошибок на этой выборке и не подтверждает предел 2 п.п. на новых базах. У DP6 m8 GPU одна потеря, или 4,17 п.п. с интервалом [0, 13,64]. Генерация SQL не проверялась.</p>
    <p>До допуска №5317 test был закрыт. После выбора на dev команды №332–335 выполнены однократно без дальнейшей подгонки. №332 подготовил SQL с единой маской ответов. SHA256 <code>{audit[0][-1]}</code>.</p>
    <p> Манифест SHA256 <code>{DIGEST}</code>. В №333 на исходных плотных весах и с точной PLE на CPU совместно оценены учитель и четыре замены экспертов. В №334 и №335 использованы плотные слои q4, compact+hot, без ограничения числа вызовов. Для K176 порядок суммирования фиксирован. Отдельные GPU-прогоны измеряют качество. Скорость и физическую резидентность проверяли на dev.</p>
    <p>16 технических документов ({d['summary']['teacher']['targets']} целей), четыре книги ({d['prose']['summary']['teacher']['targets']} целей), 24 вопроса SQL по 21 базе. KL от учителя в натах на цель доступна только при совместном расчёте. Top-1 указан в процентах, SQL — число верных ответов и средняя NLL по четырём вариантам.</p>"""+table(
        ['Сборка','PPL тех.','KL','Top-1','PPL книг','KL','Top-1','SQL /24','NLL'],quality)+"""
    <h3>Парные сравнения на test</h3><p>Первая сборка относительно второй. Положительное значение означает ухудшение. Рост PPL в процентах и падение точности SQL в п.п. В скобках парные 95% интервалы. Для языка использованы 5 000 перевыборок документов с seed 1919, с сохранением долей документации и Python. Для книг отдельно приведены точный интервал по 4⁴ выборкам и диапазон после удаления одной книги. Для SQL учтены все перевыборки баз с возвращением.</p>"""+table(
        ['Сравнение','Техника','Книги','Книги 4⁴','Без одной','SQL, п.п.'],pairs)+(
        '<details><summary>Запуски по допуску №5317 и контрольные суммы</summary>'+
        table(['№','PID запуска','PID Python','Начало UTC','Секунды','SHA256 результата'],audit)+'</details>')+speed_table(table)+f"""<details><summary>Завершение работы и границы аудита</summary>
    <p>После реестра №336 оператор остановил контроллер, watchdog и телеметрию. Проверка {stop['utc']} показала ноль процессов и заданий XIX, блокировка свободна, на E осталось {stop['free']} Б. В зеркалах сверены {stop['summaries']} сводок. Проверка SHA локальных импортов статическая. Она не охватывает драйвер и внешние библиотеки. Сводки позволяют пересчитать метрики без доступа к исходным текстам и весам.</p></details>"""


def speed_table(table):
    import csv
    from statistics import median
    rows=[]
    names={'ordered176compacthot':'K176 GPU','dp6_m8_compacthot':'DP6 m8 GPU'}
    with (SRC/'gpu_dev_328_331.csv').open() as f:
        for item in csv.DictReader(f):
            tag=item['tag']
            n=int(item['context'])
            records=list(map(json.loads,(ROOT/'sources/gpu'/f'infer_{tag}.jsonl').read_bytes().splitlines()))
            group=[x for x in records if x['event']=='bench' and x['context']==n]
            require(len(group)==int(item['n'])==3 and all(len(x['generated'])==9 for x in group),'steps')
            require(len({tuple(x['generated']) for x in group})==1,'repeatability')
            values=[]
            for name,field in [('prefill','prefill_s'),('ttft','ttft_s'),('decode_ms','decode_ms')]:
                v=median(x[name] for x in group)
                require(math.isclose(v,float(item[field]),rel_tol=1e-10),'median')
                values.append(f'{v:.3f}')
            require(min(x['total']-x['physical_used_end'] for x in group)==int(item['cuda_min_free_end']),'CUDA residual')
            rows.append([names[tag],n,*values,item['cuda_min_free_end'],item['shared_delta'],item['nvml_min_free']])
    require(len(rows)==6,'dev generation')
    return """<h3>Скорость двух выбранных сборок на dev</h3>
    <p>№328 и №331, batch 1, блоки по 256 токенов. Время обработки запроса (prefill) заканчивается до вычисления первого ответа. TTFT включает выбор первого токена. Затем выполняются восемь шагов с кэшем KV. Время шага — их общая длительность, делённая на восемь. В каждой ячейке времени показана медиана трёх повторов после прогрева. Девять выходных ID совпали во всех трёх повторах каждой строки.</p>"""+table(
        ['Сборка','Контекст','Prefill, с','TTFT, с','Шаг, мс','Мин. CUDA, Б','Δ shared, Б','Мин. NVML, Б'],rows)+"""
    <p>Для CUDA указан минимум свободной памяти в конце повторов, для NVML — минимум свободной памяти устройства на протяжении измерения, для WDDM — максимальный рост shared относительно загруженной модели. На 8K у K176 дважды и у DP6 трижды CUDA не сообщала о свободной памяти. Обе сборки обходятся без явного переноса весов на CPU, но эти измерения не подтверждают непрерывного размещения всех страниц в физической VRAM.</p>"""


def verify_tables(d,pairs):
    import csv
    with (SRC/'test_language.csv').open() as f:
        lang={(x['candidate'],x['reference'],x['domain']):x for x in csv.DictReader(f)}
    with (SRC/'test_sql.csv').open() as f:
        sql={(x['candidate'],x['reference']):x for x in csv.DictReader(f)}
    require(len(lang)==20 and len(sql)==10,'paired table coverage')
    def verify(row,fields,values):
        for field,v in zip(fields,values,strict=True):
            require(math.isclose(float(row[field]),v,abs_tol=1e-9),field)
    for a,b,tech,books,drop in pairs:
        verify(sql[a,b],['drop_pp','lo','hi'],drop)
        for domain,record in [('tech',tech),('prose',books)]:
            verify(lang[a,b,domain],['growth_pct','lo','hi'],record['growth'])
        verify(lang[a,b,'prose'],['exact_lo','exact_hi'],books['exact'])
        verify(lang[a,b,'prose'],[f'omit_{k}' for k in range(450000,450004)],books['omit'])
