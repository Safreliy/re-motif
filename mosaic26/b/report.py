"""Generate offline Russian report from the local artifacts of the five roles."""
import argparse
from html import escape
import json
from math import exp
from random import Random
from pathlib import Path
from statistics import mean,stdev
from .tree_table import summary
from .probe_summary import summarize
from .comparisons import additional,paired,candidate,CONTRASTS
from .ledger import read,selection,variant,FROZEN,CONTROLS,replay
from .plots import architecture,curves,evolution

B=Path(__file__).resolve().parent
ROOT=B.parent


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def number(value,n=5):
    return f'{value:,.{n}f}'.replace(',',' ').replace('.',',')


def grid(labels,rows):
    def row(vals,tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in vals)+'</tr>'
    return ('<div class="scroll"><table><thead>'+row(labels,'th')+'</thead><tbody>'+
            ''.join(row(vals,'td') for vals in rows)+'</tbody></table></div>')


def cost():
    data=[]
    for r in lines(B/'account.jsonl'):
        if r['config']['scale']!=38:
            continue
        data.append([variant(r['config']),number(r['params'],0),
            number(r['active_max'],0),number(r['executed']/1e6,3),number(r['ideal']/1e6,3)])
    return grid(['Модель','Всего весов','Активно ≤','Млн FLOP','При разрежении'],data)


def tree_grid():
    cells=[]
    label={'sum':'Сумма','residual':'Остаточная','gated':'Гейт'}
    for r in summary(lines(B/'tree_dev.jsonl')):
        cells.append([r['depth'],label[r['link']],*[number(v,5) for v in r['values']],
                      number(r['avg'],5),number(r['disable'],5),number(r['seconds'],1)])
    return grid(['Глубина','Связь','26','27','28','Среднее','Δ без Tree','Секунды'],cells)


def specialization_usage(a):
    import csv
    expected={}

    rows=[]
    for folder in ('main','secondary','extension'):
        for path in sorted((B/folder).glob('*/*.jsonl')):
            data=lines(path)
            if not data[0]['config']['halves']:
                continue
            run=read(path,series='extension' if folder=='extension' else 'central')
            curve,events,_,_=replay(data)
            load=curve[-1]['load']
            assert len(events)==40 and all(abs(sum(x)-1)<1e-6 for x in load)
            consumers=set()
            selected=[]
            retained=tree_edges=0
            for i,event in enumerate(events[-10:]):
                assert event['step']==10666 and event['layer']==i
                top=sorted(range(48),key=lambda k:-event['scores'][k])[:12]
                for slot in event['active']:
                    retained+=slot in top
                    tree_edges+=slot%12 in (8,9)
                    consumers.add((i,slot//12))
                    if run['id']=='abc':
                        key=(run['seed'],i,slot//12)
                        groups,hits=expected.setdefault(key,([],round(2*load[i][slot//12]*262144)))
                        groups.append(slot%12)
                    selected.append(2*load[i][slot//12])
            assert len(selected)==120
            rows.append([run['id'],run['seed'],len(consumers),sum(x>0 for x in selected),
                         number(sum(selected),4),tree_edges if run['config']['kind']=='full' else '—',retained])
    with (a/'consumers.csv').open(encoding='utf8',newline='') as source:
        assert len(expected)==166
        for row in csv.DictReader(source):
            groups,hits=expected.pop(tuple(int(row[k]) for k in ('seed','layer','consumer')))
            assert sorted(groups)==list(map(int,row['groups'].split()))
            assert (len(groups),hits,len(groups)*hits)==tuple(int(row[k]) for k in ('edges','route_hits','edge_hits'))
        assert not expected
    return grid(['Модель','Старт','Потребители из 40','Связи из 120','Поправок на байт','На Tree','В top-12'],rows)


def route_table(info,run):
    active=run['snapshots'][-1]['edges']
    indexed={}
    for e in info['edges']:
        layer,recipe,group=e['layer'],e['consumer'],e['group']
        key=(layer,recipe)
        slot=12*recipe+group
        assert slot in active[layer]
        assert min(s['step'] for s in run['snapshots'] if slot in s['edges'][layer])==e['step']
        count,groups=indexed.setdefault(key,(e['cal_tokens'],[]))
        assert count==e['cal_tokens'] and group not in groups
        groups.append(group)
    assert len(indexed)==info['distinct_consumers']
    assert sum(len(groups) for count,groups in indexed.values())==sum(map(len,active))
    assert sum(count*len(groups) for count,groups in indexed.values())/info['cal_bytes']==info['active_contrasts_per_byte']
    return grid(['Слой','Рецепт','Группы с поправкой','Байт cal','Доля маршрута'],
                [[layer,'R'+str(recipe),', '.join(map(str,sorted(groups))),number(count,0),
                  number(100*count/info['cal_bytes'],2)+'%']
                 for (layer,recipe),(count,groups) in sorted(indexed.items())])


def restored(path,info,run):
    data=json.loads(path.read_text())
    assert data['log_sha']==run['log_sha'] and data['weight_sha']==run['weights']
    edges={(e['layer'],e['consumer']*12+e['group']):e for e in info['edges']}
    assert len(edges)==data['masks_matched']==len(data['edges'])==120
    rows=[]
    for e in data['edges']:
        old=edges.pop((e['layer'],e['id']))
        assert e['gain']!=0 and e['hits']>0 and old['step']==e['opened']
        assert old['cal_tokens']+e['hit_delta']==e['hits']
        rows.append([e['layer'],e['id'],'R'+str(old['consumer']),old['group'],e['opened'],
                     number(e['gain'],7),number(e['hits'],0),e['hit_delta']])
    assert not edges
    return grid(['Слой','ID','Рецепт','Группа','Шаг','Поправка','Байт C','C − тренер'],rows)


def small(path):
    data=json.loads(path.read_text())
    labels=dict(adaptive='По конфликту',static='Случайно с начала',random='Случайно поэтапно',
                planned='По порядку',shared='Закрыто',replay='Выбранная маска с начала',v1='Один коэффициент')
    rows=[]
    for key,r in data['summary'].items():
        rows.append([labels[key],*[number(v,6) for v in r['final']],number(mean(r['final']),6),
                     number(mean(r['disabled_delta']),6) if r.get('disabled_delta') else '—'])
    return grid(['Условие','26','27','28','Среднее','Δ при отключении'],rows)


def parity(path,weights):
    rows=[]
    samples=lines(path)
    assert len(samples)==6 and {(r['dtype'],r['batch'],r['context']) for r in samples}=={
        (dtype,b,t) for dtype in ('bf16','fp32') for b,t in [(1,32),(1,255),(8,64)]}
    for r in samples:
        assert r['checkpoint_sha256']==weights
        assert len(r['gradients'])==170 and r['gradients'].keys()==samples[0]['gradients'].keys()
        counts=[]
        for mode in ('reuse','repeat'):
            nodes=[v for k,v in r['counts'][mode].items() if k.endswith('.node')]
            k=2 if mode=='reuse' else 4
            assert len(nodes)==10 and all(n['forward']==n['backward']==k for n in nodes)
            assert r['distinct_node_inputs'][mode]==10*k
            counts.append('/'.join(str(sum(n[key] for n in nodes)) for key in ('forward','backward')))
        rows.append([r['dtype'],f"{r['batch']} × {r['context']}",*counts,
                     '%.3g'%r['output']['max_abs'],number(100*r['output']['relative_l2'],6),'%.3g'%max(g['max_abs'] for g in r['gradients'].values()),
                     '%.3g'%r['objective_abs_delta']])
    return grid(['Тип','Пакет × длина','Один раз','Повтор','|Δ логит|','Отн. L₂, %','|Δ градиент|','|Δ потери|'],rows)


def gemm_trace(e,run):
    data=lines(e/'metrics/e-matmul-work-25/work.jsonl')
    cfg=run['config']
    expected=next(x['executed'] for x in lines(B/'account.jsonl') if x['config']==cfg)
    explicit=expected-2*cfg['layers']*cfg['d']*(cfg['length']+1)
    rows=[]
    for reuse in (True,False):
        group=[r for r in data if r['reuse']==reuse]
        assert len(group)==4 and {(r['batch'],r['context'],r['dtype']) for r in group}=={
            (b,t,dtype) for b,t in [(1,32),(8,64)] for dtype in ('bf16','fp32')}
        for r in group:
            assert r['checkpoint_sha256']==run['weights'] and r['tokens']==r['batch']*r['context']
            counts={tuple(m['right']):m['calls'] for m in r['forward']['matmuls']}
            assert counts[512,2592]==10 and counts.get((512,1920),0)==(0 if reuse else 10)
            for phase,factor in [('forward',1),('backward',2)]:
                trace=r[phase]
                assert sum(trace['opaque_attention_calls'].values())==10
                assert sum(m['calls'] for m in trace['matmuls'])==trace['matmul_calls']==factor*(151 if reuse else 261)
                work=0
                for m in trace['matmuls']:
                    (i,k),(l,j)=m['left'],m['right']
                    assert k==l and m['matmul_flops']==2*i*j*k*m['calls']
                    work+=m['matmul_flops']
                assert work==trace['matmul_flops']==factor*r['tokens']*(explicit if reuse else explicit+2*cfg['layers']*(512*1920+cfg['depth']*(160**2+4*160*8)))
        rows.append(['Один раз' if reuse else 'Повтор',counts[512,2592],counts.get((512,1920),0),
                     *[r[phase]['matmul_calls'] for phase in ('forward','backward')],
                     *[number(r[phase]['matmul_flops']/r['tokens'],0) for phase in ('forward','backward')]])
    return grid(['Общие строки','Проекции 2592','Повторы 1920','GEMM →','GEMM ←','FLOP/байт →','FLOP/байт ←'],rows)


def cpu_replay(e,chosen):
    from hashlib import sha256
    folder=e/'metrics/abc25-local-cpu-cal'
    m=json.loads((folder/'direct-evaluator-parity-manifest.json').read_bytes())
    assert m['job_id']=='main-abc-25' and m['checkpoint_step']==chosen['curve'][-1]['step']==16000
    assert m['checkpoint_sha256']==chosen['weights'] and m['cal_sha256']==FROZEN['cal_sha']
    raw=(folder/m['comparison_receipt']).read_bytes()
    assert sha256(raw).hexdigest()=='3758da4aa1a8d945e3186f79ca76aac5cafb41f6696b4976dcfdd36f6ec55d59'
    r=json.loads(raw)
    assert (r['run'],r['device'],r['precision'],r['threads'])==('ABC25 cal4','cpu','fp32',2)
    assert (r['documents'],r['targets_per_document'])==(4,4096)
    assert r['delta_nll_new_minus_saved']==[0]*4
    saved=m['saved_cal4_evaluator_sha256'][:8]
    repeat=m['repeated_cal4_evaluator_sha256'][:8]
    previous=m['previous_frozen_test_evaluator_sha256'][:8]
    return (f'На одних весах ABC25 в FP32 на CPU E сравнил сохранённый результат версии {saved} '
            f'с повтором на версии {repeat}. Версия {previous} использовалась для сравнения исходного кода. '
            f'На каждой из четырёх статей cal по 4 096 целей разность NLL равна нулю. '
            f'Повтор на двух потоках занял {number(r["wall_seconds"],2)} с. '
            'Квитанция содержит четыре готовые разности. Исходных NLL для их независимого пересчёта в ней нет.')


def external(e,runs,tree=False):
    from hashlib import sha256
    folder=e/'metrics'/('e-native-cal-tree-25-bound' if tree else 'e-native-cal-main-25-bound')
    receipt=json.loads((folder/'gpu.receipt.json').read_bytes())
    assert receipt['status']=='passed' and receipt['returncode']==0
    assert sha256((folder/'job.json').read_bytes()).hexdigest()==receipt['manifest_sha256']
    assert sha256((folder/'bench.jsonl').read_bytes()).hexdigest()==receipt['outputs_sha256']['bench.jsonl']
    data=lines(folder/'bench.jsonl')
    sha={r['id']:r['weights'] for r in runs if r['seed']==25}
    assert len(data)==(113 if tree else 149) and data[0]['scope']=='environment' and data[0]['cal_sha256']==FROZEN['cal_sha']
    timings={}
    for r in data[1:]:
        assert r['sha256']==sha[r['model'].lower()] and r['sample']=='cal_prefix'
        if r['scope'] not in ('prefill','decode_kv') or (not tree and r['reuse'] is False):
            continue
        assert len(r['latency_ms'])==30 and r['p95_ms']>=r['p50_ms']
        ordered=sorted(r['latency_ms'])
        assert (r['p50_ms'],r['p95_ms'])==(ordered[14],ordered[28])
        label=r['model']
        if tree and not r['reuse']:
            label+=' повтор'
        if label in ('MoE','Wide'):
            label+=' sparse' if r['expert_path']=='sparse' else ' masked'
        key=r['dtype'],r['backend'],r['scope'],r['batch'],label
        assert key not in timings
        timings[key]=r
    assert len(timings)==(64 if tree else 88)
    ref='Tree' if tree else 'Dense'
    labels=('Tree','ABC','Tree повтор','ABC повтор') if tree else ('Dense','MoE masked','MoE sparse','Wide masked','Wide sparse','ABC')
    panels=[]
    for dtype in ('bf16','fp32'):
        rows=[]
        for backend in ('graph','eager'):
            for scope,title in [('prefill','Контекст'),('decode_kv','Байт с KV')]:
                for batch in (1,8):
                    key=dtype,backend,scope,batch
                    base=timings[key+(ref,)]['p50_ms']
                    for label in labels:
                        if label.endswith(' sparse') and backend=='graph' and scope=='prefill':
                            continue
                        r=timings[key+(label,)]
                        rows.append([backend,title,batch,label,number(r['p50_ms'],3),
                                     number(r['p95_ms'],3),number(r['p50_ms']/base,2),
                                     number(r['peak_allocated_bytes']/2**20,1)])
        panels.append(grid(['Режим','Этап','Пакет','Модель','p50, мс','p95, мс',f'p50 / {ref}','Пик MiB'],rows))
    return ''.join(f'<details><summary>{dtype} · задержка и пик выделенной памяти</summary>{table}</details>'
                   for dtype,table in zip(('BF16','FP32'),panels))


def inference(e,weights):
    data=lines(e/'metrics/e-same-order-25/bench.jsonl')
    assert all(r['same_order'] for r in data)
    assert all(r['sha256']==weights for r in data if 'p50_ms' in r)
    checks=[r for r in data if r['scope']=='same_order_parity']
    assert {r['batch'] for r in checks}=={1,8}
    assert all(r['prefill_max_abs']==r['decode_max_abs']==0 for r in checks)
    timing={(r['scope'],r['batch'],r['backend'],r['reuse']):r for r in data if 'p50_ms' in r}
    rows=[]
    for scope,title in [('prefill','Контекст'),('decode_kv','Байт с KV')]:
        for batch in (1,8):
            for backend in ('graph','eager'):
                a,b=(timing[scope,batch,backend,flag] for flag in (True,False))
                rows.append([title,batch,backend,number(a['p50_ms'],3),number(b['p50_ms'],3),
                             number((1-a['p50_ms']/b['p50_ms'])*100,2),number(a['p95_ms'],3),
                             number(b['p95_ms'],3),number(a['peak_allocated_bytes']/2**20,1),
                             number(b['peak_allocated_bytes']/2**20,1)])
    return grid(['Этап','Пакет','Режим','p50 один раз','p50 повтор','Снижение, %',
                 'p95 один раз','p95 повтор','Пик MiB','Пик повтор MiB'],rows)


def node_cost(e,weights):
    samples=lines(e/'metrics/e-individual-nodes-25/nodes.jsonl')
    assert len(samples)==120 and all(r['sha256']==weights for r in samples)
    table={(r['layer'],r['batch'],r['context'],r['dtype'],r['scope']):r for r in samples}
    assert len(table)==120
    rows=[]
    for dtype in ('bf16','fp32'):
        for context in (1,255):
            for batch in (1,8):
                for layer in (0,5,9):
                    rows.append([dtype,layer,f'{batch} × {context}',*[
                        number(table[layer,batch,context,dtype,k]['p50_ms'],4)
                        for k in ('input_projection','router_top2','recipe_gather_sum','tree_depth_1','tree_depth_2')]])
    return grid(['Тип','Слой','Вход','Проекция','Top-2','Рецепты','Узел 1','Узел 2'],rows)


def backward(path,weights):
    samples=lines(path)
    by_key={(r['batch'],r['precision'],r['backend'],r['reuse']):r for r in samples}
    assert len(samples)==len(by_key)==16
    for r in samples:
        assert r['checkpoint_sha256']==weights and r['scope']=='forward_backward'
        assert r['context']==256 and len(r['latency_ms'])==20
        assert sorted(r['latency_ms'])[9]==r['p50_ms']
    rows=[]
    for batch in (1,8):
        for dtype in ('bf16','fp32'):
            for mode in ('graph','eager'):
                a,b=(by_key[batch,dtype,mode,reuse] for reuse in (True,False))
                rows.append([batch,dtype,mode,number(a['p50_ms'],3),number(b['p50_ms'],3),
                             number(100*(1-a['p50_ms']/b['p50_ms']),2),
                             number(a['p95_ms'],3),number(b['p95_ms'],3)])
    return grid(['Пакет','Тип','Режим','p50 один раз','p50 повтор','Снижение, %',
                 'p95 один раз','p95 повтор'],rows)


def route_differences(path,weights):
    samples=lines(path)
    assert len(samples)==32 and all(r['checkpoint_sha256']==weights for r in samples)
    rows=[]
    per_layer=[]
    labels={'original_repeat':'Исходный повтор','original_reuse':'Изменён только порядок',
            'aligned_repeat_full':'Одинаково · вся проекция',
            'aligned_repeat_sliced':'Одинаково · общие строки'}
    for precision in ('fp32','bf16'):
        for method,label in labels.items():
            group=[r for r in samples if r['precision']==precision and r['candidate']==method]
            assert len(group)==4 and len({(r['sample'],r['batch'],r['context']) for r in group})==4
            expected='original_reuse' if method=='original_repeat' else 'aligned_reuse'
            assert all(r['reference']==expected and len(r['routes'])==10 for r in group)
            def count(items,k):
                return sum(v[k] for r in items for v in r['routes'])
            n=count(group,'tokens')
            membership=count(group,'top2_membership_changed')
            ordered=count(group,'ordered_top2_changed')
            assert 0<=membership<=ordered<=n==18230
            rows.append([precision,label,membership,ordered,
                         '%.4g'%max(r['logits']['max_abs'] for r in group),
                         '%.4g'%max(g['max_abs'] for r in group for g in r['gradients'].values())])
            if precision=='bf16' and method=='original_repeat':
                for i in range(10):
                    row=[i]
                    for sample in ('synthetic','cal_prefix'):
                        hits=[r['routes'][i] for r in group if r['sample']==sample]
                        row.extend(sum(v[k] for v in hits) for k in ('top2_membership_changed','ordered_top2_changed'))
                    per_layer.append(row)
    return (grid(['Тип','Сравнение','Состав','Порядок','|Δ логит|','|Δ градиент|'],rows)+
            '<details><summary>Смены top-2 по слоям для исходного BF16</summary>'+
            grid(['Слой','Состав / 799','Порядок / 799','Состав cal / 1024','Порядок cal / 1024'],per_layer)+
            '<p>Первые два столбца счётчиков относятся к трём синтетическим входам. '
            'Последние два относятся к четырём префиксам статей по 256 байт.</p></details>')


def contrasts(runs):
    extra=additional(B)
    pairs=paired(runs+extra)
    parts=[]
    if extra:
        rows=[[candidate(r),r['seed'],number(r['params'],0),number(r['curve'][-1]['cal'],6),
               number(r['curve'][-1]['seconds'],1),r['weights'][:12]] for r in extra]
        parts.append('<h3>Дополнительные запуски на тех же байтах</h3>'+
                     grid(['Модель','Seed','Веса','Cal','Секунды','SHA-256'],rows))
    if pairs:
        rows=[]
        for r in pairs:
            vals=r['values']
            rows.append([r['label'],*[number(vals[s],6) if s in vals else '—' for s in (25,26,27)],
                         number(r['avg'],6),number(r['sd'],6) if r['sd'] is not None else '—',
                         '3 пары' if r['complete'] else 'Разведочно'])
        parts.append('<h3>Парные разности на cal</h3>'
                     '<p>Первая модель минус вторая, в натах на байт. Отрицательная разность '
                     'означает меньшую NLL у первой модели. Для взаимодействия Tree × Spec '
                     'показано AB − Tree − Spec + Mid. Среднее и выборочное стандартное '
                     'отклонение рассчитаны только по совпавшим стартам. Неполные пары '
                     'остаются разведочными. Эти оценки не заменяют независимый тест.</p>'+
                     grid(['Контраст','25','26','27','Среднее','SD','Статус'],rows))
    return ''.join(parts)


def early_specialization(runs):
    index={(r['id'],r['seed']):r for r in runs}
    rows=[]
    steps=(5,1000,2000,3000,16000)
    for seed in (25,26,27):
        for left,right in [('spec','mid'),('ab','tree')]:
            if (left,seed) not in index or (right,seed) not in index:
                continue
            a,b=index[left,seed],index[right,seed]
            assert a['snapshots'][0]['step']==2666 and not b['snapshots']
            first,second=({p['step']:p['cal'] for p in r['curve']} for r in (a,b))
            rows.append([left+' − '+right,seed,*[number(first[t]-second[t],8)
                         if t in first and t in second else '—' for t in steps]])
    return grid(['ΔNLL cal','Старт',*steps],rows)


def closed_control():
    closed=json.loads((B/'closed25.json').read_text())
    probe=json.loads((B/'backward25.json').read_text())
    assert closed['initial_sha']==probe['initial_sha'] and not closed['reported_nonzero']
    trajectory=grid(['Шаг','Spec − контроль, нат/байт','Статей с отличием из 64'],
                    [[r['step'],number(r['spec_minus_closed'],8),r['changed_docs']]
                     for r in closed['trajectory']])
    edits=[]
    for step in sorted({r['step'] for r in closed['edits']}):
        group=[r for r in closed['edits'] if r['step']==step]
        assert len(group)==10
        edits.append([step,*[sum(x[k] for x in group) for k in
                             ('same_scores','same_rank','same_choice','overlap')]])
    ranks=grid(['Шаг','Совпали оценки, слоёв','Совпал порядок','Совпал выбор',
                'Общих активных связей'],edits)
    checks=grid(['CUDA','Тот же граф','Новый Spec','Новый контроль','Различий SDPA по повторам'],
                [[mode,*d['gradient_tensors'],', '.join(map(str,d['sdpa']))]
                 for mode,d in probe['runs'].items()])
    return trajectory+ranks+checks


def cal_interval(diff):
    """JOINT paired article bootstrap for the equal-length cal windows."""
    assert len(diff)==64
    rng=Random(26026)
    draws=sorted(sum(rng.choices(diff,k=64))/64 for _ in range(10000))
    return draws[250],draws[9749]


def interaction_checkpoints(runs):
    index={(r['id'],r['seed']):{x['step']:x['cal'] for x in r['curve']} for r in runs}
    final=next(p['values'] for p in paired(runs) if p['label']=='tree×spec')
    rows=[]
    intervals=[]
    by_step={}
    note=''
    for seed in (25,26,27):
        if seed not in final:
            continue
        ab,tree,spec,mid=[index[k,seed] for k in ('ab','tree','spec','mid')]
        values=[(ab[i]-tree[i])-(spec[i]-mid[i]) for i in (5,1000,2000,16000)]
        assert abs(values[-1]-final[seed])<1e-10
        rows.append([seed,*[number(v,8) for v in values]])
        curves=[replay(lines(next((B/f'main/main-{k}-{seed}').glob('*.jsonl'))))[0]
                for k in ('ab','tree','spec','mid')]
        for step,value in zip((5,1000,2000,16000),values,strict=True):
            docs=[next(x['docs'] for x in curve if x['step']==step) for curve in curves]
            delta=[(a-b)-(c-d) for a,b,c,d in zip(*docs,strict=True)]
            assert len(delta)==64 and abs(mean(delta)-value)<1e-10
            lo,hi=cal_interval(delta)
            by_step.setdefault(step,[]).append(delta)
            intervals.append([seed,number(step,0),number(value,8),number(lo,8),number(hi,8)])
        if seed==26:
            note=f'На старте 26 уже на шаге 1 000 контраст равен {number(values[1],5)} нат/байт. '
    averages=[]
    for step,deltas in by_step.items():
        assert len(deltas)==3
        avg=list(map(mean,zip(*deltas,strict=True)))
        lo,hi=cal_interval(avg)
        averages.append(number(mean(avg),8))
        intervals.append(['25–27',number(step,0),averages[-1],number(lo,8),number(hi,8)])
    rows.append(['Среднее',*averages])
    half=4.303*stdev(final.values())/len(final)**0.5
    center=mean(final.values())
    note+=f'Финальный 95% интервал Стьюдента по стартам от {number(center-half,8)} до {number(center+half,8)} нат/байт. '
    return (grid(['Старт','Шаг 5','1 000','2 000','Финал 16 000'],rows)+
            '<details><summary>Парные 95% интервалы по 64 статьям cal</summary>'+
            grid(['Старт','Шаг','Контраст','2,5%','97,5%'],intervals)+
            '<p>Описательные интервалы для каждого среза отдельно. Они не отражают разброс между стартами.</p></details>'+
            '<p>'+note+'Первые три среза предшествуют открытию поправок на шаге 2 666. '
            'Ненулевой контраст до открытия показывает, что траектории уже разошлись. '
            'По финальному взаимодействию нельзя выделить причинный вклад поправок. '
            'Ранние значения из финального контраста не вычитались.</p>')


def factorial_cal(runs,bank=False,wide=False):
    docs={}
    for path in (B/'main').glob('*/*.jsonl'):
        log=lines(path)
        key=variant(log[0]['config']),int(log[0]['args']['seed'])
        if key[0] in (*CONTROLS,'ab','abc','ab_aligned','abc_unaligned','wide'):
            docs[key]=log[-2]['docs']
    rows=[]
    for pair in paired(runs):
        label=pair['label']
        labels=(('abc-ab','ab_aligned-ab','abc-ab_aligned','abc-abc_unaligned') if bank else
                ('tree-mid','spec-mid','ab-tree','ab-spec','tree×spec','abc-mid','abc-tree','abc-spec','abc-dense','abc-moe'))
        if wide:
            labels=('abc-wide',)
        if label not in labels:
            continue
        for seed,value in pair['values'].items():
            diff=[sum(c*docs[k,seed][i] for k,c in CONTRASTS[label].items()) for i in range(64)]
            assert abs(mean(diff)-value)<1e-10
            lo,hi=cal_interval(diff)
            rows.append([label,seed,number(value,6),sum(x<0 for x in diff),
                         number(lo,6),number(hi,6)])
    return grid(['Разность','Старт','ΔNLL','Δ < 0 из 64','2,5%','97,5%'],rows)


def paired_cal_spread():
    docs={}
    for path in (B/'main').glob('*/*.jsonl'):
        data=lines(path)
        docs[variant(data[0]['config']),int(data[0]['args']['seed'])]=data[-2]['docs']
    rows=[]
    for control in CONTROLS:
        seeds=[s for s in (25,26,27) if ('abc',s) in docs and (control,s) in docs]
        if len(seeds)<2:
            continue
        differences=[[a-b for a,b in zip(docs['abc',s],docs[control,s],strict=True)] for s in seeds]
        by_article=list(map(mean,zip(*differences,strict=True)))
        by_seed=list(map(mean,differences))
        assert abs(mean(by_article)-mean(by_seed))<1e-10
        lo,hi=cal_interval(by_article)
        flipped=sum(min(v)<0<max(v) for v in zip(*differences,strict=True))
        seed_ci='—'
        if len(by_seed)==3:
            radius=4.303*stdev(by_seed)/3**0.5  # JOINT/paired.py T95, df=2
            seed_ci=' … '.join(number(mean(by_seed)+offset,6) for offset in (-radius,radius))
        rows.append([control,', '.join(map(str,seeds)),number(mean(by_seed),6),
                     number(lo,6),number(hi,6),number(stdev(by_seed),6),seed_ci,flipped])
    return grid(['ABC минус','Старты','Среднее','2,5% статей','97,5% статей',
                 'Станд. откл. по стартам','95% по стартам','Смена знака из 64'],rows)


def moe_trajectory(runs):
    index={(r['id'],r['seed']):r for r in runs}
    rows=[]
    for seed in (25,26,27):
        if not all((k,seed) in index for k in ('abc','moe')):
            continue
        a,b=[index[k,seed]['curve'] for k in ('abc','moe')]
        assert [x['step'] for x in a]==[x['step'] for x in b]
        gaps={x['step']:x['cal']-y['cal'] for x,y in zip(a,b)}
        load=lines(B/f'main/main-moe-{seed}/moe-{seed}.jsonl')[-2]['load']
        assert len(load)==10 and all(len(layer)==4 and abs(sum(layer)-1)<1e-6 for layer in load)
        shares=[v*100 for layer in load for v in layer]
        rows.append([seed,*[number(gaps[i],6) for i in (1000,4000,8000,12000,16000)],
                     number(min(shares),2),number(max(shares),2)])
    return grid(['Старт','1 000','4 000','8 000','12 000','16 000','Мин. доля, %','Макс. доля, %'],rows)


def extension_cal(e,c):
    """Keep prespecified cohorts separate. No held-out observations are read."""
    from math import expm1
    from .extension import lock
    assert lock()['winner']=='tree'
    inventory=json.loads((B/'cpu-inputs.json').read_text())
    cpu=json.loads((e/'metrics/byte-lm-cpu-intake.json').read_text())
    assert inventory['complete'] and not inventory['missing']
    assert len(cpu['runs'])==len(inventory['sha256_by_job'])==41
    assert {row['job']:{k:row[k] for k in ('log_sha256','weight_sha256')}
            for row in cpu['runs']}==inventory['sha256_by_job']
    from hashlib import sha256
    frozen=(c/'main-freeze.json').read_bytes()
    assert sha256(frozen).hexdigest()=='1e828895079e95e4d34304a19d983021f81957e3739bdfb1152a9bfe13e9aa64'
    panel=json.loads(frozen)
    assert panel['test_execution']=='cpu_fp32' and panel['primary']==['abc','tree']
    assert panel['seeds']==[25,26,27] and panel['extension']['seeds']==[28,29]
    for role,path in [('b',B/'cpu-inputs.json'),('e',e/'metrics/byte-lm-cpu-intake.json')]:
        assert panel['source_registries'][role]['sha256']==sha256(path.read_bytes()).hexdigest()
    assert len(panel['runs'])==41 and len(panel['direct'])==4
    assert {r['job_id']:{k:r[k] for k in ('log_sha256','weight_sha256')}
            for r in panel['runs']}==inventory['sha256_by_job']
    receipt=json.loads((e/'metrics/abc-tree-extension-cal-intake.json').read_text())
    assert receipt['selection_unchanged'] and receipt['split']=='cal' and not receipt['test_used']
    by_job={r['job']:r for r in receipt['runs']}
    assert len(by_job)==len(receipt['runs'])==10
    lookup={}
    added=0
    for item in inventory['registry_fragment']['extension']['runs']:
        key=item['seed'],item['candidate']
        assert key not in lookup and key[0] in (28,29) and key[1] in ('abc','tree')
        lookup[key]=ROOT.parent/item['log']
    for seed in (25,26,27):
        for name in ('abc','tree'):
            lookup[seed,name],=(B/f'main/main-{name}-{seed}').glob('*.jsonl')
    runs={}
    configs={}
    for key,path in sorted(lookup.items()):
        seed,name=key
        r=read(path,series='central' if seed<28 else 'extension')
        assert (r['seed'],r['id'])==key
        assert configs.setdefault(name,r['config'])==r['config']
        assert inventory['sha256_by_job'][path.parent.name]==dict(
            log_sha256=r['log_sha'],weight_sha256=r['weights'])
        point=r['curve'][-1]
        source=by_job[path.parent.name]
        assert all(source[k]==v for k,v in inventory['sha256_by_job'][path.parent.name].items())
        assert source['cal_nll']==point['cal'] and source['train_seconds']==point['seconds']
        if seed>=28:
            added+=point['seconds']
        runs[key]=(point,lines(path)[-2]['docs'])
    pairs=[]
    deltas={}
    for seed in range(25,30):
        row=[seed]
        for name in ('abc','tree'):
            if (seed,name) in runs:
                point=runs[seed,name][0]
                row.extend([number(point['cal'],7),number(point['seconds'],2)])
            else:
                row.extend(['—','—'])
        if all((seed,name) in runs for name in ('abc','tree')):
            d=[x-y for x,y in zip(runs[seed,'abc'][1],runs[seed,'tree'][1],strict=True)]
            assert len(d)==64
            deltas[seed]=d
            row.extend([number(mean(d),7),sum(x<0 for x in d)])
        else:
            row.extend(['—','—'])
        pairs.append(row)
    groups=[]
    for label,seeds,t in [('Исходные 25–27',(25,26,27),4.303),
                          ('Дополнительные 28–29',(28,29),12.706),
                          ('Все 25–29',(25,26,27,28,29),2.776)]:
        if not all(s in deltas for s in seeds):
            continue
        points=[mean(deltas[s]) for s in seeds]
        per_article=list(map(mean,zip(*(deltas[s] for s in seeds),strict=True)))
        center=mean(points)
        assert abs(center-mean(per_article))<1e-12
        sd=stdev(points)
        half=t*sd/len(points)**.5
        other=receipt[{3:'selection_starts',2:'additional_starts',5:'all_starts'}[len(seeds)]]
        ci=cal_interval(per_article)
        assert abs(other['delta_nll']-center)<1e-12 and abs(other['seed_sd']-sd)<1e-12
        assert all(abs(x-y)<1e-12 for x,y in zip(other['article_ci95'],ci,strict=True))
        if len(seeds)>=3:
            assert all(abs(x-y)<1e-12 for x,y in zip(other['seed_t_ci95'],(center-half,center+half),strict=True))
        groups.append([label,number(center,7),number(100*expm1(center),4),number(sd,7),
                       ' … '.join(number(x,7) for x in ci),
                       ' … '.join(number(x,7) for x in (center-half,center+half))])
    assert len(deltas)==5 and len(groups)==3
    return ('<h3>ABC и выбранный контроль Tree на калибровке</h3>'
            '<p>Основная оценка охватывает старты 25–27. Для дополнительных стартов сохранены модели, '
            'данные и расписание. Выбор контроля не повторялся. '
            f'На обучение дополнительных моделей ушло {number(added,2)} с.</p>'+
            grid(['Старт','NLL ABC','ABC, с','NLL Tree','Tree, с','ABC − Tree','ABC лучше из 64'],pairs)+
            grid(['Пары','Средняя ΔNLL','ΔPPL, %','Станд. откл. стартов','95% по статьям','95% по стартам'],groups)+
            '<p>На исходных трёх стартах в среднем лучше Tree. На каждом из двух дополнительных '
            'стартов ниже NLL у ABC. На всех пяти стартах 95% интервалы по статьям и по стартам '
            'включают ноль. Устойчивого преимущества ABC на калибровке не видно.</p>'
            '<p>Отрицательная разность означает меньшую NLL у ABC. Изменение PPL рассчитано из средней '
            'разности NLL. По статьям применена парная перевыборка после усреднения по стартам. '
            'Интервалы Стьюдента по стартам для трёх, двух и пяти пар используют коэффициенты 4,303, '
            '12,706 и 2,776. Для двух пар интервал рассчитан дополнительно к JOINT по плану B '
            'и крайне чувствителен к обоим наблюдениям. Сводка пяти пар объединяет две предыдущие группы. '
            'Расчёты на cal описательные, без поправки на отбор.</p>')


def scale_cal(e):
    from hashlib import sha256
    intake=json.loads((e/'metrics/scale-main-cal-intake.json').read_text())
    assert intake['split']=='cal' and intake['precision']=='bf16' and not intake['test_used']
    data={}
    for path in sorted((B/'scale').glob('*/*.jsonl')):
        r=read(path,series='scale')
        key=r['config']['scale'],r['id']
        assert key not in data and r['seed']==25 and r['curve'][-1]['tokens']==131072000
        data[key]=(r,lines(path)[-2]['docs'])
    rows=[]
    for size in (32,48):
        a,x=data[size,'abc']
        row=[size,number(a['params'],0),number(a['curve'][-1]['seconds'],2),number(mean(x),6)]
        b,y=data[size,'dense']
        delta=[l-r for l,r in zip(x,y,strict=True)]
        assert len(delta)==64 and abs(mean(delta)-a['curve'][-1]['cal']+b['curve'][-1]['cal'])<1e-10
        proof,=(r for r in intake['pairs'] if r['scale']==size and r['seed']==25)
        assert proof['train_sha256']==FROZEN['train_sha'] and proof['cal_sha256']==FROZEN['cal_sha']
        assert proof['target_steps']==16000 and proof['trained_bytes']==131072000
        for r,item in zip((a,b),proof['runs'],strict=True):
            assert r['weights']==item['weight_sha256'] and r['log_sha']==item['log_sha256']
            assert r['params']==item['parameters'] and r['curve'][-1]['cal']==item['cal_nll']
            assert r['curve'][-1]['seconds']==item['train_seconds']
            for file,key in [('job.json','manifest_sha256'),('gpu.receipt.json','receipt_sha256')]:
                assert sha256((e/'metrics'/item['job']/file).read_bytes()).hexdigest()==item[key]
        lo,hi=cal_interval(delta)
        assert [lo,hi]==proof['abc_minus_dense']['article_ci95']
        assert abs(mean(delta)-proof['abc_minus_dense']['delta_nll'])<1e-12
        assert sum(z<0 for z in delta)==proof['abc_better_articles']
        rows.append(row+[number(b['params'],0),number(b['curve'][-1]['seconds'],2),number(mean(y),6),
                         number(mean(delta),6),number(lo,6),number(hi,6),sum(z<0 for z in delta)])
    return ('<h3>Масштаб модели на старте 25</h3>'
            '<p>Для каждого размера сравниваем ABC и Dense на 131 072 000 байтах обучения. '
            'Разность NLL и её парный 95% интервал по 64 статьям относятся только к калибровке. '
            'Эти запуски исключены из выбора контроля и независимого теста.</p>'+
            grid(['Масштаб, млн','Веса ABC','ABC, с','NLL ABC','Веса Dense','Dense, с','NLL Dense',
                  'ABC − Dense','2,5%','97,5%','ABC лучше из 64'],rows))


def direct_cal(e):
    from .direct import plans,check
    from .extension import lock
    from hashlib import sha256
    jobs=plans(lock()['winner'])
    blob=(e/'metrics/direct-25-intake.json').read_bytes()
    assert sha256(blob).hexdigest()=='9c162dc6ee4c6d44a9e0c1dee8db96b94c7967096627956144b94ff51ccaf8d3'
    intake=json.loads(blob)
    short_runs={r['job']:r for r in intake['short_checkpoints']}
    assert set(short_runs)==set(jobs) and len(intake['pairs'])==4
    weights=set()
    rows=[]
    for job,(series,short,seed,n,anchor) in jobs.items():
        control='dense' if job.startswith('main-') else 'tree'
        timed=series=='time'
        paths=list((B/series/job).glob('*.jsonl'))
        anchor_path,=(B/'main'/anchor).glob('*.jsonl')
        steps=[n,16000] if short=='abc' else [16000,n]
        row=[control,'Время, с' if timed else 'Активные FLOP, П',*steps]
        path,=paths
        run=read(path,series=series)
        check(job,run,jobs)
        pair=[(path,run),(anchor_path,read(anchor_path))]
        if short!='abc':
            pair.reverse()
        assert [r['id'] for _,r in pair]==['abc',control]
        metric='train_seconds' if timed else 'ideal'
        proof,=(x for x in intake['pairs'] if x['control']==control and x['metric']==metric)
        raw=(B/'plans'/f'{control}25.json').read_bytes()
        assert sha256(raw).hexdigest()==proof['plan_sha256']
        plan=json.loads(raw)
        costs=[]
        docs=[]
        for (log,r),source,item in zip(pair,plan['observed'],[proof['abc'],proof['reference']],strict=True):
            end=r['curve'][-1]
            assert item['job']==log.parent.name
            if item['job']==job:
                assert item==short_runs[job]
            assert (r['log_sha'],r['weights'])==(item['log_sha256'],item['weight_sha256'])
            weights.add(r['weights'])
            assert len(r['curve'])==item['lr_rows_checked']
            assert (end['step'],end['tokens'])==(item['target_steps'],item['train_bytes'])
            assert (end['cal'],end['seconds'])==(item['cal_nll'],item['train_seconds'])
            assert source['ideal']*end['step']==item['ideal_active_matrix_flops']*16000
            costs.append(end['seconds'] if timed else source['ideal']*end['step']/16000/1e15)
            docs.append(lines(log)[-2]['docs'])
        delta=[a-b for a,b in zip(*docs,strict=True)]
        assert len(delta)==64
        assert abs(mean(delta)-proof['cal_delta_abc_minus_control'])<1e-12
        assert sum(x<0 for x in delta)==proof['cal_articles_favoring_abc']
        assert abs(costs[0]/costs[1]-1-proof['relative_budget_delta_abc_over_control'])<1e-12
        lo,hi=cal_interval(delta)
        rows.append(row+[number(x,5) for x in costs]+[number(100*(costs[0]/costs[1]-1),4),
                    number(mean(delta),6),number(lo,6),number(hi,6),sum(x<0 for x in delta)])
    assert len(weights)==7
    return ('<h3>Прямые сравнения на старте 25</h3>'
            '<p>Короткий запуск обучается с нуля по собственному косинусному расписанию. Второй участник сохраняет исходные 16 000 обновлений. Расход измеряем в секундах обучения или рассчитываем в единицах 10¹⁵ активных матричных операций прямого прохода. Отклонение равно 100 × (расход ABC / расход контроля − 1). Четыре новых запуска заняли 3 428,05 с обучения. Три исходных запуска по 16 000 шагов уже учтены в основной серии. В двух сравнениях с Tree использованы одни и те же веса Tree25. Все семь SHA весов и четыре пары сверены с e/metrics/direct-25-intake.json.</p>'+
            grid(['Контроль','Бюджет','Шаги ABC','Шаги контроля','Расход ABC','Расход контроля',
                  'Отклонение, %','Δ cal NLL','2,5% статей','97,5% статей','ABC лучше из 64'],rows)+
            '<p>Разности ABC минус контроль и парные интервалы относятся к 64 статьям cal на одном старте. Они не оценивают разброс между стартами.</p>')


def budget_case(runs,control):
    plan=json.loads((B/f'plans/{control.lower()}25.json').read_text())
    pair=[next(r for r in runs if r['id']==name and r['seed']==25) for name in ('abc',control.lower())]
    for r,obs in zip(pair,plan['observed']):
        assert r['weights']==obs['weights'] and r['curve'][-1]['seconds']==obs['train_seconds']
    first,second=[r['curve'][-1] for r in pair]
    delta=first['cal']-second['cal']
    ratio=first['seconds']/second['seconds']
    docs=[lines(ROOT.parent/r['log'])[-2]['docs'] for r in plan['observed']]
    diff=[a-b for a,b in zip(*docs)]
    assert len(diff)==64 and abs(mean(diff)-delta)<1e-10
    lo,hi=cal_interval(diff)
    metrics={'train_seconds':'Время обучения, с','ideal':'Активные матричные FLOP, П','executed':'Плотные матричные FLOP, П'}
    rows=[]
    for condition in plan['plans']:
        key=condition['metric']
        unit=1 if key=='train_seconds' else 1e15
        values=[number(r[key]/unit,3) for r in plan['observed']]
        steps=[number(r['steps'],0) for r in condition['runs']]
        rows.append([metrics[key],*values,*steps])
    return (f'<h3>Разные ограничения для ABC и {control}</h3>'
            f'<p>На старте 25 после одинаковых 131 072 000 предсказаний разность ABC − {control} '
            f'по cal составила {number(delta,6)} нат/байт. ABC затратила в {number(ratio,3)} раза '
            f'больше времени обучения. ABC показала меньшую NLL на {sum(v<0 for v in diff)} из 64 статей. '
            f'Парный 95% интервал по статьям от {number(lo,6)} до {number(hi,6)}. '
            'Это диагностический срез cal одного старта, без учёта разброса между инициализациями '
            'и без поправки на отбор. Перевыборка 64 пар с возвращением, 10 000 повторов, генератор Python со стартом 26026 по JOINT.</p>'+
            grid(['Ограничение','ABC, 16k',f'{control}, 16k','План ABC',f'План {control}'],rows)+
            '<p>Два правых столбца — расчётное число обновлений при одинаковом бюджете по '
            'меньшему расходу из пары. В первых двух числовых столбцах показан фактический '
            'секундомер или расчёт для матричных операций прямого прохода, П = 10¹⁵. '
            'Расчётное число шагов не является прямой оценкой качества при этом ограничении.</p>')


def training(runs,c):
    if not runs:
        return '<p>Завершённых основных запусков в этой сборке пока нет.</p>'
    winner=selection(runs)
    controls=[r for r in runs if r['id'] in CONTROLS]
    cost_hours=sum(r['curve'][-1]['seconds'] for r in controls)/3600
    text=(f'<p>Проверено {len(controls)} из 15 запусков пяти кандидатов. '
          f'На их обучение ушло {number(cost_hours,2)} ч. Выбор требует всех трёх стартов каждого кандидата.</p>')
    if winner:
        from .extension import lock
        fixed=lock()
        assert fixed['winner']==winner['winner']=='tree' and fixed['scores']==winner['scores']
        text=(f"<p>Минимум средней калибровочной NLL у <b>{winner['winner']}</b>. "
              f"На обучение пяти кандидатов ушло {number(winner['seconds'],3)} с ({number(winner['seconds']/3600,2)} ч). В b/selected-25-27.json сохранены SHA журналов и весов всех 18 запусков, включая ABC. Независимая сверка C подтвердила выбор и стоимость. Основное сравнение охватывает старты 25–27. Дополнительные старты не участвуют в выборе контроля.</p>")
        text+=grid(['Контроль','Средняя cal NLL на 25–27'],
                   [[name,number(score,7)] for name,score in sorted(winner['scores'].items(),key=lambda item:item[1])])
    main_ids=('abc','tree','mid','spec','dense','moe','ab','ab_aligned','wide')
    core=[r for r in runs if r['id'] in main_ids and r['seed'] in (25,26,27)]
    assert len(core)==len({r['weights'] for r in core})==27
    summary=[]
    for name in main_ids:
        group=sorted((r for r in core if r['id']==name),key=lambda r:r['seed'])
        assert [r['seed'] for r in group]==[25,26,27]
        scores=[r['curve'][-1]['cal'] for r in group]
        summary.append([name,*[number(x,6) for x in scores],number(mean(scores),6),
                        number(stdev(scores),6),number(mean(r['curve'][-1]['seconds'] for r in group),1)])
    seconds=sum(r['curve'][-1]['seconds'] for r in core)
    from hashlib import sha256
    blob=(c/'main-central-intake-crosscheck.json').read_bytes()
    assert sha256(blob).hexdigest()=='e62a92c387b9829f14b258c927100fe5fe25ce80b631fcfe6758a88107c20ee7'
    receipt=json.loads(blob)
    assert receipt['jobs']==receipt['job_and_gpu_receipt_sha_verified_locally']==len(core)
    assert receipt['all_log_and_weight_shas_agree'] and not receipt['receipt_metadata_only']
    assert receipt['max_abs_difference']==dict(cal_nll=0,train_seconds=0)
    assert abs(receipt['train_seconds_total']-seconds)<1e-8
    assert all(receipt[k+'256']==FROZEN[k] for k in ('train_sha','cal_sha'))
    text+='<h3>Девять моделей на одинаковом объёме текста</h3>'
    text+=f'<p>На обучение 27 моделей ушло {number(seconds,3)} с ({number(seconds/3600,2)} ч), включая 15 запусков для выбора контроля. C независимо сверил все 27 заданий, GPU-квитанции, SHA журналов и весов, NLL и время обучения (c/main-central-intake-crosscheck.json, коммит e67bf0c). Для каждой модели приведены NLL на cal, разброс между стартами и среднее время обучения.</p>'
    text+=grid(['Модель','25','26','27','Средняя NLL','Станд. откл.','Обучение, с'],summary)
    text+='<details><summary>Журналы отдельных запусков</summary>'
    rows=[]
    for r in runs:
        d=r['curve'][-1]
        rows.append([r['id'],r['seed'],number(d['cal'],6),number(exp(d['cal']),4),number(d['train'],6),
                     number(d['seconds'],1),number(r['total'],1),number(r['peak']/2**30,2),r['weights'][:12]])
    return (text+grid(['Модель','Seed','Cal','PPL','Train¹','Обучение, с','Итого, с','Пик GiB','SHA-256'],rows)+
            '<small>¹ Среднее последнего отрезка. Итого включает оценку и сохранение последней попытки.</small></details>'+
            '<h3>Калибровочная NLL по шагам</h3>'+curves(runs)+
            '<details><summary>Конец обучения · с шага 8 000</summary>'+
            curves([dict(r,curve=[d for d in r['curve'] if d['step']>=8000]) for r in runs])+
            '</details><details><summary>Обучающая NLL по шагам</summary>'+curves(runs,metric='train')+'</details>'+
            '<details><summary>Кривая по затраченному времени</summary>'+curves(runs,axis='seconds')+
            '<p>Средние по доступным стартам на одинаковых шагах. Линии соединяют замеры.</p></details>')


def audit(path):
    data=json.loads(path.read_text())
    labels=dict(mid='Общие признаки',tree='Tree',specialization='Поправки A',
                global_rows='Общие строки',stage='Строки пары',local='Личные строки',alignment='Адаптеры')
    labels['global']=labels['global_rows']
    rows=[]
    for key,vals in data['disabled_first_document'].items():
        rows.append([labels[key],number(vals[0]['max_logit_delta'],8),number(vals[0]['delta_nll'],8)])
    return grid(['Отключено','Макс. |Δ логит|','Δ NLL'],rows)


def residual_probe(e):
    from hashlib import sha256
    root=e/'metrics'
    intake=json.loads((root/'residual-25-27-cal-intake.json').read_text())
    assert not intake['test_used'] and intake['precision']=='bf16'
    proof=intake['residual_minus_sum']
    rows,ds=[],[]
    values=[summarize(json.loads((B/'probes/abc25.json').read_text()))]
    elapsed=0
    for seed in (25,26,27):
        paths=[next((B/folder).glob('*.jsonl')) for folder in
               (f'secondary/main-abc-residual-{seed}',f'main/main-abc-{seed}')]
        left,right=map(read,paths)
        assert left['config']==dict(right['config'],link='residual')
        for path,run in zip(paths,(left,right)):
            item,=(x for x in intake['runs'] if x['job']==path.parent.name)
            assert (item['weight_sha256'],item['log_sha256'])==(run['weights'],run['log_sha'])
            assert item['train_seconds']==run['curve'][-1]['seconds']
        if seed==25:
            assert right['weights']==values[0]['weights']
        delta=[x-y for x,y in zip(*(lines(p)[-2]['docs'] for p in paths),strict=True)]
        ds.append(delta)
        assert len(delta)==64 and abs(mean(delta)-proof['starts'][str(seed)]['delta_nll'])<1e-12
        rows.append([seed,*[number(r['curve'][-1]['cal'],6) for r in (left,right)],
                     number(mean(delta),6),sum(x<0 for x in delta),number(left['curve'][-1]['seconds'],2)])
        probe,=(x for x in intake['fp32_cal_probes'] if x['training_job']==paths[0].parent.name)
        folder=root/probe['job']
        for name,key in [('job.json','manifest_sha256'),('gpu.receipt.json','receipt_sha256'),('probe.json','probe_sha256')]:
            assert sha256((folder/name).read_bytes()).hexdigest()==probe[key]
        receipt=json.loads((folder/'gpu.receipt.json').read_text())
        assert receipt['status']=='passed' and receipt['outputs_sha256']['probe.json']==probe['probe_sha256']
        elapsed+=receipt['elapsed_s']
        data=json.loads((folder/'probe.json').read_text())
        r=summarize(data)
        assert data['config']==left['config'] and r['weights']==left['weights']==probe['weight_sha256']
        assert r['n_docs']==16 and data['precision']=='fp32' and probe['global_additivity']<1e-7
        values.append(r)
    avg=list(map(mean,zip(*ds,strict=True)))
    half=4.303*stdev(map(mean,ds))/3**.5
    assert abs(mean(avg)-proof['delta_nll'])<1e-12 and list(cal_interval(avg))==proof['article_ci95']
    assert [mean(avg)-half,mean(avg)+half]==proof['seed_t_ci95']
    labels={'nll':'NLL FP32','delta_tree':'Без Tree','delta_second':'Без второго уровня','delta_a':'Без A',
            'delta_a_without_tree':'Без A при выключенном Tree','interaction':'Взаимодействие абляций',
            'median_cos_depth':'Медиана косинуса между уровнями',
            'median_cos_layer':'Медиана косинуса между слоями'}
    diagnostics=[[label,*[number(r[key],8) for r in values]] for key,label in labels.items()]
    for key,label in [('negative_depth','Отрицательные косинусы уровней из 10'),
                      ('negative_layers','Отрицательные косинусы слоёв из 10')]:
        diagnostics.append([label,*[len(r[key]) for r in values]])
    diagnostics.append(['Отрицательные взаимодействия из 16',*[r['negative_docs'] for r in values]])
    return (grid(['Старт','Residual','Sum','ΔNLL','Residual лучше из 64','Обучение residual, с'],rows)+
            f'<p>Три диагностики residual на 16 статьях FP32 заняли {number(elapsed,2)} с. Для суммы такая диагностика есть только на старте 25. Все изменения NLL в следующей таблице измерены при фиксированных весах.</p>'+
            grid(['Показатель','Sum 25','Residual 25','Residual 26','Residual 27'],diagnostics))


def probe_table(run):
    data=json.loads((B/'probes/abc25.json').read_text())
    r=summarize(data)
    assert r['weights']==run['weights'] and data['config']==run['config']
    assert r['n_docs']==16 and data['precision']=='fp32'
    labels={'drop_both':'Без Tree','drop_second':'Без второго уровня',
            'drop_a':'Без A','drop_both_and_a':'Без Tree и A',
            'weaker':'Сила узлов × 0,95','stronger':'Сила узлов × 1,05',
            'negative':'Прямой путь −0,05u','positive':'Прямой путь +0,05u'}
    rows=[]
    for key,label in labels.items():
        changes=data['changes'][key]['docs']
        rows.append([label,number(mean(changes),8),sum(v<0 for v in changes),
                     number(min(changes),7),number(max(changes),7)])
    delta=grid(['Изменение','Средняя ΔNLL','Ниже на статьях','Мин. Δ','Макс. Δ'],rows)
    rows=[]
    for layer,other in zip(data['layers'],data['global_vs_peers']):
        rms=layer['rms_input_raw_target']
        rows.append([layer['layer'],number(layer['cosine'],5),number(other,5),
                     *[number(raw/target,3) for _,raw,target in rms]])
    matrix=grid(['Слой','cos уровней','cos с остальными','RMS₁ / RMS₈','RMS₂ / RMS₉'],rows)
    return (f'<p>На первых 16 статьях cal в FP32 исходная NLL равна {number(r["nll"],7)}. '
            'Условия отличаются от проверки на одной статье в BF16. Изменяем обученную '
            'модель без обновления параметров. В таблице приведены сдвиги относительно исходной NLL.</p>'+delta+
            f'<p>При работающем Tree отключение A даёт {number(r["delta_a"],8)} нат/байт, '
            f'при отключённом Tree — {number(r["delta_a_without_tree"],8)}. Разность '
            f'{number(r["interaction"],8)} отрицательна в {r["negative_docs"]} статьях из 16. '
            'Знак указывает на возможный конфликт, но величина мала. '
            'Второй уровень отвечает за заметную часть эффекта отключения Tree.</p>'
            '<details><summary>Градиенты и амплитуды по слоям</summary>'+matrix+
            '<p>Первый косинус сравнивает два вклада в градиент матрицы T. '
            'Второй сопоставляет вклад слоя в общие строки с суммой остальных слоёв. '
            'Последние два столбца сопоставляют среднеквадратичные амплитуды узлов '
            'и исходных групп, к которым эти узлы добавляются.</p></details>'
            f'<p>Косинус между уровнями отрицателен в {len(r["negative_depth"])} слоях из 10, '
            f'медиана {number(r["median_cos_depth"],5)} близка к нулю. '
            f'Для общих строк отрицательный знак наблюдается в {len(r["negative_layers"])} слоях, '
            f'медиана {number(r["median_cos_layer"],5)}. Выраженного противодействия нет.</p>'
            f'<p>Производная по прямой связи равна {number(r["skip_grad"],6)}. '
            'Прямое добавление 0,05u после обучения немного увеличило потери. '
            'Остаточная связь проверяется отдельно при обучении с нуля. '
            'Эта гипотеза не участвует в выборе основного контроля.</p>')


def big_audit(path,run):
    data=json.loads(path.read_text())
    assert data['weight_sha256']==run['weights'] and data['log_sha256']==run['log_sha']
    assert data['split_sha256']==FROZEN['cal_sha'] and data['config']==run['config']
    assert data['unique_parameters']==run['params'] and data['step']==16000
    last=lines(B/'main/main-abc-25/full-25.jsonl')[-2]
    producer=last['docs']
    observed=[round(hit*2*64*4096) for layer in last['load'] for hit in layer]
    assert len(observed)==40 and observed==data['route_counts']==data['producer_route_counts']
    assert data['batch_windows']==32 and data['liveness']['nonzero_loaded_gains']==120
    first=path.with_name('abc25-audit.json')
    prev=json.loads(first.read_text())
    assert prev['weight_sha256']==run['weights']
    assert [r['sha256'] for r in prev['docs']]==[r['sha256'] for r in data['docs']]
    values=[r['nll_sum']/r['bytes'] for r in data['docs']]
    assert len(values)==len(producer)==len({r['sha256'] for r in data['docs']})==64
    delta=max(abs(x-y) for x,y in zip(values,producer))
    assert abs(delta-data['max_producer_nll_delta'])<1e-10
    grads=data['bank_gradients']
    rows=[]
    for name,layers in data['consumers'].items():
        g=grads[name]
        norms=g['per_invocation_norm']
        assert len(norms)==2*len(layers) and min(norms)>0
        rows.append([name,', '.join(map(str,layers)),len(norms),number(min(norms),6),
                     number(g['norm'],6),'%.3g'%g['max_additivity_error']])
    n=sum(len(g['per_invocation_norm']) for g in grads.values())
    error=max(g['max_additivity_error'] for g in grads.values())
    assert len(rows)==len(grads)==16 and n==60
    detail=grid(['ID строк','Слои','Вкладов','Мин. норма','Норма суммы','Ошибка'],rows)
    return (f'<p>В повторном аудите отдельный функциональный загрузчик C восстановил ABC25 после 16 000 шагов. '
            f'Для 64 статей cal в BF16 тренер получил {number(mean(producer),9)}, '
            f'загрузчик — {number(mean(values),9)} нат/байт. Максимальное расхождение на одной статье '
            f'равно {number(delta,9)}. Хеши данных, журнала и весов совпали.</p>'
            '<p>Пакет из 32 окон и порядок арифметики согласованы с тренером. '
            'Коэффициенты складываются в FP32, после умножения на признаки выполняется '
            'одно приведение типа. Все 40 суммарных счётчиков маршрутов совпали.</p>'
            '<h3>Отключения на первой статье cal</h3>'
            '<p>Знак Δ показывает, как изменилась NLL после отключения при неизменных остальных весах.</p>'+
            audit(path)+'<p>Все семь отключений меняют логиты. Удаление Tree увеличивает потери. '
            'Отключение A и адаптеров по отдельности немного снижает потери на этой статье. '
            'Этого недостаточно для оценки их влияния при переобучении.</p>'
            '<details><summary>Почему сохранён первый аудит</summary>'
            '<p>При пакете из 16 окон и более раннем округлении коэффициентов независимая '
            'NLL составляла 0,973618859, максимальная разность по статье — 0,000310242. '
            'Эффект отключения A на первой статье сменил знак после согласования порядка '
            'вычислений. Ниже исходная таблица для сравнения.</p>'+audit(first)+'</details>'+
            f'<details><summary>Как {n} вкладов образуют градиенты {len(rows)} наборов строк</summary>'
            f'<p>У всех вызовов ненулевая норма. Максимальное абсолютное расхождение суммы '
            f'вкладов с общим градиентом равно {error:.3g}.</p>'+detail+'</details>')


def olala(path):
    data=json.loads(path.read_text())
    rows=[]
    for r in sorted(data,key=lambda d:(d['routes'],d['name'])):
        rows.append([r['name'].removesuffix('-2501.pt'),number(r['bytes'],0),r['routes'],
                     number(r['weight_nmse'],7),number(r['cal_mix_nmse'],7),'%.2g'%abs(r['diff'])])
    return grid(['Пакет','Байт на диске','Маршруты','NMSE весов','NMSE смеси','|Δ аудита|'],rows)


def olala_test(c,d):
    from hashlib import sha256
    audit=(d/'results/cpu-test-audit.json').read_bytes()
    assert sha256(audit).hexdigest()=='f0e5ab1a25af125f532fb232b8954524096a153f24206b3f7fd3ca46fb014869'
    audit=json.loads(audit)
    def load(key,name):
        raw=(c/name).read_bytes()
        assert sha256(raw).hexdigest()==audit['source_sha256'][key]
        return json.loads(raw)
    data=load('summary','olala-cpu-test-summary.json')
    receipt=load('receipt','olala-cpu-test-aggregate-receipt.json')
    assert receipt['max_absolute_aggregate_difference']==audit['independent_aggregate_max_difference']==0
    assert receipt['input_receipt_sha256']==audit['input_receipt_sha256']
    for k in ('binding','release','plan','windows','panel_receipt'):
        assert data[k+'_sha256']==audit['cpu_'+k+'_sha256']==receipt[('tokenized_' if k=='windows' else '')+k+'_sha256']
    assert data['backend']=='cpu' and data['split']=='test' and data['tiled']
    assert data['arm_order']==json.loads((d/'results/cpu-test-input-receipt.json').read_text())['arm_order']
    runs=data['runs']
    assert len(runs)==receipt['conditions']==22 and data['documents']==24
    arms=[]
    for name in data['arm_order']:
        r=runs[name]
        assert r['tokens']==3048
        loss=r['nll_sum']/r['tokens']
        assert abs(exp(loss)-r['ppl'])<1e-10
        assert r['modeled_file_bytes']==runs['native']['modeled_file_bytes']-r['replaced_native_bytes']+r['patch_file_bytes']
        arms.append([name,number(loss,6),number(r['ppl'],5),number(r['patch_file_bytes'],0),number(r['modeled_file_bytes'],0)])
    for family,key,left,right in [('native','shared-private',3,0),('native','shared-native',3,12),
                                  ('a','adaptive-replay',13,19)]:
        values=data['families'][family]['contrasts'][key]['paired_seed_delta_nll']
        for i,value in enumerate(values.values()):
            a=runs[data['arm_order'][left+i]]
            b=runs[data['arm_order'][right if right==12 else right+i]]
            assert abs((a['nll_sum']-b['nll_sum'])/3048-value)<1e-10
    rows=[]
    for family in data['families'].values():
        contrasts=family['contrasts']
        secondary=sorted((v['disagreement_p'],k) for k,v in contrasts.items() if k!=family['primary_contrast'])
        adj=0
        for i,(p,k) in enumerate(secondary):
            adj=min(1,max(adj,p*(len(secondary)-i)))
            assert abs(adj-contrasts[k]['holm_p'])<1e-10
        for name,v in contrasts.items():
            delta=v['delta_nll']
            assert v['tokens']==3048 and v['documents']==24
            for x,y in zip([delta,*v['ci95_documents']],[v['delta_ppl_percent'],*v['ci95_ppl_percent']],strict=True):
                assert abs(100*(exp(x)-1)-y)<1e-10
            seeds=list(v['paired_seed_delta_nll'].values())
            assert abs(mean(seeds)-delta)<1e-10
            if len(seeds)>1:
                assert abs(stdev(seeds)-v['seed_stdev'])<1e-10
            rows.append([name,number(delta,6),number(v['delta_ppl_percent'],3),
                         *[number(x,3) for x in v['ci95_ppl_percent']],
                         number(v['holm_p'],3) if 'holm_p' in v else 'основной'])
    assert len(rows)==receipt['contrasts']==17
    return ('<p>Изменения PPL рассчитаны из разностей NLL в натах на токен. В таблице приведены парные 95% интервалы по статьям. Поправка Холма применяется отдельно к десяти дополнительным сравнениям квантования и пяти сравнениям специализации. Сами интервалы приведены без поправки.</p>'+
            grid(['Контраст','ΔNLL','ΔPPL, %','Низ, %','Верх, %','p Холма'],rows)+
            '<details><summary>Все 22 условия теста CPU</summary>'+
            grid(['Условие','NLL','PPL','Пакет, Б','Расчётный файл, Б'],arms)+'</details>')


def olala_test_input(d):
    from hashlib import sha256
    raw=(d/'results/cpu-test-input-receipt.json').read_bytes()
    assert sha256(raw).hexdigest()=='07bab370ae1cbca96a1848f95e50cde5a7848fba2cf492eb56b84a850af39dee'
    receipt=json.loads(raw)
    assert receipt['status']=='bound_before_inference'
    arms=receipt['arm_order']
    assert len(arms)==len(set(arms))==22 and 'native' in arms
    assert {f'a-{method}-{seed}' for method in ('adaptive','planned','replay')
            for seed in (26,27,28)}==set(arms[-9:])
    score=receipt['source_and_scoring']
    assert (score['documents'],score['prefix_tokens'],score['score_from'],score['targets'])==(24,128,1,3048)
    mode=receipt['execution']
    assert mode['backend']=='cpu' and mode['tiled'] and mode['tile']==64 and mode['threads']==2
    return ('<p>23 декабря 2026 года в 13:00:23 UTC перед инференсом C зафиксировал входные данные и '
            'порядок 22 условий. На каждое условие приходится 3 048 целей по 24 статьям. '
            'В каждом окне из 128 токенов оценивались последние 127. '
            'Вычисления выполнены в BF16 на двух потоках CPU блоками по 64. '
            'Квитанция входа — <code>d/results/cpu-test-input-receipt.json</code>.</p>')


def olala_cpu_cal(d,c):
    data=json.loads((d/'results/cpu-cal-native-audit.json').read_text())
    audit_path=c/'olala-cpu-cal-native-audit.json'
    audit=json.loads(audit_path.read_text())
    link=audit['joint2501_paired_integrity']
    local=json.loads((d/'results/cpu-canonical-local.json').read_text())['results']
    assert len(local)==21 and all(x['physical_sha256']!=x['windows_sha256'] for x in local.values())
    assert sum(x['tensors'] for x in local.values())==50604
    assert sum(x['tensor_bytes'] for x in local.values())==1645155008
    for item in link['joint2501_artifacts']:
        archive=local[f"L{item['layer']:02d}-256-shared-2501.pt"]
        assert archive['canonical_sha256']==item['canonical_sha256']
        assert archive['recipe_sha256']==item['recipe_sha256']
        assert archive['physical_sha256']==item['cpu_archive_sha256']
        assert archive['windows_sha256']==item['cuda_archive_sha256']
    assert data['contrasts']==audit['contrasts']
    assert link['documents_sha256']==data['documents_sha256']
    assert link['cpu_receipt_sha256']==data['native_panel_receipt_sha256']
    assert link['ordered_ids_matched'] and link['documents']==24
    assert (link['score_from'],link['inputs_per_document'],link['targets_per_document'])==(1,128,127)
    assert (link['bootstrap_seed'],link['bootstrap_repeats'])==(26026,10000)
    effect=data['contrasts']['l00-l18-l35-shared256-native']
    assert link['cpu_minus_cuda_delta_nll_per_target']==effect['cpu_minus_gpu_effect']
    assert link['article_ci95_nll_per_target']==effect['cpu_minus_gpu_article_ci95_nll']
    dev=json.loads((d/'results/cpu-dev-comparison.json').read_text())
    assert [a['layer'] for a in link['joint2501_artifacts']]==[0,18,35]
    for artifact,reference in zip(link['joint2501_artifacts'],dev['comparison']['linux_reconstructions'],strict=True):
        for key in ('layer','recipe_sha256','canonical_sha256'):
            assert artifact[key]==reference[key]
        assert artifact['cpu_archive_sha256']==reference['linux_container_sha256']
        assert artifact['cuda_archive_sha256']==reference['windows_container_sha256']
    gpu=json.loads((d/'results/cal-joint-summary.json').read_text())['runs']
    assert data['split']=='cal' and not data['test_used']
    assert data['documents']==24 and data['targets_per_condition']==24*127
    rows=[]
    shared,private='l00-l18-l35-shared256','l00-l18-l35-private256'
    arms=link['backend_nll_by_arm']
    head=json.loads((d/'results/cpu-cal-head-72.json').read_text())
    assert head['split']=='cal' and head['exact_nll'] is True
    assert head['original_receipt_sha256']==link['cpu_receipt_sha256']
    assert head['arms']==len(arms)==len(head['head_node_seconds'])==3
    assert head['document_pairs']==data['documents']*head['arms']==72
    scores={}
    levels=[]
    for key,arm,name in [('native','native','Исходная'),(shared,'shared','Общий словарь'),
                         (private,'private','Личный словарь')]:
        values=arms[arm]
        cpu,cuda=(values[k+'_mean_nll_per_target'] for k in ('cpu','cuda'))
        scores[key]=(cpu,cuda)
        assert abs(cuda-gpu[key]['nll_sum']/3048)<1e-10
        delta=values['cpu_minus_cuda_nll_per_target']
        assert abs(cpu-cuda-delta)<1e-10
        lo,hi=values['article_ci95_nll_per_target']
        levels.append([name,number(cpu,6),number(cuda,6),number(delta,6),number(lo,6),number(hi,6)])
    baseline=grid(['Вариант','NLL CPU','NLL CUDA','CPU − CUDA','2,5%','97,5%'],levels)
    for a,b,title in [(shared,'native','Общий − native'),(private,'native','Личный − native'),
                      (shared,private,'Общий − личный')]:
        c=data['contrasts'][a+'-'+b]
        for i,mode in enumerate(('cpu','gpu')):
            assert abs(scores[a][i]-scores[b][i]-c[mode]['delta_nll'])<1e-10
        assert gpu[a]['tokens']==gpu[b]['tokens']==3048
        assert abs((gpu[a]['nll_sum']-gpu[b]['nll_sum'])/3048-c['gpu']['delta_nll'])<1e-10
        gap=c['cpu_minus_gpu_effect']
        assert abs(c['cpu']['delta_nll']-c['gpu']['delta_nll']-gap)<1e-10
        row=[title]
        for mode in ('cpu','gpu'):
            v=c[mode]
            nll=[v['delta_nll'],*v['article_ci95_nll']]
            ppl=[v['ppl_delta_pct'],*v['article_ci95_ppl_pct']]
            assert all(abs((exp(x)-1)*100-y)<1e-9 for x,y in zip(nll,ppl,strict=True))
            row.append(f'{number(ppl[0],3)} [{number(ppl[1],3)}, {number(ppl[2],3)}]')
        lo,hi=c['cpu_minus_gpu_article_ci95_nll']
        rows.append([*row,f'{number(gap,6)} [{number(lo,6)}, {number(hi,6)}]'])
    return baseline+('<p>При переходе с CUDA на CPU у исходной сети NLL снизилась на 0,015093 нат на цель. '
                     'У общего словаря NLL выросла на 0,004195. Для обоих вариантов словаря интервалы '
                     'разности между платформами включают ноль. Поэтому смену знака относительно исходной '
                     'сети нельзя объяснять только изменением качества общего словаря.</p>')+grid(['Сравнение','ΔPPL CPU, %','ΔPPL CUDA, %','ΔNLL CPU − ΔNLL CUDA'],rows)


def grouped_cpu(d):
    r=json.loads((d/'results/cpu-grouped-dev.json').read_text())
    c=json.loads((d/'results/cpu-dev-comparison.json').read_text())
    assert r['split']=='historical_dev' and not r['test_used']
    assert r['documents_sha256']==c['comparison']['inputs']['identical_documents']
    assert set(r['arms'])==set(c['comparison']['arms']) and r['exact_hidden_nll_and_route_totals']
    assert [x['layer'] for x in r['route_checks'] if x['exact_routes_and_outputs']]==[0,18,19,35]
    assert r['physical_layer_executions']==36*r['head_executions']==108
    plan=r['full_panel_execution_counts']
    assert plan['isolated_layers']==36*plan['unique_arms']
    return (f"Выполнено {r['physical_layer_executions']} вызовов слоёв за {number(r['elapsed_seconds'],3)} с "
            f"при пиковом RSS {number(r['peak_rss_kib'],0)} КиБ. "
            f"Для {plan['unique_arms']} вариантов расчётное число вызовов при группировке составляет "
            f"{plan['grouped_layers']} вместо {plan['isolated_layers']} при раздельных проходах. "
            "Фактическое ускорение полной серии здесь не измерялось.")


def olala_cpu(d):
    data=json.loads((d/'results/cpu-dev-comparison.json').read_text())
    assert data['split']=='xxiii-historical-dev' and not data['test_used'] and data['layers']==36
    comparison=data['comparison']
    arms=comparison['arms']
    rows=[]
    for key,title in [('joint-shared','Joint shared'),('a-adaptive-26','Adaptive26')]:
        summary=comparison['paired_patch_effects'][key]
        patch,base=arms[key]['docs'],arms['native']['docs']
        for docs in (patch,base):
            assert [(x['doc_id'],x['target_tokens']) for x in docs]==[(i,95) for i in range(11,15)]
        cpu,gpu=([ (a[k]-b[k])/95 for a,b in zip(patch,base)] for k in ('cpu_nll_sum','gpu_nll_sum'))
        maximum=max(abs(x-y) for x,y in zip(cpu,gpu))
        assert abs(maximum-summary['max_abs_difference_in_paired_effect'])<1e-10
        assert abs(mean(cpu)-summary['mean_cpu_delta_nll'])<1e-10
        assert abs(mean(gpu)-summary['mean_gpu_delta_nll'])<1e-10
        rows.append([title,number(mean(cpu),8),number(mean(gpu),8),number(maximum,6),
                     sum(x*y<0 for x,y in zip(cpu,gpu))])
    return grid(['Вариант относительно native','ΔNLL CPU','ΔNLL CUDA','Макс. |ΔCPU − ΔCUDA|','Смен знака из 4'],rows)


def olala_roundoff(d):
    data=json.loads((d/'results/dev-roundoff-summary.json').read_text())
    first=data['first_output_difference']
    assert (first['layer'],first['document'],data['affected_documents'])==(18,11,[11])
    assert all(first[k]['different_elements']==0 for k in ('block_input','expert_input','route_weights'))
    expert=first['same_input_experts']['49']
    assert expert['up']['different_elements']==0
    down=expert['down_on_same_hidden']
    assert (down['different_elements'],down['elements'])==(8371,19200)
    assert down['max_abs']==2**-13 and expert['fp32_full']['max_abs']<9.32e-9
    layers=data['route_by_layer']
    assert set(layers)==set(map(str,range(36)))
    assert min(int(i) for i,r in layers.items() if r['order'] or r['set'])==19
    assert all(r['tokens']==384 and 0<=r['set']<=r['order']<=384 for r in layers.values())
    rows=[]
    for label,low,high in [('L00–18',0,19),('L19',19,20),('L20–35',20,36),('Все',0,36)]:
        n,m,o=[sum(layers[str(i)][key] for i in range(low,high)) for key in ('tokens','set','order')]
        rows.append([label,number(n,0),m,number(100*m/n,3),o,number(100*o/n,3)])
    assert (n,m,o)==(data['token_layer_positions'],data['route_set_changes'],data['route_order_changes'])
    return grid(['Слои','Позиций','Другой состав','Доля, %','Другой список','Доля, %'],rows)


def olala_profile(d):
    audit=json.loads((d/'results/joint-profile-parity.json').read_text())
    runs=json.loads((d/'results/joint-profile-summary.json').read_text())['runs']
    rows=[]
    for mode in ('native','tiled','eager'):
        r=runs[mode if mode=='native' else 'joint-'+mode]
        assert r['tokens']==380 and r['forward_seconds']==audit['forward_all_layers_s'][mode]
        rows.append([mode,number(r['ppl'],6),number(r['forward_seconds'],3),
                     number(audit['forward_changed_layers_s'][mode],3),
                     number(audit['peak_l18'][mode]/1e6,2),number(r['max_allocated_bytes']/1e6,2)])
    diff=audit['paired_document_nll_deltas']
    assert len(diff)==4 and [doc for doc,x in diff.items() if x]==['11']
    assert min(layer for layer,count in audit['routing_count_differences'] if count)==19
    assert abs(sum(diff.values())-(runs['joint-tiled']['nll_sum']-runs['joint-eager']['nll_sum']))<1e-6
    return grid(['Режим','PPL','36 слоёв, с','L00 + L18 + L35, с','Пик L18, МБ','Общий пик, МБ'],rows)


def olala_joint(d,l35=False):
    study='l35-seeds' if l35 else 'joint'
    data=json.loads((d/f'results/cal-{study}-summary.json').read_text())
    arms={'shared':'l35-q4rvq','private':'l35-q4rvq-private'} if l35 else {
        'shared':'l00-l18-l35-shared256','private':'l00-l18-l35-private256'}
    runs=data['runs']
    rows=[]
    for key,label in [('joint-shared-private','Общие − личные'),
                      ('joint-shared-native','Общие − исходная'),
                      ('joint-private-native','Личные − исходная')]:
        c=data['contrasts'][key.replace('joint-', 'l35-') if l35 else key]
        assert c['documents']==24 and c['tokens']==3048
        values=[]
        for seed in ('2501','2502','2503'):
            suffix='' if seed=='2501' else '-'+seed
            left,right=(runs['native' if mode=='native' else arms[mode]+suffix]
                        for mode in key.split('-')[1:])
            assert left['tokens']==right['tokens']==3048
            if key=='joint-shared-private':
                assert abs(left['patch_file_bytes']/right['patch_file_bytes']-1)<.0001
            values.append((left['nll_sum']-right['nll_sum'])/3048)
            assert abs(values[-1]-c['paired_seed_delta_nll'][seed])<1e-7
        assert abs(stdev(values)-c['seed_stdev'])<1e-7
        assert abs(100*(exp(mean(values))-1)-c['delta_ppl_percent'])<1e-7
        margin=4.30265273*stdev(values)/3**.5
        rows.append([label,*[number(v,6) for v in values],number(c['delta_ppl_percent'],3),
                     ' … '.join(number(v,3) for v in c['ci95_ppl_percent']),
                     ' … '.join(number(100*(exp(mean(values)+z*margin)-1),3) for z in (-1,1))])
    return grid(['Сравнение','ΔNLL 2501','ΔNLL 2502','ΔNLL 2503','ΔPPL, %',
                 '95% по статьям, %','95% по стартам, %'],rows)


def olala_private(d):
    data=json.loads((d/'results/cal-private-summary.json').read_text())
    runs=data['runs']
    rows=[]
    for key,label,prefix,size in [('l00-64-rvq','L00 × 64','l00-',64),
                                  ('l00-full-rvq','L00 × 256','l00-',256),
                                  ('l18-full-rvq','L18 × 256','l18-',256),
                                  ('l35-full-rvq','L35 × 256','l35-',256),
                                  ('joint-rvq','Три слоя × 256','l00-l18-l35-',256)]:
        c=data['contrasts'][key]
        values=c['paired_seed_delta_nll']
        assert c['documents']==24 and c['tokens']==3048
        for seed,delta in values.items():
            suffix='' if seed=='2501' else '-'+seed
            left,right=(runs[f'{prefix}{mode}{size}{suffix}'] for mode in ('shared','private'))
            assert abs(left['patch_file_bytes']/right['patch_file_bytes']-1)<.0001
            assert abs((left['nll_sum']-right['nll_sum'])/3048-delta)<1e-7
        assert abs(100*(exp(mean(values.values()))-1)-c['delta_ppl_percent'])<1e-7
        rows.append([label,*[number(values[k],6) if k in values else '—' for k in ('2501','2502','2503')],
                     number(c['delta_ppl_percent'],4),' … '.join(number(x,4) for x in c['ci95_ppl_percent'])])
    return grid(['Слой','ΔNLL 2501','ΔNLL 2502','ΔNLL 2503','ΔPPL, %','95% по статьям, %'],rows)


def olala_l35(d):
    data=json.loads((d/'results/cal-l35-controls-summary.json').read_text())
    runs,contrasts=data['runs'],data['contrasts']
    rows=[]
    for arm,label in [('native','Исходная'),('l35-guarded','Q5 для редких'),
                      ('l35-q4-func','Q4-func'),('l35-q4rvq','Q4 + общий RVQ'),
                      ('l35-q4rvq-private','Q4 + личный RVQ'),('l35-q5','Q5')]:
        run=runs[arm]
        assert run['status']=='complete' and run['tokens']==3048
        stats=['—']*3
        if arm!='native':
            c=contrasts[arm+'-native']
            assert c['documents']==24 and abs(c['delta_nll']-(run['nll_sum']-runs['native']['nll_sum'])/3048)<1e-7
            stats=[number(c['delta_ppl_percent'],4),' … '.join(number(v,4) for v in c['ci95_ppl_percent']),number(c['holm_p'],4)]
        rows.append([label,number(run['patch_file_bytes']/1e6,3),number(run['ppl'],5),*stats,number(run['forward_seconds'],3)])
    pair=contrasts['l35-q4rvq-private-matched']
    shared,private=runs['l35-q4rvq'],runs['l35-q4rvq-private']
    assert abs(pair['delta_ppl_percent']-100*(shared['ppl']/private['ppl']-1))<1e-7
    assert shared['patch_file_bytes']-private['patch_file_bytes']==3888
    return grid(['Вариант','Пакет, МБ','PPL','ΔPPL, %','95% по статьям, %','p Holm','Проход, с'],rows)


def olala_layers(d):
    local=json.loads((d/'results/joint-local-summary.json').read_text())
    cross=json.loads((d/'results/cross-local-summary.json').read_text())['cross-q4-256-48-2501']
    assert cross['total_book_count']==cross['shared_book_count']==32
    assert cross['independent_bytes']-cross['artifact_bytes']==cross['saved_bytes']==265482
    rows=[]
    for layer in ('0','18','35'):
        pairs=sorted(local[layer]['pairs'],key=lambda x:x['seed'])
        assert [r['seed'] for r in pairs]==[2501,2502,2503]
        delta=[]
        for r in pairs:
            assert abs(r['shared_file_bytes']-r['private_file_bytes'])<5000
            delta.append(r['shared_mix_nmse']-r['private_mix_nmse'])
            assert abs(delta[-1]-r['delta_mix_nmse'])<1e-10
        rows.append([f'L{int(layer):02}',*[number(x,6) for x in (*delta,mean(delta),stdev(delta))]])
    return grid(['Слой','2501','2502','2503','Среднее','Станд. отклонение'],rows)


def olala_wire(d):
    data=json.loads((d/'results/cal-native-wire-summary.json').read_text())
    runs,contrasts=data['runs'],data['contrasts']
    native=runs['native']
    rows=[]
    for arm,label in [('native','Исходная'),('l00-shared64','L00 × 64'),('l00-shared256','L00 × 256'),
                      ('l18-shared256','L18 × 256'),('l35-shared256','L35 × 256'),
                      ('l00-l18-l35-shared256','Три слоя × 256')]:
        run=runs[arm]
        assert run['status']=='complete' and run['tokens']==3048
        assert run['final_peak_allocated_bytes']==510327296
        assert run['modeled_file_bytes']==native['modeled_file_bytes']-run['replaced_native_bytes']+run['patch_file_bytes']
        stats=['—']*3
        if arm!='native':
            c=contrasts[arm+'-native']
            assert c['documents']==24 and abs(c['delta_nll']-(run['nll_sum']-native['nll_sum'])/3048)<1e-7
            stats=[number(c['delta_ppl_percent'],3),' … '.join(number(v,3) for v in c['ci95_ppl_percent']),number(c['holm_p'],4)]
        rows.append([label,number(run['ppl'],5),*stats,number(run['modeled_file_bytes']/1e9,3),number(run['forward_seconds'],3)])
    interaction=contrasts['joint-minus-additive-log-ppl']
    additive=sum(contrasts[f'l{i}-shared256-native']['delta_nll'] for i in ('00','18','35'))
    assert abs(contrasts['l00-l18-l35-shared256-native']['delta_nll']-additive-interaction['delta_nll'])<1e-8
    return grid(['Замена','PPL','ΔPPL, %','95% по статьям, %','p Holm','Файл, ГБ','Проход, с'],rows)


def olala_adaptive_cpu(d,c):
    audit=json.loads((c/'olala-cpu-cal-a-audit.json').read_text())
    native=json.loads((d/'results/cpu-cal-native-audit.json').read_text())
    gpu=json.loads((d/'results/cal-a-summary.json').read_text())['contrasts']
    assert audit['split']=='cal' and not audit['test_used'] and audit['seed']==26
    assert audit['documents_sha256']==native['documents_sha256']
    assert audit['cpu_native_exact_across_cal_groups']
    assert (audit['documents'],audit['targets_per_condition'])==(24,3048)
    rows=[]
    def interval(x,bounds,n):
        assert bounds[0]<=x<=bounds[1] and bounds[0]<=0<=bounds[1]
        return f'{number(x,n)} [{number(bounds[0],n)} … {number(bounds[1],n)}]'
    for arm in ('replay','planned','native'):
        suffix='native' if arm=='native' else f'a-{arm}-26'
        pair=audit['contrasts']['a-adaptive-26-'+suffix]
        assert pair['gpu']['delta_nll']==gpu['adaptive-'+arm]['paired_seed_delta_nll']['26']
        shift=pair['cpu']['delta_nll']-pair['gpu']['delta_nll']
        assert abs(shift-pair['cpu_minus_gpu_effect'])<1e-12
        row=['Adaptive − '+arm.title()]
        for backend in ('cpu','gpu'):
            r=pair[backend]
            for x,y in zip([r['delta_nll'],*r['article_ci95_nll']],
                           [r['ppl_delta_pct'],*r['article_ci95_ppl_pct']],strict=True):
                assert abs(100*(exp(x)-1)-y)<1e-9
            row.append(interval(r['ppl_delta_pct'],r['article_ci95_ppl_pct'],3))
        rows.append(row+[interval(shift,pair['cpu_minus_gpu_article_ci95_nll'],6)])
    t=audit['timing']
    return (grid(['Пара','CPU ΔPPL, %','CUDA ΔPPL, %','CPU − CUDA по ΔNLL, нат/цель'],rows)
            +f"<p>Четыре варианта на CPU заняли {number(t['elapsed_seconds']/60,2)} мин, "
             f"из них выходная проекция заняла {number(t['head_seconds'],1)} с. "
             f"Пиковая RSS составила {number(t['peak_rss_kib']/1024,1)} МиБ. "
             "Источник — <code>c/olala-cpu-cal-a-audit.json</code>.</p>")


def olala_cal_a(d):
    data=json.loads((d/'results/cal-a-summary.json').read_text())
    rows=[]
    for k,r in data['contrasts'].items():
        assert r['documents']==24 and r['tokens']==3048
        values=r['paired_seed_delta_nll']
        rows.append([k,*[number(values[str(seed)],6) for seed in (26,27,28)],
                     number(r['delta_ppl_percent'],3),
                     ' … '.join(number(v,3) for v in r['ci95_ppl_percent'])])
    return grid(['Разность','ΔNLL 26','ΔNLL 27','ΔNLL 28','ΔPPL, %','95% по статьям, %'],rows)


def olala_dev(d):
    # Snapshot of historical local measurements from d/README.md, seed 2501.
    local=[
        ('L00',4,1213209,.001455,1213063,.001378),
        ('L00',16,4822019,.004006,4821657,.001257),
        ('L00',64,19285843,.008785,19284761,.000164),
        ('L00',256,77159537,.014124,77155255,.000160),
        ('L18',256,77159537,.021941,77155447,.031095),
        ('L35',256,77159537,.035232,77154999,.056690)]
    rows=[]
    for layer,count,shared,s,private,q in local:
        rows.append([layer,count,number(shared,0),number(s,6),number(private,0) if private else '—',
                     number(q,6) if q else '—'])
    packets=grid(['Слой','Эксперты','Общий, Б','NMSE','Личный, Б','NMSE'],rows)
    gpu=json.loads((d/'results/dev-summary.json').read_text())['runs']
    rows=[]
    for k,r in sorted(gpu.items()):
        assert r['status']=='complete' and r['tokens']==380
        rows.append([k,number(r['patch_file_bytes'],0),number(r['ppl'],6),number(r['elapsed_seconds'],3)])
    return packets,grid(['Вариант','Пакет, Б','PPL','Общее время, с'],rows)


def render(a,e,c,d):
    pilot=read(e/'metrics/b-v2pilot/full-25.jsonl',False)
    runs=[read(path) for path in sorted((B/'main').glob('*/*.jsonl'))]
    abc_finals=[r['curve'][-1] for r in runs if r['id']=='abc' and r['seed'] in (25,26,27)]
    assert len(abc_finals)==3 and all(x['step']==16000 and x['tokens']==131072000 for x in abc_finals)
    abc_scores=[x['cal'] for x in abc_finals]
    chosen=next((r for r in runs if r['id']=='abc' and r['seed']==25),pilot)
    stage='пилот' if chosen is pilot else 'основная серия'
    packets,gpu=olala_dev(d)
    consumers=json.loads((a/'abc25.json').read_text())
    assert consumers['log_sha']==chosen['log_sha'] and consumers['checkpoint_sha']==chosen['weights']
    panel=parity(e/'metrics/e-final-parity-25/parity.jsonl',chosen['weights'])
    test_block='<aside><b>Ограничение по byte LM.</b> После перерыва оператор E возобновил оценку CPU FP32 с 28 сохранёнными результатами. На 06:15 UTC 24 декабря в квитанции E были готовы 36 из 41. Полного пакета в этой версии нет. Все сравнения качества byte LM ниже относятся к калибровке. Порядок продолжения и сверки приведён в JOINT/GIT-CPU-HANDOFF.md.</aside>'
    test_receipt=B/'test-receipt.json'
    if test_receipt.exists():
        from .heldout import publication
        test_block,_=publication(e,c,json.loads(test_receipt.read_bytes()),grid)
    css=(B/'style.css').read_text()
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Mosaic XXVI · Общий банк языковой модели</title><style>{css}</style>
<header><div><small>NEURAL MOSAIC &nbsp; / &nbsp; XXVI &nbsp; · &nbsp; {'ОТЧЁТ' if test_receipt.exists() else 'ПРОМЕЖУТОЧНЫЙ ОТЧЁТ'}</small>
<h1>Один банк,<br>два маршрута</h1>
<p>Можно ли один раз вычислить общие признаки, вложить их друг в друга и разделить только те связи, за которые спорят потребители?</p>
<nav>{'<a href="#test">Тест</a>' if test_receipt.exists() else ''}<a href="#model">Устройство</a><a href="#edits">Специализация</a><a href="#series">Обучение</a><a href="#execution">Исполнение</a><a href="#olala">Olala</a><a href="#sources">Источники</a></nav></div></header>
<main>
{test_block}
<p>На пяти стартах калибровочная разность ABC − Tree равна −0,000169 нат/байт. Оба интервала включают ноль. В отдельном тесте Olala расчётный размер файла уменьшился на 4,967%, но верхняя граница интервала изменения PPL превысила допуск +0,5%.</p>
<aside>На трёх стартах ABC (25–27) средняя итоговая NLL на 64 статьях cal составила <b>{number(mean(abc_scores),6)}</b> нат/байт. Лучший из пяти контролей, Tree, получил 0,970011. Разность ABC − Tree составила +0,001112 нат/байт. Интервал по стартам включает ноль. Выборочное стандартное отклонение NLL самой ABC между стартами равно {number(stdev(abc_scores),6)}. Каждый запуск прошёл 16 000 обновлений на RTX 5070 Ti. Суммарное время обучения ABC составило {number(sum(x['seconds'] for x in abc_finals)/60,2)} мин. Независимая загрузка проверена на старте 25. Проверено 27 основных запусков. Число дополнительных запусков ABC без адаптеров — {len(runs)-27}.</aside>
<section id="model"><small>B + C &nbsp; / &nbsp; УСТРОЙСТВО</small><h2>Где используется общий результат</h2>
<p>Один токен — один байт UTF-8. Десять причинных блоков работают в координате 512 с окном 256. Ниже показан FFN одного блока ABC после нормализации. Внимание и остаточная связь вокруг FFN опущены.</p>
<figure>{architecture()}<figcaption>Зелёные узлы образуют общие активации. Две ветви маршрутизатора назначают им коэффициенты. Четыре личные группы получают веса удвоенного маршрута, из них две имеют нулевой вклад.</figcaption></figure>
<p>Первый результат h₁ участвует и в группе 8, и во входе h₂. Второй дополняет группу 9. У матрицы T размером 160 × 160 первые 64 строки общие для всех слоёв, следующие 48 для соседней пары, последние 48 личные. На входе и выходе стоят остаточные адаптеры ранга 8. Матрицу применяем заново для каждого нового входа.</p>
<details><summary>Как глубина и связь меняют малую ABC</summary>
<p>Во всех девяти условиях один и тот же узел T применяется к разным входам. Для входа u базовая ветвь равна SiLU(T(u)). Остаточный вариант добавляет u, гейт умножает ветвь на σ(u). Глубины различаются числом применений и числом обновлённых групп. Число весов одинаково.</p>
<p>Проверка на CPU, два слоя шириной 64, контекст 64, по 192 обновления на 512 байтах. Сравнение на первых двух старых статьях cal. Δ без Tree — рост NLL после отключения всех вложений при тех же весах. Время суммировано по трём стартам и включает калибровочные оценки.</p>
{tree_grid()}
<p>На глубине 2 остаточная связь дала меньшую NLL, чем сумма, на всех трёх стартах. На глубине 4 результат нестабилен, особенно на старте 28. Отключение Tree при остаточной связи сильнее меняет выход, поскольку оно также удаляет прямые пути входов. Итоги двух статей описательные. Основная ABC шириной 512 зафиксирована с глубиной 2 и суммой до сравнения малых моделей.</p></details>
<h3>Сколько стоит один байт</h3>{cost()}
<p>AB сочетает Tree и специализацию внутри слоя. AB aligned добавляет адаптеры. ABC связывает строки между слоями. ABC unaligned оставляет общие строки без адаптеров. В плотном контроле Dense ширина 2 624, в MoE четыре независимых группы по 656. У Wide их ширина 896.</p>
<p>В таблице учтены все параметры, включая резерв. Активность дана как верхняя граница на байт. Матричные FLOP включают треугольное внимание и полные плотные проекции. Последний столбец предполагает пропуск невыбранных экспертов. Поэлементные операции и обратный проход исключены.</p></section>
<section id="edits"><small>A &nbsp; / &nbsp; СПЕЦИАЛИЗАЦИЯ</small><h2>Какие связи разделились</h2>
<p>После Tree группа делится пополам. Обе половины начинают с коэффициентом R. Открытая связь даёт им R + Δ и R − Δ. Сигнал конфликта возникает, когда разность градиентов половин для данного рецепта противоположна суммарной разности для остальных. За один пересмотр открывается до трёх новых связей на слой при полном предыдущем наборе.</p>
<figure>{evolution(chosen)}<figcaption>ABC, {stage}, seed 25, слой 0. Строки R0–R3 — рецепты, столбцы — группы. <b class="new">Оранжевый</b> отмечает новые связи, <b>зелёный</b> — открытые ранее. Подпись под каждой матрицей суммирует десять слоёв.</figcaption></figure>
<p>В каждом слое зарезервировано 48 поправок, активируется до 12. Маски и оценки занимают ещё 2 400 байт на сеть. Полный журнал хранит оценки всех 48 кандидатов при каждом выборе.</p>
<p>У ABC25 после 16 000 шагов на {number(consumers['cal_bytes'],0)} байтах cal потребители всех {consumers['selected']} открытых связей получили хотя бы один маршрут. На группы 8 и 9 с узлами Tree пришлось {consumers['tree_selected']} связей. По журналу маршрутов на один байт приходилось в среднем {number(consumers['active_contrasts_per_byte'],2)} активных поправок. Счётчик маршрутов сам по себе не измеряет величину вклада.</p>
<details><summary>Реальные ID потребителей ABC25</summary>
<p>Из 40 пар «слой, рецепт» поправки есть у {consumers['distinct_consumers']}. В таблице приведены группы для каждой такой пары. Числа маршрутов взяты из журнала тренера. Независимый загрузчик подтвердил маски 120 из 120. В первом аудите разность счётчиков достигала 57 из 262 144 байтов. В повторном при согласованной арифметике все суммарные счётчики совпали. Каждая группа строки получает одно и то же число маршрутов. Доля равна числу байтов с выбранным рецептом, делённому на число всех байтов cal. Рецепты выбираются попарно.</p>
{route_table(consumers,chosen)}</details>
<h3>Использование специализации по журналам обучения</h3>
<p>Потребитель — пара из слоя и рецепта с открытой поправкой. Число связей учитывает только потребителей с ненулевым числом назначений на финальной cal. Среднее на байт суммирует поправки двух выбранных рецептов по десяти слоям. Последний столбец показывает, сколько открытых связей входит в число 12 наиболее высоко оценённых в своём слое на шаге 10 666, когда закончился отбор. Это проверка журнала до перезагрузки.</p>
{specialization_usage(a)}
<p>В a/consumers.csv перечислены все 166 сочетаний старта, слоя и потребителя ABC на стартах 25–29. Группы и счётчики обращений проверены по журналам при сборке отчёта.</p>
<p>Столбец «На Tree» учитывает поправки в группах 8 и 9, куда поступают выходы узлов. У ABC на стартах 25, 26 и 27 таких связей соответственно 18, 21 и 26 из 120. На старте 27 по четырём волнам открылись 15, 3, 8 и 0 связей Tree. На каждом старте все 120 выбранных связей получили обращения на cal. Эти частоты не измеряют вклад в качество. На старте 25 у ABC с суммированием было 18 связей Tree, с остаточной связью — 47. В последнем рейтинге удержались соответственно 72 и 83 связи. Смена связи между уровнями сопровождалась изменением выбора групп.</p>
<details><summary>Все 120 связей после загрузки весов · первый аудит</summary>
<p>Во всех случаях сохранённый ID совпадает с журналом открытия, поправка ненулевая, а рецепт востребован. Номер ID в слое равен 12 × номер рецепта + номер группы. В этой проверке загрузчик C обрабатывал по 16 окон, тренер — по 32. Оба использовали BF16. Разность суммарных счётчиков не показывает число отдельных байтов, на которых сменился маршрут.</p>
{restored(a/'abc25-reload.json',consumers,chosen)}</details>
<details><summary>Малая LM на CPU · проверка политики отдельно</summary>
<p>Два слоя ширины 64, 192 обновления. Таблица показывает NLL на старых документах разработки. Δ измеряет эффект отключения после обучения.</p>{small(a/'tiny.json')}
<p>Средняя разница между траекториями обучения больше прямого эффекта выключения выученных поправок. Чтобы использовать выбранную маску с начала, потребовалось предварительно обучить адаптивную модель. Размер эффекта на десяти слоях проверяется отдельно.</p></details></section>
<section id="audit"><small>C &nbsp; / &nbsp; НЕЗАВИСИМАЯ ЗАГРУЗКА</small><h2>Что изменилось после отключения ветвей</h2>
{big_audit(c/'abc25-production-audit.json',chosen)}
<details><summary>Проверка на малой модели P4</summary>
<p>Шесть шагов на CPU, два слоя шириной 128. На первой статье расхождение NLL с тренером составило 4,77 × 10⁻⁷.</p>
{audit(c/'p4-audit.json')}</details></section>
<section id="probe"><small>ABC25 &nbsp; / &nbsp; ДИАГНОСТИКА</small><h2>Как взаимодействуют Tree и специализация</h2>
{probe_table(chosen)}
<h3>Что изменилось после обучения с остаточной связью</h3>
<p>Вторичное сравнение на 64 статьях cal в BF16. Изменили только связь между уровнями. После поиска по 27 малым запускам обучение трёх моделей residual заняло 3 730,66 с. Продолжение серии утвердили после просмотра cal25. Основной моделью остаётся ABC с суммой.</p>
<p>На стартах 25 и 26 NLL снизилась, но на старте 27 выросла сильнее. В среднем residual − sum составила +0,000521 нат/байт (+0,052% PPL). Оба 95% интервала включают ноль, по статьям от −0,000772 до +0,001783 и по стартам от −0,006801 до +0,007844. Прогноз снижения NLL на трёх парах не подтвердился. Сравнение включено в план вторичного семейства с поправкой Холма на независимом тесте.</p>
{residual_probe(e)}
<p>На старте 25 подтвердились прогнозы роста потерь при снятии Tree, второго уровня и A. Косинус между уровнями был отрицательным в восьми слоях у суммы и ни в одном у residual. Снятие Tree удаляет и прямые пути, поэтому рост эффекта нельзя целиком приписать нелинейности.</p>
<p>Прогноз ослабления конфликта A с Tree на старте 25 не подтвердился. Взаимодействие ΔA − ΔA₀ стало более отрицательным, с −0,00002781 до −0,00003988. На стартах 26 и 27 у residual взаимодействие меняет знак. При этом во всех трёх моделях residual снятие второго уровня повышает NLL, а отрицательных косинусов между уровнями нет. Межслойный конфликт по порогу пяти слоёв обнаружен на стартах 26 и 27. Эти наблюдения не устанавливают причину разницы качества.</p></section>
<section id="series"><small>WIKITEXT-103 &nbsp; / &nbsp; ОСНОВНАЯ СЕРИЯ</small><h2>Равные 131 072 000 байт</h2>
<p>По 16 000 обновлений на 8 192 байтах. Контроль выбирается среди Dense, MoE, Mid, Tree, Spec по минимальной средней NLL на 64 статьях cal и стартах 25, 26, 27. Здесь и далее NLL выражена в натах на байт. Меньше — лучше.</p><p>Для ABC и Tree утверждены оба дополнительных старта 28 и 29 независимо от знака эффекта (b/EXTENSION.md).</p>{extension_cal(e,c)}{training(runs,c)}{contrasts(runs)}
<details><summary>Проверка оценщика перед тестом</summary>
<p>Контроль выбран по калибровке GPU BF16. Для независимого теста CPU FP32 зафиксирована 41 модель. В c/main-freeze.json сверены SHA-256 всех журналов и весов с ведомостями B и E. Четыре сравнения по времени и FLOP используют уже учтённые веса полных запусков.</p>
<p>В новой версии оценщика C до вычисления прогнозов проверяется соответствие шага чекпойнта заданному горизонту. На синтетических данных C проверил все пять вариантов победителя и отказ при неверном шаге, расписании LR или подмене опорной модели. Для 27 центральных запусков и прямых сравнений при выборе Dense требуется 29 уникальных оценок, при другом победителе — 31. Расширение и вторичные серии учитываются отдельно. {cpu_replay(e,chosen)}</p></details>
<h3>Что даёт обучение с Tree</h3>
<p>На старте 25 Tree уступила Mid на 0,003686 нат/байт. Обучение заняло 1 113,77 с против 1 061,23 с. При фиксированном бюджете часть ширины групп ушла на узлы Tree. В уже обученной ABC25 отключение Tree повышает NLL, но это свойство конкретных весов само по себе не доказывает преимущество при обучении с нуля.</p>
<p>На стартах 26 и 27 Tree опередила Mid на 0,007566 и 0,008165 нат/байт. На 47 из 64 статей знак разности менялся между стартами. Средняя разность Tree − Mid по трём парам равна −0,004015. Парный 95% интервал по статьям составляет от −0,005089 до −0,002921, а по стартам от −0,020601 до +0,012571.</p>
<p>ABC уступила Tree на стартах 25 и 26 на 0,000413 и 0,003165 нат/байт. На старте 27 ABC опередила Tree на 0,000244 нат/байт, показав меньшую NLL на 32 из 64 статей. Средняя разность ABC − Tree составила +0,001112. Нижняя граница 95% интервала по статьям лишь немного выше нуля (+0,000043), а интервал по стартам от −0,003382 до +0,005605 включает ноль. Обучение ABC на том же объёме текста заняло на 6–9% больше времени. В этой паре одновременно меняются специализация и межслойный банк, поэтому выделить эффект каждого компонента нельзя.</p>
<p>Разность Spec − Mid составила +0,000543, +0,003304 и −0,001072 нат/байт на стартах 25–27. Spec опередила Mid на 23, 22 и 37 статьях из 64 соответственно. На старте 27 парный 95% интервал по статьям от −0,002736 до +0,000582 включает ноль.</p>
<p>Разность ABC − Spec составила +0,003556, −0,007705 и −0,007337 нат/байт, в среднем −0,003828. На старте 27 ABC опередила Spec на 55 из 64 статей.</p>
<h3>Когда расходятся траектории обучения</h3>
<p>Первая поправка открывается на шаге 2 666. Уже до него режим специализации разбивает 12 групп на 24 половины. При закрытых масках обе половины получают математически одинаковый коэффициент. Порядок вычислений и накопления градиентов может различаться.</p>
{early_specialization(runs)}
<p>На старте 26 разность Spec − Mid положительна на всех 17 срезах, включая три до открытия поправок. На шаге 5 она равна +0,0000138 нат/байт, на шагах 1 000 и 2 000 составляет +0,004677 и +0,002054. На шаге 2 000 у Spec25 NLL на 0,003998 ниже, чем у Mid25. На шаге 3 000 знак меняется. На старте 27 разность Spec − Mid на шагах 5, 1 000 и 2 000 равна −0,0000067, +0,001280 и +0,003239 нат/байт. По этим точкам нельзя приписать изменение знака открытию поправок. Контраст включает и разбиение групп с начала обучения, и последующую специализацию. Это ограничение относится также к оценке взаимодействия с Tree.</p>
<details><summary>Проверка контроля с нулевыми поправками</summary>
<p>В контроле Spec сохраняются 24 половины групп, расчёт рейтингов и обновление масок. После первого выбора обработчик обнуляет градиент поправок до ограничения нормы всего градиента. Диагностика проводится только на cal и исключена из выбора контроля.</p>
<p>На CPU при старте 25 начальные тензоры Spec и контроля совпали по содержимому для ширины 512 и десяти слоёв. В отдельном опыте ширины 64 с двумя слоями за 48 шагов контроль точно воспроизвёл ручное обнуление градиента. Проверены восемь решений об открытии связей и восстановление модели с AdamW на шаге 20. Обычная модель совпадала с контролем по шаг 8 включительно и разошлась с ним на шаге 9.</p>
<p>На GPU исходные тензоры совпали, но уже на шаге 5 NLL различалась на всех 64 статьях. На шаге 2 666 различались все 480 оценок связей. Ни в одном слое не совпали все три выбранные связи. Совпали 10 из 30 связей, к концу выбора — 63 из 120. В контрольной модели все поправки остались нулевыми. Финальная NLL контроля равна 0,970629. Обычная Spec выиграла на 31 из 64 статей. Преимущество обычной Spec в 0,000589 нат/байт нельзя приписать одним поправкам, поскольку траектории разошлись до их активации.</p>
{closed_control()}
<p>Последняя таблица показывает число различающихся тензоров градиентов из 114. При повторе обратного прохода на одном графе градиенты вычислялись без накопления. При новых прямых проходах Spec и контроля логиты и упорядоченные top-2 совпали. В двух процессах сверены вход, начальные веса, конфигурация и состояния генераторов случайных чисел.</p>
<p>При изолированной проверке последнего слоя выборка по повторяющимся индексам дала точные градиенты. В обратном проходе CUDA Efficient SDPA менялись 13–24 из 12 582 912 значений с максимумом 1,1642 × 10⁻¹⁰. В детерминированном режиме все проверки дали точное совпадение. Этот опыт воспроизводит источник вариации градиентов. Его вклад в расхождение двух полных обучений остаётся неизвестным.</p></details>
<h3>Разности по статьям</h3>
{factorial_cal(runs)}
<h3>Взаимодействие Tree × A до открытия поправок и в конце обучения</h3>
<p>В каждом столбце показан один и тот же контраст (AB − Tree) − (Spec − Mid) по 64 статьям cal в натах на байт. Все четыре модели обучены без межслойного банка.</p>
{interaction_checkpoints(runs)}
<p>На старте 25 AB с обеими ветвями достигла NLL 0,969319. Добавление специализации к Tree дало −0,003865 нат/байт, к Mid дало +0,000543. Разность этих эффектов равна −0,004408. В 42 из 64 статей знак отрицательный. На старте 26 итоговый контраст сменил знак. AB − Tree составил +0,004914, а Spec − Mid +0,003304 нат/байт. Средняя разность равна +0,001610. На 28 из 64 статей она отрицательна.</p>
<p>На старте 27 AB − Tree составил −0,000037, а Spec − Mid −0,001072 нат/байт. Финальный контраст равен +0,001035. Среднее трёх финальных контрастов равно −0,000588 нат/байт. Парный 95% интервал по статьям после усреднения трёх стартов простирается от −0,002061 до +0,000944. Знаки между стартами различались уже на шаге 1 000, до открытия поправок.</p>
<p>На старте 25 ещё до первой активации AB − Tree меняет знак между шагами 1 000 и 2 000. Затем у AB ниже NLL во всех 14 измерениях от шага 3 000 до 16 000. Измерения одной траектории зависимы. По ним нельзя отделить влияние поправок от расхождения при разбиении групп.</p>
<p>Строки ABC сравнивают полную модель с частными контролями. Остальные строки показывают факторные сравнения без межслойного банка. По протоколу JOINT (Python Random, старт 26026) в каждом из 10 000 повторов выбирались с возвращением 64 статьи, одинаковые для всех участников контраста. Интервалы описывают разброс по статьям без поправки на отбор. Для взаимодействия отрицательный знак означает, что добавление специализации снизило NLL сильнее или повысило её слабее при наличии Tree.</p>
<h3>Отдельное сравнение с Wide</h3>
<p>У Wide четыре независимых эксперта шириной 896 и 47 490 048 параметров, на 26,6% больше, чем у ABC. Поэтому Wide исключена из выбора основного контроля. При равном объёме текста обучение ABC заняло в 1,43, 1,41 и 1,40 раза больше времени на стартах 25–27 соответственно.</p>
<p>На старте 25 Wide опережала ABC по NLL со шага 9 000. На старте 26 со шага 5 000 впереди была ABC. На старте 27 финальная NLL у ABC составила 0,969396 против 0,983126 у Wide. В финале у ABC ниже NLL на 9, 55 и 59 статьях из 64 соответственно. На 55 статьях знак разности менялся между стартами.</p>
<p>Средняя разность ABC − Wide равна −0,005427 нат/байт. Парный 95% интервал по статьям от −0,006568 до −0,004254 целиком ниже нуля. Разброс между стартами велик, стандартное отклонение равно 0,010583. Интервал по стартам от −0,031719 до +0,020865 допускает преимущество каждой модели.</p>
{factorial_cal(runs,wide=True)}
<h3>Межслойный банк и адаптеры</h3>
<p>На старте 25 переход от AB к ABC повысил NLL на 0,004278 нат/байт. На старте 26 NLL снизилась на 0,001748 нат/байт, интервал по статьям включает ноль. На старте 27 NLL снизилась на 0,000206 нат/байт. При этом изменились и распределение весов между слоями, и адаптеры U/V. В таблице приведены парные оценки по доступным запускам на cal.</p>
{factorial_cal(runs,bank=True)}
<p>При одинаковых адаптерах U/V модель ABC с общими строками опередила AB aligned с независимыми строками на каждом старте. Разности NLL составили −0,002540, −0,002328 и −0,001437 нат/байт. У ABC ниже NLL на 42, 43 и 34 статьях из 64 соответственно. На 18 статьях преимущество сохранилось на всех трёх стартах.</p>
<p>Средняя разность ABC − AB aligned равна −0,002102. Парный 95% интервал по статьям составляет от −0,003249 до −0,000950, по стартам от −0,003556 до −0,000647. Это дополнительное сравнение на cal без поправки на множественность.</p>
<p>При независимых строках добавление адаптеров повысило NLL на +0,006818, +0,000580 и +0,001230 нат/байт. Средняя разность AB aligned − AB равна +0,002876. Интервал по статьям от +0,001824 до +0,003900 лежит выше нуля. Интервал по стартам от −0,005643 до +0,011395 включает ноль.</p>
<p>Сумма двух средних разностей даёт ABC − AB после округления +0,000774 нат/байт. Оба интервала включают ноль, от −0,000352 до +0,001893 по статьям и от −0,007003 до +0,008551 по стартам.</p>
<p>При общих строках конфигурации ABC и ABC unaligned различаются только режимом переноса (shared_aligned и shared). Каждая модель обучалась с нуля. Разность ABC − ABC unaligned составила +0,000271, −0,002399 и −0,002115 нат/байт на стартах 25–27. У ABC ниже NLL на 34, 40 и 40 статьях из 64 соответственно. На 41 статье знак разности менялся между стартами.</p>
<p>Средняя разность составила −0,001414 нат/байт (−0,141% PPL). Парный 95% интервал по статьям от −0,002424 до −0,000398 целиком ниже нуля. Стандартное отклонение между стартами равно 0,001466. Интервал по стартам от −0,005057 до +0,002229 включает ноль. Это описательный результат на cal.</p>
<h3>Насколько результат зависит от старта</h3>
<p>Для каждого контроля с двумя и более парами сначала усредняем разности NLL на каждой статье по общим стартам. Затем 10 000 раз выбираем с возвращением 64 статьи. Интервал по статьям условен на этих стартах. Отдельно указаны выборочное стандартное отклонение парных разностей между стартами и число статей, где разность принимала оба знака. Для трёх пар приведён также 95% интервал Стьюдента по стартам с двумя степенями свободы и коэффициентом 4,303 по протоколу JOINT. Он предполагает независимость стартов и нормальность парных разностей. На трёх парах проверить нормальность трудно. Сравнения на cal описательные, без поправки на отбор.</p>
{paired_cal_spread()}
<p>На старте 25 ABC уступила Mid на 0,004099 нат/байт, а на стартах 26 и 27 опередила её на 0,004401 и 0,008409. У ABC ниже NLL на 21, 47 и 57 статьях из 64 соответственно. На 49 статьях знак разности менялся между стартами. Средняя разность ABC − Mid составила −0,002903 нат/байт. Интервал по статьям целиком ниже нуля, а 95% интервал по стартам от −0,018771 до +0,012964 включает ноль. При равном объёме текста обучение ABC заняло на 10–14% больше времени.</p>
{scale_cal(e)}
<p>При масштабе 32 млн у ABC на 0,58% меньше параметров, чем у Dense. На одинаковом объёме текста ABC получила меньшую NLL на 44 из 64 статей. Средняя разность ABC − Dense составила −0,004052 нат/байт. Обучение ABC заняло 1 049,48 с против 572,15 с у Dense, то есть в 1,83 раза больше времени. Это один старт. Интервал по статьям не оценивает разброс между инициализациями.</p>
<p>При масштабе 48 млн у ABC на 0,74% меньше параметров, чем у Dense. NLL составила 0,964558 против 0,973541. Средняя разность ABC − Dense равна −0,008984 нат/байт, парный интервал по статьям от −0,011219 до −0,006873. ABC опередила Dense на 58 из 64 статей. Обучение ABC заняло 1 489,32 с против 756,07 с у Dense, в 1,97 раза дольше. По одному старту на размер нельзя установить, растёт ли преимущество ABC с масштабом.</p>
<h3>Сравнение с Dense при равном тексте на основном размере</h3>
<p>На стартах 25, 26 и 27 у ABC ниже NLL на 43, 55 и 55 статьях из 64 соответственно. Средняя разность ABC − Dense составила −0,006333 нат/байт. Интервал по статьям целиком ниже нуля, а интервал по стартам от −0,013544 до +0,000878 включает ноль. Обучение ABC заняло в 2,00, 1,96 и 1,96 раза больше времени соответственно. На старте 25 при равном тексте разность ABC − Dense равна −0,003295.</p>
{direct_cal(e)}
<p>При близком времени обучения выбранный контроль Tree опередил ABC на 57 из 64 статей. За 1 088,44 с ABC прошла 14 670 шагов и получила NLL 0,982800. За 1 113,77 с Tree прошла 16 000 шагов и получила 0,973184. У ABC время обучения на 2,27% меньше, а объём текста меньше на 8,31%. На этом старте разность ABC − Tree составила +0,009617 нат/байт при близком времени и +0,000413 при равном тексте.</p>
<p>При близком числе активных матричных FLOP разность ABC − Tree составила +0,000334 нат/байт. ABC опередила Tree на 37 из 64 статей, однако на остальных статьях суммарный проигрыш перевесил выигрыш. Парный 95% интервал от −0,001987 до +0,002700 включает ноль. При отклонении по операциям −0,000417% обучение ABC заняло 1 187,13 с против 1 113,77 с у Tree.</p>
<p>При близком времени обучения на старте 25 знак разности с Dense сменился. ABC прошла 7 993 шага на 65 478 656 байтах за 595,84 с. Dense прошла 16 000 шагов на 131 072 000 байтах за 606,83 с. ABC затратила на 1,81% меньше времени. Её NLL составила 1,061805 против 0,976892 у Dense. Dense опередила ABC на всех 64 статьях, в среднем на 0,084913 нат/байт. Для оценки разброса между стартами одной пары недостаточно.</p>
<p>При близком числе активных матричных FLOP на том же старте ABC опередила Dense на 62 из 64 статей. За 16 000 шагов ABC получила NLL 0,973597, за 14 708 шагов Dense получила 0,990640. Расчётный расход ABC оказался на 0,000403% ниже. Фактическое время обучения ABC было в 2,18 раза больше, 1 214,73 с против 556,65 с. Поэтому преимущество по качеству при таком подсчёте операций не переносится на сравнение по времени.</p>
{budget_case(runs,'Dense')}{budget_case(runs,'Tree')}{budget_case(runs,'Mid')}
<h3>Как менялась разность NLL между ABC и независимой MoE</h3>
<p>Отрицательная разность ABC − MoE означает преимущество ABC на cal. Последние два столбца показывают крайние доли маршрутов в своих слоях среди 40 экспертов на последнем шаге.</p>
{moe_trajectory(runs)}
<p>На стартах 26 и 27 NLL у ABC ниже на каждом измерении с шага 4 000, на старте 25 — с шага 7 000. В финале ABC опередила MoE на 41, 63 и 63 статьях из 64 соответственно для стартов 25, 26 и 27. Обучение ABC на том же объёме текста заняло в 1,66, 1,62 и 1,62 раза больше времени.</p>
<p>Средняя разность ABC − MoE равна −0,014529 нат/байт. Интервал по статьям целиком ниже нуля. Разрыв между моделями менялся от 0,002281 до 0,024247 нат/байт, и 95% интервал по стартам от −0,042352 до +0,013295 включает ноль. На всех трёх стартах каждый эксперт MoE получил обращения на финальной оценке. Счётчики маршрутов не объясняют причину изменения качества.</p>
<details><summary>Сопоставление ресурсов с независимой MoE</summary>
<p>Маршрутизатор выбирает два из четырёх экспертов. Поэтому из 37,66 млн параметров MoE для одного байта активны около 24,09 млн. Плотная реализация обеих проекций всё равно вычисляет все четыре группы. У ABC активны до 33,94 млн весов.</p>
{budget_case(runs,'MoE')}</details>
<details><summary>Отдельный GPU-пилот · 40 шагов</summary><p>Четыре статьи cal и отдельное короткое расписание. В выбор контроля не входит.</p>{curves([pilot])}</details></section>
<section id="execution"><small>E &nbsp; / &nbsp; ИСПОЛНЕНИЕ</small><h2>Одна активация для двух рецептов</h2>
<p>После 16 000 обновлений ABC25 сравниваем два способа выполнения на одних весах и входах. В первом случае два коэффициента складываются до умножения на признаки. Во втором общие признаки вычисляются заново для второго маршрута. Личные признаки в обоих случаях вычисляются один раз.</p>{panel}
<p>Вызовы узлов Tree указаны как прямой / обратный проход по всей сети. Для логитов и градиентов приведены максимальные абсолютные отклонения, для логитов также относительная норма L₂. Потери включают балансировку. Сравнены градиенты всех 170 тензоров.</p>
<p>В FP32 максимальная разность логитов не превысила 6,68 × 10⁻⁶. В BF16 максимум достиг 1,5, а относительная норма разности — 1,47%. Поэтому строгий численный паритет в BF16 не установлен. Проверка числа вычислений пройдена в обоих форматах. Снижение числа вызовов само по себе не измеряет задержку.</p>
<h3>Сколько матричных операций удалось убрать</h3>
<p>На входах 1 × 32 и 8 × 64 в FP32 и BF16 счётчики одинаковы. Стрелки обозначают прямой и обратный проходы. На каждом слое одна широкая проекция включает все 1 920 общих строк. В режиме повтора эти строки вычисляются ещё раз.</p>
{gemm_trace(e,chosen)}
<p>По размерам матриц число операций в явных GEMM сократилось на 21,65%. В каждом направлении остались десять вызовов внимания SDPA, внутренние операции которых трасса не раскрывает. В расчёте при контексте 256 на причинное внимание приходится ещё 2 631 680 FLOP на байт прямого прохода. Вместе с явными GEMM это 78 219 264 FLOP на байт у ABC с повторным использованием.</p>
<details><summary>Те же проверки на пилотных весах после 40 обновлений</summary>{parity(e/'metrics/e-parity/parity.jsonl',pilot['weights'])}</details><p>Пилот и финальная проверка относятся к разным состояниям одной модели.</p>
<h3>Почему изменился top-2</h3>
<p>Во втором опыте E разделил повтор проекции и порядок сложения. Исходная реализация использует B × (c₀ + c₁), повтор — B₀ × c₀ + B₁ × c₁. При одинаковом порядке однократное исполнение подставляет B в оба слагаемых. В строке «Изменён только порядок» оба варианта вычисляют банк один раз.</p>
{route_differences(e/'metrics/e-route-parity-25/routing.jsonl',chosen['weights'])}
<p>В каждом сравнении 18 230 пар «позиция, слой». Столбец «Состав» считает изменения множества двух экспертов, «Порядок» — любые различия упорядоченной пары, включая смену состава. На четырёх префиксах cal в исходном BF16 изменился состав 9 из 10 240 пар и порядок 10 из 10 240.</p>
<p>При одинаковом порядке смешивания в BF16 совпали все логиты и маршруты на проверенных входах, независимо от ширины повторной проекции. В FP32 при повторе общих строк осталось отклонение логитов до 6,20 × 10⁻⁶ без смены маршрутов. Градиенты сохранили расхождения в обоих форматах. Диагностическое изменение применялось отдельно от зафиксированного кода обучения.</p>
<h3>Задержка при одинаковой арифметике</h3>
<p>Одни веса ABC25, BF16, вход из 255 байтов, затем обработка следующего байта с сохранёнными ключами и значениями внимания. В таблице приведены миллисекунды и пик выделенной памяти по счётчику PyTorch. Eager — обычное исполнение, graph — воспроизведение графа CUDA.</p>
{inference(e,chosen['weights'])}
<p>В этом контроле для обоих размеров пакета совпали логиты однократного и повторного вычисления на обоих этапах. Отдельная проверка обработки байта с KV и пересчёта всей последовательности дала максимальную разность 0,03125. Для CUDA Graph однократное исполнение сократило медианную задержку на 22–28% внутри ABC.</p>
<details><summary>Изолированные измерения узлов Tree и маршрутизации</summary>
<p>Медианное время в миллисекундах. Узлы профилировались отдельно, складывать строки для оценки сквозной задержки нельзя.</p>
{node_cost(e,chosen['weights'])}</details>
<h3>Сколько заняли прямой и обратный проходы</h3>
<p>Полная ABC25, контекст 256, 20 замеров в миллисекундах для каждого режима. Eager запускает обычные операции, graph воспроизводит захваченный граф CUDA. Шаг оптимизатора не входит в этот замер. Здесь используется исходное смешивание из обучающего кода.</p>
{backward(e/'metrics/e-backward-r3-25/train-profile.jsonl',chosen['weights'])}
<p>В BF16 при захвате графа повторное использование сократило медианную задержку примерно на 27–28%. Для пакета 8 при сравнении графа с обычным исполнением максимальное расхождение градиентов достигло 0,000488. Это сравнение двух вычислений внутри ABC.</p>
<h3>Скорость вывода ABC, Dense, MoE и Wide</h3>
<p>На RTX 5070 Ti при BF16 с графом CUDA минимальная задержка у Dense во всех четырёх сравнениях. У ABC обработка контекста из 255 байтов занимает в 2,29 раза больше времени при пакете 1 и в 1,67 раза при пакете 8. Для следующего байта с KV эти отношения равны 2,17 и 2,32. У ABC на 21,0% меньше параметров, чем у Wide, но во всех четырёх случаях Wide быстрее ABC.</p>
<p>На каждый режим приходится 30 измерений на префиксах cal. Столбцы p50 и p95 показывают 15-е и 29-е значения в порядке возрастания. ABC повторно использует общий результат. Вариант masked вычисляет всех экспертов и маскирует выходы, sparse вычисляет выбранных экспертов. Для sparse с графом замера обработки контекста нет.</p>
<p>При генерации с графом CUDA в BF16 переход Wide на sparse снижает p50 с 1,051 до 0,778 мс для пакета 1 и повышает с 1,067 до 1,118 мс для пакета 8. У MoE для пакета 1 задержка снижается с 0,981 до 0,766 мс. При переходе на sparse разность NLL на префиксах BF16 составила для Wide 0 и +0,000432, для MoE −0,000126 и −0,000145 нат/байт соответственно на пакетах 1 и 8. Это локальная проверка численного совпадения.</p>
{external(e,runs)}
<h3>Скорость вывода ABC и выбранного контроля Tree</h3>
<p>В отдельном парном замере на старте 25 Tree быстрее ABC во всех четырёх режимах BF16 CUDA Graph с повторным использованием. Для контекста из 255 байтов медиана ABC выше на 17,5% и 11,5% при пакетах 1 и 8, для следующего байта с KV — на 24,7% и 25,4% соответственно. Сравнение включает различия в специализации и межслойном банке.</p>
<p>В таблицах показаны 30 повторов на режим из e/metrics/e-native-cal-tree-25-bound. Пометка «повтор» означает повторное вычисление общих признаков. Отношения рассчитаны к Tree с однократным вычислением в том же замере.</p>
{external(e,runs,tree=True)}</section>
<section id="olala"><small>D &nbsp; / &nbsp; КВАНТОВАНИЕ OLALA</small><h2>Специализация и квантование Olala</h2>
<h3>Замена четырёх экспертов L00 в полной сети</h3>
<p>В опыте A из 228 общих нейронов поэтапно выделяются 24 личные копии. Adaptive выбирает нейроны по конфликту, planned идёт по порядку, replay использует маску, полученную в отдельном адаптивном обучении, с первого шага. Native — исходная Olala. Для replay потребовались ещё 192 шага поиска.</p>
<p>На старых документах после 192 шагов локальная NMSE смеси составляла 0,005481 у adaptive и 0,003672 у replay. Для сквозного сравнения D использовал 36 слоёв, 24 новые статьи cal и 3 048 предсказаний на вариант. Исходная PPL равна 13,69449.</p>
{olala_cal_a(d)}
<p>Сквозной результат не подтверждает преимущество одной политики. Интервал каждой разности включает ноль. В паре adaptive и replay меняется и знак между инициализациями. Эти сравнения относятся к калибровке.</p>
<h3>Adaptive на CPU и CUDA при seed 26</h3>
<p>На тех же 24 статьях cal Adaptive показал меньшую PPL, чем Replay, на обеих платформах. В сравнении с Planned знак изменился. Все парные 95% интервалы по статьям включают ноль, в том числе для разности эффектов между платформами. Здесь измерен один старт.</p>
{olala_adaptive_cpu(d,c)}
<h3>Общие и личные словари</h3>
<p>Для up и down строятся отдельные словари FP16. На каждые четыре веса приходятся два индекса по восемь бит. В бюджет входят книги, масштабы, карты и метаданные. Чтобы оплатить личные книги, вариант private пропускает часть строк второй ступени.</p>
<h3>Локальная ошибка на исторических документах 09–10</h3>
<p>Один старт 2501. В столбцах NMSE показана нормированная квадратичная ошибка суммы заменённых маршрутов с исходными весами роутера.</p>{packets}
<p>При замене всех 256 экспертов общий словарь уступил личному в L00, а в L18 и L35 дал меньшую ошибку. Размеры пакетов в каждой паре различаются менее чем на 0,006%. Разные слои дают разные ответы на вопрос о выгоде объединения.</p>
<p>В L00 при 64 экспертах общий словарь оказался хуже личного при близком размере. Средняя ошибка смеси общего варианта достигла 0,008785. Сочетание Q4 и остаточного векторного квантования снизило её до 0,0000440. Функциональный Q4 дал 0,00000832 при меньшем размере, личный Q4 с остаточным квантованием — 0,00000436.</p>
<p>При замене 256 экспертов одного слоя пакет занимает 77 159 537 Б вместо 301 989 888 Б. Для всей Olala это экономия 1,656% от размера файла за один слой.</p>
<h3>Зависимость эффекта от слоя</h3>
<p>Для 256 экспертов каждого слоя разность NMSE смеси между общим и личным словарями RVQ сохранила знак на трёх стартах. Отрицательное значение означает меньшую ошибку общего словаря. В каждой паре размеры файлов отличаются менее чем на 5 000 Б.</p>
{olala_layers(d)}
<p>В отдельном опыте Q4 + RVQ на старте 2501 все 768 экспертов трёх слоёв используют 32 общих словаря. По сравнению с раздельным хранением размер пакетов снизился с 286 318 113 до 286 052 631 Б, экономия 265 482 Б (0,093%). Локальная NMSE смеси выросла на 0,0000225 в L00 и на 0,0000306 в L18, снизилась на 0,0001465 в L35. Эффект на PPL этого варианта требует отдельной оценки.</p>
<h3>Замена 768 экспертов в полной Olala с отдельными словарями RVQ по слоям</h3>
<p>На CUDA на 24 статьях cal по 127 предсказаний одновременная замена L00, L18 и L35 снизила PPL на 1,273%. Прямой проход занял в 2,37 раза больше времени. Это один старт 2501. В таблице приведены расчётный размер файла и парные интервалы по статьям.</p>
{olala_wire(d)}
<p>При сложении эффектов трёх отдельных замен ожидалось снижение NLL на 0,019657 нат на токен. Измеренное снижение составило 0,012808. Разность +0,006849 имеет 95% интервал от +0,001669 до +0,012020. После поправки Холма на шесть сравнений p = 0,0573, поэтому при пороге 0,05 отклонение от аддитивности не подтверждено.</p>
<p>Расчётный размер файла уменьшился на 4,967%. На каждом из трёх слоёв в памяти оставались 76 513 280 Б кодека вместо 301 989 888 Б весов BF16. Из 256 экспертов в каждом слое маршруты получили соответственно 250, 249 и 251. Общий пик выделенной памяти во всех шести проходах одинаковый, 510 327 296 Б.</p>
<h3>Что даёт общий словарь при близком размере пакетов</h3>
<p>На CUDA при совместной замене трёх слоёв общие словари дали меньшую PPL на всех трёх стартах. По средней разности NLL снижение составило 0,997% относительно личных словарей и 1,503% относительно исходной сети. Это калибровка на 24 статьях.</p>
{olala_joint(d)}
<p>Интервал по статьям отражает изменчивость текстов при фиксированных стартах. Второй интервал построен по трём парным разностям NLL по Стьюденту с двумя степенями свободы, затем переведён в проценты PPL. Для сравнения общих и личных словарей этот интервал включает ноль. При трёх стартах оценка чувствительна к предположению о нормальности.</p>
<h3>На CPU эффект общего словаря относительно native сменил знак</h3>
<p>При независимом восстановлении на Linux C и D подтвердили совпадение канонических SHA с эталонами E для 21 из 21 архивов. В них 50 604 тензора общим объёмом 1 645 155 008 байт. SHA самих файлов Linux и Windows различаются во всех 21 парах. Сводка хранится в <code>d/results/cpu-canonical-local.json</code>.</p>
<p>C повторил старт 2501 на тех же 24 статьях cal. Совпали порядок окон и позиции оценки, по 127 целей после первого токена в каждом окне из 128 токенов. Для L00, L18 и L35 сверены рецепты и канонические хеши тензоров. Каждый вариант сравнивается с базой на своей платформе. Первая таблица показывает NLL в натах на цель и 95% интервалы по статьям для разности CPU − CUDA. Во второй таблице интервалы приведены в скобках, последний столбец показывает разность эффектов в натах на цель.</p>
{olala_cpu_cal(d,c)}
<p>Для исходной модели, общего и личного словарей Joint 2501 раздельный запуск выходной проекции на CPU побитово воспроизвёл все 72 постатейных NLL (3 × 24). Использовали сохранённые скрытые состояния и те же веса <code>lm_head</code>. Проверка охватывает только выходную проекцию на cal. Квитанция хранится в <code>d/results/cpu-cal-head-72.json</code>.</p>
<p>Для общего словаря относительно исходной сети разность эффектов CPU и CUDA составила +0,019287 нат на цель. Парный 95% интервал по статьям от +0,012377 до +0,026072 получен C за 10 000 повторов. PPL с общим словарём на CPU выросла на 0,650%, на CUDA снизилась на 1,273%. Личные словари показали сходную смену направления. При прямом сравнении общего и личного словарей интервалы на обеих платформах включают ноль. Верхняя граница на CPU равна +0,802% и превышает допуск +0,5%. Этот старт не подтверждает переносимость результата CUDA.</p>
<h3>Независимый тест Olala на CPU</h3>
{olala_test_input(d)}
<p><b>Экономия места подтверждена, сохранение качества в пределах допуска не установлено.</b> Для трёх слоёв L00, L18 и L35 пакет общих словарей занимает 231 478 611 Б вместо 905 969 664 Б исходных тензоров. Расчётный размер всей модели уменьшается на 674 491 053 Б (4,967%). Относительно исходной Olala средняя PPL по логарифмической шкале выросла на 0,514%. Верхняя граница парного интервала +0,981% превышает допуск +0,5%. После поправки Холма p = 0,472.</p>
<p>При сравнении с личными словарями сопоставимого размера (shared-private) PPL изменилась на −0,085% с интервалом от −0,490% до +0,328%. На стартах 2501–2503 разности NLL составили −0,006981, +0,003127 и +0,001306. Устойчивого преимущества общих словарей нет. Личные пакеты занимают на 12 654–13 230 Б меньше.</p>
<p>В основном сравнении специализации adaptive − replay на стартах 26–28 все три разности NLL отрицательны (−0,002613, −0,002044 и −0,001642). Изменение PPL равно −0,210%. Интервал по статьям от −0,477% до +0,072% включает ноль.</p>
{olala_test(c,d)}
<p>За 3 ч 46 мин 08 с от фиксации входа до итоговой квитанции CPU выполнил 616 вызовов на 36 слоях и 22 финальные проекции. Проекция заняла 45 мин 22 с. Пик RSS составил 1 402 064 КиБ. Два локальных расчёта совпали по 17 контрастам. Источники — c/olala-cpu-test-summary.json, c/olala-cpu-test-aggregate-receipt.json и d/results/cpu-test-audit.json. Постатейные оценки остались у C.</p>
<details><summary>Калибровка · первый старт и отдельные слои</summary>
<p>На старте 2501 личные словари трёх слоёв сами снизили PPL на 0,951% относительно исходной Olala. При замене личных словарей общими PPL снизилась ещё на 0,324% относительно личных, но парный интервал включает ноль. Пакеты занимают 231 478 611 Б для общих и 231 465 701 Б для личных словарей.</p>
<p>Разности приведены для общих словарей относительно личных на тех же 24 статьях cal. Для L00 × 64 процент рассчитан по средней разности NLL на трёх стартах. У остальных строк здесь один старт.</p>
{olala_private(d)}
<p>При замене всех экспертов только в L00 общий словарь дал более высокую PPL на старте 2501. В L18 и L35 знак обратный, а интервалы включают ноль. Локальные результаты на трёх стартах и сквозная оценка полной сети имеют разный объём данных.</p></details>
<h3>Редкие эксперты L35</h3>
<p>Из 256 экспертов 50 получили от 1 до 32 назначений на этапе подгонки. При замене их кодирования на Q5 суммарная ошибка этих экспертов, нормированная на энергию их эталонных выходов, снизилась с 0,125 до 0,00907. Для всей смеси эффект меньше. Размер пакета вырос на 5 266 244 байта.</p>
{grid(['Метод для L35','Пакет, Б','NMSE смеси'],[
 ('Общий RVQ','77 159 537','0,035232'),
 ('Общий RVQ + Q5 на редких','82 425 781','0,032317'),
 ('Q4 с функциональной подгонкой','85 252 069','0,016496'),
 ('Q4 + общий остаточный VQ','95 439 371','0,016279'),
 ('Q4 + личный остаточный VQ','95 435 483','0,019415'),
 ('Q5','104 121 287','0,005907')])}
<p>По локальной ошибке смеси L35 общий остаточный словарь после Q4 опередил личный при сопоставимом размере. Наименьшая ошибка у Q5, его файл самый большой.</p>
<h3>Как замена L35 повлияла на всю сеть</h3>
<p>На 24 статьях cal при старте 2501 все пять интервалов относительно исходной сети включают ноль. Снижение локальной ошибки редких экспертов не дало измеримого выигрыша по PPL. Время исходной сети измерено заново в этой серии.</p>
{olala_l35(d)}
<p>На старте 2501 при разнице размера пакетов в 3 888 Б общий словарь после Q4 дал PPL на 0,0284% выше личного. Парный 95% интервал по статьям от −0,0904% до +0,1458% допускает оба направления эффекта. Это отдельное сравнение вне пяти поправок Холма относительно исходной сети.</p>
<p>После добавления стартов 2502 и 2503 средняя разность PPL общих и личных словарей Q4 + RVQ на L35 сменила знак. Только на старте 2502 общий словарь дал меньшую NLL. Интервал по статьям по-прежнему включает ноль.</p>
{olala_joint(d,l35=True)}
<h3>Вся Olala на четырёх старых окнах</h3>
<p>По 380 предсказаний на вариант. Эти документы уже использовались в разработке. Метрика PPL относится к токенам Olala и не сопоставляется напрямую с байтовой NLL в основной серии.</p>{gpu}
<p>При четырёх заменах в L00 плиточное и обычное вычисление общего словаря дали одинаковую PPL. Сам слой занял 0,406 и 0,359 с соответственно. Время в таблице относится ко всему запуску. Относительно исходной PPL изменение составило +0,310%, парный интервал по четырём документам от −0,481% до +0,759%. Верхняя граница превышает допуск +0,5%.</p>
<h3>Время прямого прохода при замене трёх слоёв на тех же окнах</h3>
{olala_profile(d)}
<p>При замене 768 экспертов оба способа исполнения снизили пик памяти на L18, общий пик остался прежним. Плиточный режим tiled занял больше времени, чем eager. Разность NLL tiled относительно eager составила −0,001147 нат на токен за 380 предсказаний. Вся разность пришлась на документ 11. Первое расхождение агрегированных счётчиков экспертов видно в L19. Число позиций со сменой маршрута по ним установить нельзя.</p>
<h3>Где расходятся результаты tiled и eager</h3>
<p>Отдельная проверка по позициям локализовала первое расхождение выходов в L18 документа 11. На одинаковых входах эксперта 49 совпали результаты проекции up. В проекции down при одинаковых скрытых признаках BF16 различались 8 371 из 19 200 значений, максимальная абсолютная разность составила 0,00012207. При полном вычислении в FP32 максимум составил 9,31 × 10⁻⁹.</p>
{olala_roundoff(d)}
<p>Первая смена состава top-6 произошла в L19. Все расхождения маршрутов относятся к документу 11. Сравнение упорядоченных списков учитывает и смену состава, и перестановки тех же экспертов. В знаменателе четыре окна по 96 позиций на слой. Для NLL в каждом окне доступны 95 следующих токенов. На тесте сохраняется зафиксированный режим tiled.</p>
<h3>Общий и раздельные прогоны Olala на CPU</h3>
<p>По независимой проверке C на четырёх окнах разработки общий проход для native, Joint 2501 и Adaptive26 побитово воспроизвёл скрытые состояния и NLL раздельных прогонов. Совпали суммарные счётчики для всех 36 слоёв. На L00, L18, L19 и L35 дополнительно сверены полные счётчики и выходы. {grouped_cpu(d)}</p>
<h3>Переносимость Olala между CPU и CUDA</h3>
<p>На четырёх старых окнах разработки C повторил все 36 слоёв на CPU в BF16 с двумя потоками. На каждой платформе из NLL варианта вычтена NLL исходной модели на тех же 380 целях. Единица измерения — нат на токен. Последние два столбца сравнивают эффекты по отдельным окнам.</p>
{olala_cpu(d)}
<p>Средний эффект Joint близок к нулю на CUDA. На CPU потери выросли, а на двух окнах направление эффекта изменилось. Для Adaptive26 средняя NLL на обеих платформах снизилась. Четырёх окон недостаточно для вывода о качестве на новых статьях. Оценку переносимости учитываем отдельно от калибровки CUDA.</p>
<details><summary>Независимая проверка A на L00</summary>
<p>Отдельная задача на весах Olala. Для шести пакетов слоя L00 проверены восстановленные веса и ошибка смеси экспертов на документах разработки. NMSE — квадратичная ошибка, делённая на энергию эталона. Меньше — лучше. Последний столбец показывает расхождение A с расчётом D.</p>
{olala(a/'audit_d.json')}
<p>На четырёх экспертах общий словарь shared лучше private по весам, но хуже по смеси. У q4-fit больше размер файла и ниже ошибка смеси. При переходе к 16 экспертам меняется набор маршрутов. Локальная ошибка слоя не определяет PPL полной Olala.</p></details></section>
<section id="sources"><small>ВОСПРОИЗВОДИМОСТЬ</small><h2>Данные и исходники</h2>
<p>Пути относительно mosaic26. Манифест CPU — e/metrics/abc25-local-cpu-cal/direct-evaluator-parity-manifest.json. Журналы основных запусков — b/main, расчёт горизонтов — b/plans/tree25.json и b/plans/dense25.json. План — b/PROTOCOL.md, журнал отбора — b/ledger.py, архитектура — b/model.py, счёт операций — b/account.jsonl. Проверка формы Tree — b/tree_dev.jsonl. Контроль с нулевыми поправками — a/control.py, b/check_control.py, b/check_control.json и b/closed.py. Результаты CUDA — b/closed25.json, b/verify_backward.py и b/backward25.json. Малые опыты и потребители — a/tiny.json, a/abc25.json и a/abc25-reload.json. План и независимая от теста диагностика — b/RESIDUAL.md, b/probes/abc25.json и b/probes/residual25.json. Остаточная связь — b/secondary, старты 28 и 29 — b/extension. Аудиты — c/abc25-production-audit.json, c/abc25-audit.json, c/abc25-routing-audit.json и c/p4-audit.json. Проверки Olala на CPU — c/olala-cpu-cal-native-audit.json, d/results/cpu-cal-native-audit.json, d/results/cpu-grouped-dev.json и d/results/cpu-dev-comparison.json. Пакеты Olala — a/audit_d.json и d/results/dev-summary.json. Сравнения по слоям — d/results/joint-local-summary.json и d/results/cross-local-summary.json. Сквозная калибровка — d/results/cal-a-summary.json, d/results/cal-native-wire-summary.json, d/results/cal-private-summary.json, d/results/cal-joint-summary.json и d/results/cal-l35-controls-summary.json. Повторы — d/results/cal-l35-seeds-summary.json. Профиль Olala — d/results/joint-profile-summary.json и d/results/joint-profile-parity.json. Округление — d/results/dev-roundoff-summary.json. Исторические локальные измерения — d/README.md и d/results/local-cal. Пилот и проверка паритета — e/metrics/b-v2pilot, e/metrics/e-parity и e/metrics/e-final-parity-25. Смена маршрутов — e/metrics/e-route-parity-25. Трасса матриц — e/metrics/e-matmul-work-25. Замеры двух проходов — e/metrics/e-backward-r3-25. Вывод и узлы — e/metrics/e-same-order-25 и e/metrics/e-individual-nodes-25. Сравнение обученных моделей — e/metrics/e-native-cal-main-25-bound. Межслойный банк — c/bank.py. Протокол независимой оценки — JOINT.</p>
<details><summary>Зафиксированные SHA-256</summary><pre>{escape(json.dumps(FROZEN,indent=2))}</pre></details></section>
</main></html>"""


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--a',type=Path,default=ROOT/'a')
    p.add_argument('--e',type=Path,default=ROOT/'e')
    p.add_argument('--c',type=Path,default=ROOT/'c')
    p.add_argument('--d',type=Path,default=ROOT/'d')
    args=p.parse_args()
    (ROOT/'REPORT.html').write_text(render(args.a,args.e,args.c,args.d),encoding='utf-8')
