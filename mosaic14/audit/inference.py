"""Independent validation of cached inference timings from GPU exports."""
import json
import math
import re
from statistics import median, geometric_mean
if __package__:
    from .state import check_digest
    from .paired import near, require, MAIN, paired
    from .cohort import BASES, ELIGIBLE
else:
    from state import check_digest
    from paired import near, require, MAIN, paired
    from cohort import BASES, ELIGIBLE

MODELS = BASES+ELIGIBLE+('evo_loss','evo_gradient','evo_random','evo_unchanged')
LABELS = MODELS+('c_fixed_packed','c_slow_packed')


def measure(d,batch,packed,dtype='bfloat16',repeats=20):
    require(d['schema']==1 and d['batch']==batch and d['clock']=='cuda_events' and
            d['gpu']=='NVIDIA GeForce RTX 5070 Ti' and d['dtype']==dtype and
            d['warmup']==5 and d['repeats']==repeats and d['token_offset']==0 and
            d['packed']==packed and (d['prompt_tokens'],d['decode_tokens'])==(128,32),'KV setup')
    cfg = d['config']
    require((cfg['layers'],cfg['d'],cfg['seq'])==(6,256,256),'KV architecture')
    width = 2 if dtype=='bfloat16' else 4
    require(d['kv_allocated_bytes']==batch*160*256*6*2*width,'KV memory')
    for key in ('checkpoint_sha256','tokens_sha256'):
        require(re.fullmatch('[a-f0-9]{64}',d[key]),key)
    parity = d['parity']
    require((parity['atol'],parity['rtol'])==((.04,.05) if width==2 else (.00005,.0005)),
            'KV tolerances')
    if packed:
        require(0<=d['packed_max_abs_error']<math.inf,'packed logits')
    rates = []
    for phase,length in [('prefill',128),('decode',32)]:
        require(0<=parity[phase+'_max_abs_error']<math.inf,'KV parity record')
        row = d[phase]
        samples = row['samples_ms']
        require(len(samples)==repeats and all(0<x<math.inf for x in samples),'KV samples')
        ms = median(samples)
        near(ms,row['median_ms'])
        rates.append(batch*length*1000/ms)
        near(rates[-1],row['tokens_per_second'])
        require(row['peak_reserved_bytes']>=row['peak_allocated_bytes']>=row['baseline_allocated_bytes']
                and row['peak_increment_bytes']==row['peak_allocated_bytes']-row['baseline_allocated_bytes'],
                'KV peak')
    near(d['decode']['ms_per_step'],d['decode']['median_ms']/32)
    return rates


def collect(root,data,scored,dtype='bfloat16'):
    measurements,weights,inputs = {},{},{}
    for b in (1,16):
        for label in LABELS:
            run = label.removesuffix('_packed')+'_101'
            for i in range(2):
                key = f'kv_{label}_101_{dtype}_b{b}_r{i}'
                path = root/(key+'.json')
                if not path.exists():
                    continue
                d = json.loads(path.read_bytes())
                rates = measure(d,b,label.endswith('_packed'),dtype)
                require(d['checkpoint'].replace('\\','/').endswith(run+'/last.pt') and
                        d['config']['seed']==101 and all(d['config'][k]==v for k,v in
                        data[run]['config']['model'].items()),'KV model '+key)
                require(inputs.setdefault(b,d['tokens_sha256'])==d['tokens_sha256'],'KV prompt')
                digest = d['checkpoint_sha256']
                require(weights.setdefault(run,digest)==digest,'KV checkpoint')
                check_digest(root,run,d,scored)
                measurements[b,label,i]=(d,rates)
    if len(measurements)==64:
        starts = [r[2] for r in map(json.loads,(root/'events.jsonl').read_bytes().splitlines())
                  if r[1]=='start']
        for b in (1,16):
            orders = []
            for i in (0,1):
                suffix = f'_101_{dtype}_b{b}_r{i}'
                labels = [k[3:-len(suffix)] for k in starts if k.startswith('kv_') and k.endswith(suffix)]
                require(sorted(labels)==sorted(LABELS),'KV queue coverage')
                orders.append(labels)
            require(orders[0]==orders[1][::-1],'KV order')
    return measurements


def kv_section(root,data,scored,table):
    result = ''
    pilot = []
    for suffix,b,dtype in [('bf16',1,'bfloat16'),('fp32',16,'float32')]:
        path = root/f'kv_pilot_{suffix}.json'
        if not path.exists():
            continue
        d = json.loads(path.read_bytes())
        measure(d,b,True,dtype,5)
        check_digest(root,'c_slow_223',d)
        pilot.append([dtype,b,d['packed_max_abs_error'],d['parity']['prefill_max_abs_error'],
                      f"{d['parity']['decode_max_abs_error']:.6g}",d['kv_allocated_bytes']])
    if pilot:
        result += """<h3>Проверка логитов на c_slow_223</h3>
<p>Сравнены упакованная и исходная модели, затем вычисления с кэшем и без него.
Указаны максимальные абсолютные расхождения. Проверка на GPU применяет одновременно
абсолютный и относительный допуски. Пакеты в двух пилотах различались.</p>"""
        result += table(['Тип','Пакет','Упаковка','Prefill','Decode','KV, Б'],pilot)
    for dtype in ('bfloat16','float32'):
        result += kv_grid(root,data,scored,table,dtype)
    return result


def decode_variation(grid):
    times = {label:[median(grid[16,label,i][0]['decode']['samples_ms']) for i in (0,1)]
             for label in LABELS}
    count = sum(max(t)>2*min(t) for t in times.values())
    packed,wide = times['c_slow_packed'],times['wide']
    ratios = [a/b for a,b in zip(wide,packed)]
    sign = (' В одном обходе быстрее упакованная модель, в другом — wide.'
            if min(ratios)<1<max(ratios) else '')
    def fmt(t):
        return ' и '.join(f'{x:.3f}'.replace('.',',') for x in t)
    return (f'<div class="call"><b>FP32 · decode · пакет 16.</b> У {count} из {len(times)} реализаций '
            'медианы времени двух обходов различаются более чем вдвое. '
            f'На 32 шага генерации у c_slow_packed ушло {fmt(packed)} мс, '
            f'у wide — {fmt(wide)} мс. Отношения скоростей c_slow_packed к wide '
            f'в обходах I и II составили {fmt(ratios)} соответственно.{sign} '
            'Каждая медиана рассчитана по 20 измерениям. По двум обходам нельзя судить '
            'о воспроизводимости среднего ускорения.</div>')


def kv_grid(root,data,scored,table,dtype):
    grid = collect(root,data,scored,dtype)
    failed = []
    outcomes = []
    for label in LABELS:
        row = [label]
        for b in (1,16):
            for i in (0,1):
                rc = root/f'kv_{label}_101_{dtype}_b{b}_r{i}.rc'
                if rc.is_file() and rc.read_text().strip()!='0':
                    require((b,label,i) not in grid,'KV failed job has timings')
                    failed.append([label,b,i+1,rc.read_text().strip()])
                    log = rc.with_suffix('.log')
                    message = log.read_bytes() if log.exists() else b''
                    failure = re.search(rb'AssertionError: KV parity at position (\d+):',message)
                    if failure and 128<=int(failure[1])<160:
                        row.append(f'decode · шаг {int(failure[1])-127}')
                    else:
                        row.append('ошибка '+rc.read_text().strip())
                else:
                    row.append('проверено' if (b,label,i) in grid else '—')
        outcomes.append(row)
    if not grid and not failed and dtype=='float32':
        return ''
    precision = 'BF16' if dtype=='bfloat16' else 'FP32'
    result = f'<h3>{precision} · seed 101</h3>'
    if grid or failed:
        result += table(['Модель','Пакет 1 · I','Пакет 1 · II','Пакет 16 · I','Пакет 16 · II'],outcomes)
    if len(grid)!=64:
        result += (f'<p>Проверено {len(grid)} из 64 серий. С ненулевым кодом завершились '
                   f'{len(failed)}. Для неполного набора порог скорости не оцениваем. '
                   'Результаты разных форматов не объединяем.</p>')
        if failed:
            result += ('<p>Для отказов проверки логитов указан первый шаг decode с расхождением '
                       'за пределами допуска. Для прочих ошибок указан код возврата. '
                       'Прочерк означает отсутствие результата.</p>')
            timings = []
            for label in LABELS:
                for b in (1,16):
                    if not all((b,label,i) in grid for i in (0,1)):
                        continue
                    a,c = (grid[b,label,i][1] for i in (0,1))
                    timings.append([label,b,*[f'{v:.1f}' for v in (a[0],c[0],a[1],c[1])]])
            if timings:
                result += ('<details><summary>Скорость в двух успешных обходах · '+precision+
                           '</summary><p>Токены в секунду. Показаны все пары с двумя измерениями. '
                           'Пропуски в других парах могут быть связаны с самой моделью.</p>'
                           +table(['Модель','Пакет','Prefill I','Prefill II','Decode I','Decode II'],timings)
                           +'</details>')
        return result
    limitation = ('Скорость измерена в FP32, качество исходной модели — при BF16 autocast. '
                  'Вывод по порогу ③ условный. Совместное достижение скорости и качества '
                  'в одном формате не проверено.' if dtype=='float32' else
                  'Скорость измерена в BF16, качество исходной модели — при BF16 autocast.')
    result += '<p class="note">'+limitation+'</p>'
    if dtype=='float32':
        result += decode_variation(grid)
    dense = []
    for b in (1,16):
        rows = []
        for label in LABELS:
            pair = [grid[b,label,i] for i in range(2)]
            peak = max(d[p]['peak_allocated_bytes'] for d,_ in pair for p in ('prefill','decode'))
            memory = {d['model_tensor_bytes'] for d,_ in pair}
            require(len(memory)==1,'KV model memory')
            rates = []
            for phase in range(2):
                x,y = [r[phase] for _,r in pair]
                rates.extend(f'{v:.1f}' for v in (x,y,geometric_mean([x,y])))
            rows.append([label,*rates,f'{memory.pop()/2**20:.2f}',f'{peak/2**20:.2f}'])
        result += f'<h3>{precision} · пакет {b} · токены в секунду</h3>'
        result += table(['Модель','Prefill I','II','Среднее','Decode I','II','Среднее',
                         'Тензоры, МиБ','Пик, МиБ'],rows)
        for split,source in [('dev',data),('закрытый тест',scored)]:
            if source is None or not all(f'{m}_{s}' in source for m in MODELS for s in MAIN):
                continue
            result += f'<details><summary>Порог ③ · пакет {b} · {split} · {precision}</summary>'
            result += """<p>Скорость измерена на seed 101. Порог требует ускорения ≥1,20× и Δ PPL
не выше +3% в среднем по шести парам при равном числе токенов. Отдельно показана
Δ на 101. «Оба обхода» означает, что обе скорости и обе верхние границы интервалов PPL
прошли порог. «Оба, PPL по точке» означает, что для PPL прошла только средняя оценка.
«Только в среднем» указывает на расхождение обходов. Для packed приводится качество
исходной модели, эквивалентность проверена на логитах входного примера.</p>"""
            result += speed_table(grid,b,source,table,dense if source is scored else None)+'</details>'
    if dense:
        result += dense_summary(dense)
    return result


def speed_result(ratios, delta, upper):
    if geometric_mean(ratios)<1.2 or delta>3:
        return 'нет'
    if min(ratios)<1.2:
        return 'только в среднем'
    return 'оба обхода' if upper<=3 else 'оба, PPL по точке'


def dense_summary(records):
    rows = []
    for ref in ('narrow','wide'):
        cells = [r for r in records if r[1]==ref]
        both = [r for r in cells if min(r[4])>=1.2]
        passed = [r for r in both if r[5]=='оба обхода']
        rows.append(f'Для сравнения с {ref} ускорение ≥1,20× в обоих обходах получено '
                    f'в {len(both)} из {len(cells)} случаев. С учётом обеих верхних границ '
                    f'Δ PPL условие выполняется в {len(passed)} случаях.')
        for name,_,b,phase,ratios,_ in passed:
            rows.append(f'{name}, пакет {b}, {phase} — {ratios[0]:.3f}× и {ratios[1]:.3f}×.')
    return ('<div class="call"><b>Сравнение с плотными моделями.</b> '
            'Один случай — вариант модели, размер пакета и фаза. '
            +' '.join(rows)+' Для качества взят закрытый тест исходных моделей при BF16 autocast. '
            'Проверка относится только к двум обходам на seed 101.</div>')


def speed_table(grid,b,dataset,table,dense=None):
    rows = []
    for label in LABELS:
        name = label.removesuffix('_packed')
        if name in BASES[1:]:
            continue
        refs = list(BASES)
        if name=='c_slow':
            refs.append('c_fixed')
        if label.endswith('_packed'):
            refs.append(name)
        for ref in refs:
            if label==ref:
                continue
            a = [dataset[f'{name}_{seed}'] for seed in MAIN]
            c = [dataset[f'{ref}_{seed}'] for seed in MAIN]
            comp = paired(a,c)
            delta = comp['delta_pct']
            upper = max(comp['seed_ci_pct'][1],comp['doc_ci_pct'][1])
            row = [label,ref,f'{delta:+.2f}',f'{comp["pairs"][0]["delta_pct"]:+.2f}']
            for phase in range(2):
                ratios = [grid[b,label,i][1][phase]/grid[b,ref,i][1][phase] for i in range(2)]
                if dense is not None and ref in ('wide','narrow'):
                    dense.append((label,ref,b,('prefill','decode')[phase],ratios,
                                  speed_result(ratios,delta,upper)))
                row.extend([*(f'{v:.3f}' for v in ratios),f'{geometric_mean(ratios):.3f}',
                            speed_result(ratios,delta,upper)])
            rows.append(row)
    return table(['Вариант','Контроль','Δ PPL, %','Δ на 101, %','Prefill I','II','Сред. ×','③',
                  'Decode I','II','Сред. ×','③'],rows)
