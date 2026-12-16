"""Reconstruct the XIV tensor and causal matrix budgets without importing torch."""


def estimate(model, seq):
    d = model.get('d',256)
    layers = model.get('layers',6)
    vocab = model.get('vocab',4096)
    hidden = model.get('hidden',768)
    ports = model.get('ports',4)
    blocks = model.get('blocks',8)
    kind = model['kind']
    if kind not in ('dense','tied','hier','flat','two_stage','adaptive','hetero','evolution'):
        raise ValueError('unknown XIV architecture')
    if ports!=4 or hidden%ports or blocks%ports:
        raise ValueError('unsupported port geometry')
    # Shared token embedding/output matrix, QKV+O and two norms per layer, final norm.
    common = vocab*d + layers*(4*d*d+2*d) + d
    if kind in ('dense','tied'):
        units = layers if kind=='dense' else blocks//ports
        calls, width, buffers = layers, hidden, 0
    else:
        units = layers*ports if kind=='two_stage' else blocks+2*(kind=='evolution')
        calls = layers*(ports-(kind=='adaptive'))
        # Heterogeneous pairs preserve the combined width of two ordinary ports.
        width = hidden//ports
        buffers = layers*ports*8
        if kind=='adaptive':
            # first, score, counts, changes, last, step
            buffers += layers*(8+2*4+2*8+8)+16
    ffn = 3*d*units*width + layers*bool(model.get('learn_gain'))
    active_ffn = 3*d*calls*width
    # Two products (QK and AV), each with seq*(seq+1)/2 causal entries.
    attention = 2*d*layers*(seq+1)
    flops = 2*(vocab*d + 4*d*d*layers + active_ffn) + attention
    return dict(params=common+ffn,ffn_params=ffn,bytes=4*(common+ffn)+buffers,
                flops_per_token=flops,units=units,calls=calls,buffers=buffers)


def verify(run):
    result = estimate(run['config']['model'],run['seq'])
    for field in ('params','ffn_params','bytes','flops_per_token'):
        if result[field] != run['budget'][field]:
            raise ValueError(f'budget {field}: expected {result[field]}, got {run["budget"][field]}')
    return result


def relative_costs(budgets, table):
    rows = []
    for prefix,scale in [('', 'd256 · 256'), ('large_', 'd384 · 512')]:
        names = ('hier_both','c_slow','narrow','wide')
        if not all(prefix+name in budgets for name in names):
            continue
        hier,slow,narrow,wide = (budgets[prefix+name] for name in names)
        for name,model in zip(names,(hier,slow,narrow,wide)):
            def change(ref,field):
                return f'{100*(model[field]/ref[field]-1):+.2f}'.replace('.',',')
            rows.append([scale,name,change(wide,'params'),change(hier,'flops_per_token'),
                         change(narrow,'flops_per_token')])
    if not rows:
        return ''
    return ('<h4>Число параметров и стоимость одного токена</h4>'
            '<p>Все разности рассчитаны внутри одного масштаба и окна. Отрицательные '
            'значения означают экономию. Число операций относится к прямому проходу. '
            'Измеренная скорость обучения показана отдельно.</p>'
            + table(['Масштаб · окно','Модель','Весов к wide, %',
                     'FLOP к hier_both, %','FLOP к narrow, %'],rows))


def capacity_table(data, table):
    rows = []
    seen = {}
    for name,run in sorted(data.items()):
        result = verify(run)
        label, sep, _ = name.partition('_197_')
        if not sep:
            continue
        if label in seen:
            if seen[label] != result:
                raise ValueError('inconsistent LR budgets '+label)
            continue
        seen[label] = result
        rows.append([label,*[result[k] for k in ('units','calls','ffn_params','params','buffers',
                                                'bytes','flops_per_token')]])
    if not rows:
        return ''
    complete = {label:cost for label,cost in seen.items()
                if all(f'{label}_197_{rate}' in data for rate in (.0015,.003))}
    return ("""<h3>За что платим при одном прямом проходе</h3>
<p>Для dense и tied единица — целый FFN, для остальных моделей — один примитив.
Вызовы считаются за проход через шесть слоёв. Параллельные примитивы могут исполняться
одной матричной операцией. В D учтены обе резервные ячейки даже до разделения.</p>"""
            +table(['Модель','Единиц','Вызовов','Веса FFN','Все веса','Буферы, Б',
                    'Состояние, Б','FLOP/токен'],rows)
            +"""<p>Состояние включает веса FP32 и постоянные буферы, без оптимизатора и KV.
Входная и выходная матрица словаря общая. Считаем умножение и сложение как две операции,
учитываем проекции, причинный треугольник внимания, активные FFN и логиты.
Это расчётная стоимость без поэлементных операций, маршрутизации и дополнительных проб.
</p>""" + relative_costs(complete,table))
