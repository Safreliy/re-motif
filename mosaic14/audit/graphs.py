"""Reconstruct the logged grammar independently of the model code."""
import json
from pathlib import Path

REFERENCE = json.loads(Path(__file__).with_name('reference.json').read_text(encoding='utf-8'))['results']


def check(condition, label):
    if not condition:
        raise ValueError('граф модели — ' + label)


def expand(grammar):
    roots = grammar['roots']
    sequences = grammar['sequential']
    pairs = grammar['parallel']
    ports = []
    routes = []
    for root in roots:
        check(type(root) is int and 0 <= root < len(sequences), 'индекс цепочки')
        chain = sequences[root]
        check(len(chain) == 2, 'число стадий')
        route = []
        for port in chain:
            check(type(port) is int and 0 <= port < len(pairs), 'индекс пары')
            check(len(pairs[port]) == 2, 'ширина пары')
            ports.append(port)
            route.extend(pairs[port])
        routes.append(route)
    for visits, nodes, key in ((roots, sequences, 'sequence_uses'), (ports, pairs, 'parallel_uses')):
        counts = [visits.count(i) for i in range(len(nodes))]
        check(all(counts) and counts == grammar[key], key)
    return routes


def verify(start, end):
    model = start['config']['model']
    kind = model['kind']
    base = REFERENCE['hier']['routes']
    expected = model.get('motif_routes', base)
    if kind == 'flat':
        expected = REFERENCE['flat']['routes']
    elif kind == 'two_stage':
        expected = [list(range(i, i + 4)) for i in range(0, 24, 4)]
    elif kind in ('dense', 'tied'):
        expected = [[i if kind == 'dense' else i % 2] for i in range(6)]
    for event in (start, end):
        g = event['graph']
        routes = event['routes']
        check(g['kind'] == kind and g['routes'] == routes and len(routes) == 6, 'маршруты')
        if kind not in ('dense', 'tied'):
            for field, default in (('stage_skip', False), ('stage_scale', 'native')):
                check(g.get(field, default) == model[field], field)
            check(g.get('stage_norm', 'rms') == model.get('stage_norm', 'rms'), 'нормировка')
        if kind == 'adaptive':
            check(g['mode'] == model['options']['mode'] and g['candidates'] == base, 'кандидаты C')
            options = model['options']
            for field in ('warmup','interval','freeze','margin'):
                check(g[field] == options[field], 'расписание C '+field)
            replay = options.get('replay223',False)
            check(not replay or g['mode']=='fixed','режим replay')
            if event is start or g['mode']=='fixed':
                first = [0,4,0,4,1,5] if replay else [0,4,1,5,0,4]
                check([row[0] for row in routes] == first,'карта C')
            for row, allowed in zip(routes, base):
                check(row in ([index] + allowed[2:] for index in allowed[:2]), 'выбор C')
            continue
        if kind not in ('dense', 'tied'):
            check(g['stages'] == 2 and expand(g['grammar']) == routes, 'развёртка цепочек')
        if kind == 'evolution' and event is end:
            for original, actual in zip(base, routes):
                check(all(x == y or y in (8, 9) for x, y in zip(original, actual)), 'потомки D')
        else:
            check(routes == expected, 'несоответствие конфигурации')
        if kind == 'hetero':
            check(g['hetero_mode'] == model['options']['hetero_mode'], 'режим B')
            check([a['id'] for a in g['addresses']] == list(range(8)), 'адреса B')
            for a in g['addresses']:
                check(a['calls'] == sum(row.count(a['id']) for row in routes), 'частота B')
