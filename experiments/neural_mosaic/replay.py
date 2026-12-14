"""Воспроизведение жёсткой карты Neural Mosaic без PyTorch. Только стандартная библиотека."""

import argparse
import json
import math
import struct
import zlib
from pathlib import Path


def placements(geometry, width, level):
    """Пары (первая входная колонка, первая выходная колонка)."""
    if geometry == 'A':
        for i in range(level % 2, width, 2):
            yield i, i
    elif geometry == 'B':
        for i in range(width - 1):
            yield i, i
    elif geometry == 'C':
        for dst in range(0, width, 2):
            for src in range(0, width, 2):
                yield src, dst
    else:
        raise ValueError('Неизвестная геометрия')


def vector(values, width):
    if len(values) != width or any(type(v) not in (float, int) or
                                   not math.isfinite(v) for v in values):
        raise ValueError(f'Нужны {width} конечных чисел')
    return values


def validate(m):
    w, g, bank = m['width'], m['geometry'], m['bank']
    if type(w) is not int or w < 2 or (g != 'B' and w % 2):
        raise ValueError('Некорректная ширина')
    if not bank or not m['layout'] or type(m['norm']) is not bool:
        raise ValueError('Проверьте словарь, карту и нормировку')
    for tile in bank:
        if len(tile) != 2:
            raise ValueError('Тип должен иметь две строки')
        for row in tile:
            vector(row, 2)
    size = sum(1 for _ in placements(g, w, 0))
    for layout in (m['layout'], m.get('initial_layout', [])):
        for row in layout:
            if len(row) != size or any(type(i) is not int or not 0 <= i < len(bank) for i in row):
                raise ValueError('Некорректные адреса типов')
    if 'initial_layout' in m and len(m['initial_layout']) != len(m['layout']):
        raise ValueError('Карты разной глубины')


def forward(m, x, layout='layout', trace=None):
    """Накапливаем каждый вклад отдельно. В trace можно передать пустой список."""
    validate(m)
    w = m['width']
    x = vector(x, w)
    for t, row in enumerate(m[layout]):
        incoming = [[] for _ in range(w)]
        for k, (src, dst) in zip(row, placements(m['geometry'], w, t), strict=True):
            for j, weights in enumerate(m['bank'][k]):
                inputs = [x[src], x[(src + 1) % w]]
                value = weights[0] * inputs[0] + weights[1] * inputs[1]
                incoming[(dst + j) % w].append((k, src, j, inputs, weights, value))
        x = [math.tanh(math.fsum(a[-1] for a in parts) /
                       (math.sqrt(len(parts)) if m['norm'] else 1))
             for parts in incoming]
        if trace is not None:
            trace.append((incoming, x))
    return x


def pack(m):
    """NM01, геометрия, флаг нормировки, ширина, глубина, K, FP32, индексы от младших битов."""
    validate(m)
    bank, layout = m['bank'], m['layout']
    k = len(bank)
    header = struct.pack('<4sc?HHH', b'NM01', m['geometry'].encode('ascii'),
                         m['norm'], m['width'], len(layout), k)
    floats = b''.join(struct.pack('<ff', *row) for tile in bank for row in tile)
    bits = (k - 1).bit_length()
    buf = bytearray()
    value = count = 0
    for row in layout:
        for idx in row:
            value |= idx << count
            count += bits
            while count >= 8:
                buf.append(value & 255)
                value >>= 8
                count -= 8
    if count:
        buf.append(value)
    return header + floats + buf


def unpack(raw):
    magic, geometry, norm, w, depth, k = struct.unpack('<4sc?HHH', raw[:12])
    if magic != b'NM01' or not k or not depth or w < 2:
        raise ValueError('Повреждён заголовок')
    g = geometry.decode('ascii')
    size = {'A': w // 2, 'B': w - 1, 'C': (w // 2) ** 2}[g]
    bits = (k - 1).bit_length()
    offset = 12 + 16 * k
    if depth * size > 10_000_000 or len(raw) != offset + (depth * size * bits + 7) // 8:
        raise ValueError('Проверьте размер карты')
    bank = [[list(struct.unpack_from('<ff', raw, i + j)) for j in [0, 8]]
            for i in range(12, offset, 16)]
    after = []
    value = count = 0
    for _ in range(depth):
        row = []
        for _ in range(size):
            while count < bits:
                value |= raw[offset] << count
                offset += 1
                count += 8
            row.append(value & ((1 << bits) - 1))
            value >>= bits
            count -= bits
        after.append(row)
    m = dict(geometry=g, norm=norm, width=w, bank=bank, layout=after)
    validate(m)
    return m


def check(m):
    expected = vector(m['pred'], m['width'])
    actual = forward(m, m['x'])
    packed = pack(m)
    restored = unpack(packed)
    if any(m[key] != restored[key] for key in restored):
        raise ValueError('Потеря данных после упаковки FP32')
    if actual != forward(restored, m['x']):
        raise ValueError('Выход изменился после упаковки')
    err = max(abs(a - b) for a, b in zip(expected, actual))
    if err > 1e-5:
        raise ValueError(f'Расхождение с исходным выходом {err:.3g}')
    if forward(m, [-v for v in m['x']]) != [-v for v in actual]:
        raise ValueError('Нарушена нечётность')
    return err


def cost(m):
    packed = pack(m)
    k = len(m['bank'])
    p = sum(map(len, m['layout']))
    return dict(scalars=4*k, indices=p, index_bits=(k-1).bit_length(),
                payload=len(packed)-12, packed=len(packed), zlib=len(zlib.compress(packed, 9)),
                int64_map=8*p, logits_fp32=4*p*k, edge_terms=4*p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', type=Path, default=Path(__file__).with_name('mini.json'))
    parser.add_argument('--x', type=float, nargs='+', help='Свой ряд входных активаций')
    parser.add_argument('--before', action='store_true', help='Использовать начальную карту')
    parser.add_argument('--pack', type=Path, help='Записать упакованную модель после обучения')
    args = parser.parse_args()
    m = json.loads(args.model.read_text(encoding='utf8'))
    err = check(m)
    if args.pack:
        args.pack.write_bytes(pack(m))
    print(json.dumps(dict(max_abs_error=err, **cost(m), json_bytes=args.model.stat().st_size,
                          output=forward(m, args.x or m['x'], 'initial_layout' if args.before else 'layout')),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
