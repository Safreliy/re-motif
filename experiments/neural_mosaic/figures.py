"""Векторные иллюстрации из экспортов жёстких карт."""
from collections import Counter
from html import escape
from math import sqrt

from .replay import check, forward, placements

PALETTE = ('#00695c', '#b44120', '#4056a8', '#805605', '#833b89', '#13748d',
           '#ae2859', '#547025', '#5f499c', '#8f452e', '#336275', '#9c342d',
           '#255099', '#447137', '#684632', '#853760')


def color(k):
    return PALETTE[k % len(PALETTE)]


def label(x, y, text, size=13, fill='#193246', anchor='middle'):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}">{escape(str(text))}</text>')


def svg(w, h, title, content):
    return (f'<div class="scroll"><svg viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{escape(title)}" style="min-width:{min(840, w)}px">'
            f'<title>{escape(title)}</title>{content}</svg></div>')


def tile(x, y, k, side=24, changed=False):
    edge = ' stroke="#162f40" stroke-width="2"' if changed else ''
    return (f'<rect x="{x-side/2}" y="{y-side/2}" rx="4" width="{side}" '
            f'height="{side}" fill="{color(k)}"{edge}/>' + label(x, y+4, k, 12, 'white'))


def lattice(m, before=False, active=False):
    g, w = m['geometry'], m['width']
    rows = m['initial_layout' if before else 'layout']
    title = f'{g} · ' + ('до поиска' if before else 'после поиска')
    cells = ''
    if g == 'C':
        step = 27
        n = w // 2
        block = n * step + 53
        cols = min(len(rows), 4)
        for t, row in enumerate(rows):
            left, top = (t % cols)*block + 35, (t // cols)*(block+15) + 62
            cells += label(left+(n-1)*step/2, top-39, f'{t} → {t+1}')
            for i in range(n):
                cells += label(left+i*step, top-20, i, 11)
                cells += label(left-24, top+i*step+4, i, 11)
            for p, k in enumerate(row):
                cells += tile(left+p % n*step, top+p // n*step, k, 23,
                              not before and k != m['initial_layout'][t][p])
        return svg(cols*block, ((len(rows)+cols-1)//cols)*(block+15), title, cells)

    dx, dy = 59, 70
    width = w * dx + 72
    def cx(i):
        return 64 + i * dx
    for t, row in enumerate(rows):
        y = 40 + t * dy
        for p, (src, _) in enumerate(placements(g, w, t)):
            k = row[p]
            x = cx(src)
            for i in [0, 1]:
                for j in [0, 1]:
                    cells += (f'<path d="M{x+i*dx} {y} L{x+j*dx} {y+dy}" '
                              f'stroke="{color(k)}" stroke-width="1.8" opacity=".68"/>')
            cells += tile(x + dx/2, y + dy/2, k, 25,
                          not before and k != m['initial_layout'][t][p])
    for i in range(w + (g == 'A')):
        cells += label(cx(i), 17, i % w, 12)
        for t in range(len(rows)+1):
            y = 40 + t*dy
            if i == w and t == 0:
                continue
            if i == 0:
                cells += label(20, y+4, f't{t}', 12)
            attrs = (f'class="node" data-level="{t}" data-col="{i}" tabindex="0" '
                     f'role="button" aria-label="Уровень {t}, колонка {i}"'
                     if active and t and 0 < i < w-1 else '')
            cells += (f'<circle cx="{cx(i)}" cy="{y}" r="6" fill="#163147" '
                      f'stroke="white" stroke-width="1.5" {attrs}/>')
    return svg(width + (dx if g == 'A' else 0), 60 + len(rows)*dy, title, cells)


def legend(m):
    counts = Counter(k for row in m['layout'] for k in row)
    return '<div class="legend">' + ''.join(
        f'<span><b style="background:{color(k)}">{k}</b> × {counts[k]}</span>'
        for k in range(len(m['bank']))) + '</div>'


def num(value):
    return f'{value:.5f}'.replace('-', '−').replace('.', ',')


def contribution(trace, t, col, norm):
    parts, output = trace[t-1]
    left, right = parts[col]
    raw = left[-1]+right[-1]
    divisor = sqrt(2) if norm else 1
    cells = ''
    for i, (k, src, j, inputs, weights, value) in enumerate((left, right)):
        x = 80 + i*330
        shade = color(k)
        for r in range(2):
            start = x+r*330
            end = 410 + (2*i-1)*5
            px = start*.64+end*.36
            cells += (f'<path d="M{start} 50 L{end} 208" fill="none" stroke="{shade}" '
                      f'stroke-width="3"/>')
            if src+r == col:
                px += (2*i-1)*58
            cells += (f'<rect x="{px-47}" y="89" width="94" height="26" rx="4" fill="{shade}"/>'
                      + label(px, 107, '× '+num(weights[r]), 14, 'white'))
        cells += label(x+165+(2*i-1)*46, 166, f'Тип {k} · строка {j}', 14, shade)
        cells += label(x+165+(2*i-1)*46, 190, num(value), 19, shade)
    for r, val in enumerate([*left[3], right[3][1]]):
        x = 80 + r*330
        cells += label(x, 20, f'x[{col-1+r}] = {num(val)}', 15)
        cells += f'<circle cx="{x}" cy="50" r="8" fill="#163147"/>'
    cells += '<circle cx="410" cy="208" r="10" fill="#163147"/>'
    cells += label(410, 243, f'Σ = {num(left[-1])} + ({num(right[-1])}) = {num(raw)}', 16)
    scale = ' / √2' if norm else ''
    cells += label(410, 274, f'tanh(Σ{scale}) = tanh({num(raw/divisor)}) = {num(output[col])}', 19)
    return (f'<div data-detail="{t}-{col}"' + ('' if (t, col) == (1, 1) else ' hidden') +
            f'><h4>Уровень {t-1} → {t} · колонка {col}</h4>' +
            svg(820, 300, 'Вклады двух соседних плиток', cells) + '</div>')


def example(m, interactive=False):
    err = check(m)
    rows = m['layout']
    changes = sum(x != y for row, init in zip(rows, m['initial_layout'])
                  for x, y in zip(row, init))
    total = sum(map(len, rows))
    text = (f'<p>Сменили тип <strong>{changes} из {total}</strong> размещений. '
            'После поиска они обведены тёмной рамкой. Цвет и число обозначают тип. '
            'Частоты приведены для итоговой карты.</p>' + legend(m) +
            '<details><summary>Начальная карта</summary>' + lattice(m, True) + '</details>' +
            '<h4>Итоговая карта</h4>' + lattice(m, active=interactive))
    if interactive:
        trace = []
        forward(m, m['x'], trace=trace)
        text += ('<div class="trace"><p>Выберите внутреннюю вершину на итоговой карте B. '
                 'Два числа у центрального ребра умножаются на один и тот же вход. '
                 'Вычисления выполнены до округления.</p>' +
                 ''.join(contribution(trace, t, col, m['norm'])
                         for t in range(1, len(rows)+1) for col in range(1, m['width']-1))
                 + '</div>')
    return text + f'<p class="aside">Максимальное |Δ| к экспорту PyTorch на этом входе — {err:.2g}.</p>'
