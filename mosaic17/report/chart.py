"""Offline time vs dev PPL, scales local to a single comparable cohort."""
from html import escape

from report.evidence import frontier


def pareto(rows):
    edge = frontier(rows)
    x_min, x_max = min(r['seconds'] for r in rows), max(r['seconds'] for r in rows)
    y_min, y_max = min(r['ppl'] for r in rows), max(r['ppl'] for r in rows)

    def coord(row):
        x = 90 + 650 * ((row['seconds']-x_min)/(x_max-x_min) if x_max>x_min else .5)
        y = 290 - 230 * ((row['ppl']-y_min)/(y_max-y_min) if y_max>y_min else .5)
        return x,y

    out = ['<figure><svg viewBox="0 0 820 350" role="img" aria-label="Время обучения и dev PPL, меньше лучше по обеим осям">',
           '<text x="14" y="23">Dev PPL ↓</text><text x="410" y="345" text-anchor="middle">← Секунды обучения</text>']
    for i in range(5):
        f = i/4
        if y_min!=y_max or i==2:
            y = 290-230*f
            out.append(f'<path d="M75,{y} H760" stroke="#dce7e2"/><text x="67" y="{y+5}" text-anchor="end">{y_min+f*(y_max-y_min):.2f}</text>')
        if x_min!=x_max or i==2:
            x = 90+650*f
            out.append(f'<path d="M{x},43 V303" stroke="#dce7e2"/><text x="{x}" y="320" text-anchor="middle">{x_min+f*(x_max-x_min):.1f}</text>')
    points = ' '.join('%.2f,%.2f'%coord(r) for r in edge)
    out.append(f'<polyline points="{points}" fill="none" stroke="#026a61" stroke-width="2"/>')
    occupied = []
    for r in edge + [r for r in rows if r not in edge]:
        x, y = coord(r)
        color = '#026a61' if r in edge else '#ac5932'
        label = escape(r['run'])
        title = f"{label} · {escape(r['variant'])} · {r['seconds']:.2f} с · PPL {r['ppl']:.3f}"
        out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white"><title>{title}</title></circle>')
        length = len(r['run'])*9
        if length < 135:
            for dy in (-9,18,-24,33):
                a, b = min(x+6,810-length), y+dy
                if 31<b<302 and all(b<=v-16 or b>=v+16 or a+length<u or a>u+w for u,v,w in occupied):
                    occupied.append((a,b,length))
                    out.append(f'<text x="{a}" y="{b}">{label}</text>')
                    break
    out.append('</svg><figcaption>Зелёным показаны недоминируемые запуски. Наведите указатель на точку для просмотра значений. Все запуски перечислены в таблице.</figcaption></figure>')
    return ''.join(out)


def gate_chart(points, scale=None):
    """Paired percent changes. Draw zero even when both series have the same sign."""
    from math import floor, ceil
    values = [v for _,a,b in (scale or points) for v in (a,b)]
    low,high = min(-1,floor(min(values))), max(1,ceil(max(values)))
    def y(v):
        return 272-216*(v-low)/(high-low)
    def x(step):
        return 78+step/1024*83
    out = ['<figure><svg viewBox="0 0 820 324" role="img" aria-label="Изменение dev PPL при добавлении множителя по шагам обучения">',
           '<text x="18" y="24">Δ PPL, %</text>']
    for tick in range(low,high+1):
        color = '#bbc9c9' if tick else '#132f39'
        out.append(f'<path d="M66,{y(tick)} H786" stroke="{color}"/><text x="54" y="{y(tick)+5}" text-anchor="end">{tick}</text>')
    for step,_,_ in points:
        out.append(f'<text x="{x(step)}" y="300" text-anchor="middle">{step}</text>')
    for col,name,color,dash in [(1,'narrow','#00685b','none'),(2,'matrix','#a34821','7 4')]:
        coords = ' '.join(f'{x(p[0])},{y(p[col]):.2f}' for p in points)
        start = 400+160*(col-1)
        out.append(f'<path d="M{start},19 h40" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>'
                   f'<text x="{start+50}" y="24">{name}</text>'
                   f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        for p in points:
            out.append(f'<circle cx="{x(p[0])}" cy="{y(p[col])}" r="4" fill="{color}"><title>{name} · {p[0]} · {p[col]:+.3f}%</title></circle>')
    return ''.join(out)+'</svg><figcaption>Шаг обучения по горизонтали. Ниже нуля множитель снижает PPL. Линии соединяют замеры через 1024 шага.</figcaption></figure>'
