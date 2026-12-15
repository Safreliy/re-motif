"""Dependency-free, self-contained tables and SVGs for the Russian report."""
from html import escape
from pathlib import Path


def e(value):
    return escape(str(value))


def num(value, digits=4, signed=False):
    if value is None:
        return "—"
    value = float(value)
    if round(value, digits) == 0:
        value = 0.
    v = f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"
    return v.replace(",", " ").replace(".", ",").replace("-", "−")


def table(names, rows):
    head = "".join(f'<th scope="col">{e(s)}</th>' for s in names)
    data = []
    for row in rows:
        if len(row) != len(names):
            raise ValueError(f"width mismatch in {row}")
        data.append("<tr>" + "".join(f"<td>{e(x)}</td>" for x in row) + "</tr>")
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(data)}</tbody></table></div>')


def cards(*stats):
    cells = "".join(f'<div class="stat"><div class="label">{e(k)}</div>'
                    f'<b>{e(x)}</b><small>{e(note)}</small></div>' for k, x, note in stats)
    return f'<div class="stats">{cells}</div>'


def section(anchor, part, title, content):
    return (f'<section id="{e(anchor)}"><div class="part">{e(part)}</div>'
            f'<h2>{e(title)}</h2>{content}</section>')


def fig(title, content, height, caption):
    return (f'<figure><strong>{e(title)}</strong><div class="scroll" tabindex="0">'
            f'<svg role="img" aria-label="{e(title)}" viewBox="0 0 960 {height}" '
            f'font-family="system-ui,sans-serif" font-size="16" fill="#182b35">{content}'
            f'</svg></div><figcaption>{e(caption)}</figcaption></figure>')


def forest(title, values, caption):
    """Rows are tuples of (label, paired difference, lower, upper)."""
    limit = max(.001, *(abs(x) for _, *row in values for x in row)) * 1.05
    height = 42 * len(values) + 54
    pos = lambda x: 482 + 225 * x / limit
    svg = []
    for i in range(-2, 3):
        v = i * limit / 2
        x = pos(v)
        color = "#587488" if not i else "#d4dddf"
        svg.append(f'<path d="M{x} 10V{height-35}" stroke="{color}"/>'
                   f'<text x="{x}" y="{height-9}" text-anchor="middle">{num(v,3)}</text>')
    for i, (label, point, low, high) in enumerate(values):
        y = 26 + 42 * i
        color = "#066456" if low > 0 else "#a23f25" if high < 0 else "#17497c"
        svg.append(f'<text x="0" y="{y+5}">{e(label)}</text>'
                   f'<path d="M{pos(low)} {y}H{pos(high)}" stroke="{color}" stroke-width="4"/>'
                   f'<circle cx="{pos(point)}" cy="{y}" r="7" fill="{color}" stroke="white"/>'
                   f'<text x="955" y="{y+5}" text-anchor="end" font-size="15">'
                   f'{num(point,4,True)} [{num(low)} … {num(high)}]</text>')
    return fig(title, "".join(svg), height, caption)


def cover():
    tiles = []
    for i in range(16):
        for j in range(16):
            tone = ["#71a3ad", "#bdebd9", "#f3c783", "#69a4b8"][(7*i ^ j) % 4]
            opacity = ((i + 1) / 17) ** 2 * (.25 + .65 * ((i*3 + j*5) % 7) / 6)
            tiles.append(f'<rect x="{i*28}" y="{j*28}" width="23" height="23" rx="3" '
                         f'fill="{tone}" opacity="{opacity:.2f}"/>')
    return ('<svg aria-hidden="true" viewBox="0 0 448 448" preserveAspectRatio="xMaxYMid slice">'
            '<g transform="translate(65 -40) rotate(12 224 224)">' + "".join(tiles) + "</g></svg>")


def page(intro, chapters, provenance):
    css = Path(__file__).with_name("layout.css").read_text(encoding="utf8")
    menu = "".join(f'<a href="#{e(anchor)}">{e(name)}</a>' for anchor, name, *_ in chapters)
    body = "".join(section(anchor, part, title, text) for anchor, _, part, title, text in chapters)
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neural Mosaic VIII · BGE-M3 · PostgreSQL и FiQA</title>
<style>{css}</style></head><body>
<header>{cover()}<div><div class="kicker">Neural Mosaic VIII · BGE-M3</div>
<h1>Один банк функций<br><em>для двух доменов</em></h1><p>{e(intro)}</p></div></header>
<nav aria-label="Разделы"><div>{menu}</div></nav>
<main>{body}</main><footer><div>{e(provenance)}</div></footer></body></html>"""
