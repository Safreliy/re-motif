"""Inspect physical role/channel references serialized by the training process."""
from collections import Counter
from html import escape


def check(info, layers=12, d=1024):
    maps, tile, width = info["maps"], info["tile"], info["width"]
    if tile <= 0 or width <= 0 or len(maps) != layers or len(info["counts"]) != 3:
        raise ValueError("dimensions")
    for layer in maps:
        if len(layer)*tile != width or any(len(ref) != 3 for ref in layer):
            raise ValueError("incomplete layer")
    for j, role in enumerate("GUD"):
        counts = Counter(ref[j] for layer in maps for ref in layer)
        n = info["counts"][j]
        if set(counts) != set(range(n)):
            raise ValueError(f"missing or invalid {role} matrix")
        if [counts[i] for i in range(n)] != info["refs"][role]:
            raise ValueError("reference mismatch")
        if max(counts.values()) - min(counts.values()) > 1:
            raise ValueError("unbalanced references")
    if info["expanded_bank"] != layers*width*3*d or info["active_bank"] != sum(info["counts"])*tile*d:
        raise ValueError("bank size")


def render(info, name):
    check(info)
    out = [f'<details><summary>{escape(name)} · ширина {info["width"]} · '
           f'фрагмент {info["tile"]}</summary>']
    out.append('<p>В каждой колонке свой банк. Цифры обозначают индексы матриц от нуля '
               'в порядке каналов. Повтор того же индекса в колонке означает общий вес. '
               'Цвет показывает число обращений за проход.</p>')
    out.append('<div class="scroll"><table class="map"><thead><tr><th>Слой</th>')
    for role in "GUD":
        refs = Counter(info["refs"][role])
        label = " + ".join(f"{n}×{k}" for k,n in sorted(refs.items()))
        out.append(f'<th>{role} · {label}</th>')
    out.append('</tr></thead><tbody>')
    for layer, row in enumerate(info["maps"], 1):
        out.append(f'<tr><th>{layer}</th>')
        for j, role in enumerate("GUD"):
            out.append('<td>')
            for triple in row:
                idx = triple[j]
                uses = info["refs"][role][idx]
                out.append(f'<span class="u{uses}" title="{role}{idx} × {uses}">{idx}</span> ')
            out.append('</td>')
        out.append('</tr>')
    out.append('</tbody></table></div></details>')
    return ''.join(out)
