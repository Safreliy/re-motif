"""Reconstruct lane connectivity and affine budgets independently of tile_graph."""
from html import escape

from .metrics import require

COLORS = {(2, 2): "#9cdbd1", (2, 3): "#ffcb8f", (1, 4): "#bfcaf7", (2, 4): "#e8bada"}


def audit(graph):
    depth, width, dim = (graph[key] for key in ("depth", "width", "dim"))
    types = {t["name"]: t for t in graph["types"]}
    require(len(types) == len(graph["types"]), "Repeated type definition")
    require(set(types) == {p["type"] for p in graph["placements"]}, "Type mismatch")
    for name, t in types.items():
        n = dim * t["w"]
        require(t["parameters"] == t["d"] * n * (n + 1), name)
        require(t["macs"] == t["d"] * n**2, name)
    # Consume each lane in depth order, checking every join.
    lanes = [[] for _ in range(width)]
    for i, p in enumerate(graph["placements"]):
        t = types[p["type"]]
        require((p["d"], p["w"]) == (t["d"], t["w"]), p)
        require(i == p["id"] and len(p["inputs"]) == p["w"], p)
        require(0 <= p["lane"] <= width - p["w"], p)
        for j in range(p["w"]):
            lanes[p["lane"] + j].append((p["level"], p["d"], i, p["inputs"][j]))
    outputs = []
    for lane in lanes:
        end, previous = 0, -1
        for start, length, index, producer in sorted(lane):
            require(start == end and producer == previous and producer < index, lane)
            end, previous = start + length, index
        require(end == depth, lane)
        outputs.append(previous)
    require(outputs == graph["outputs"], "Output ports")
    require(graph["parameters"] == sum(t["parameters"] for t in types.values()), "Parameters")
    require(graph["macs"] == sum(types[p["type"]]["macs"] for p in graph["placements"]), "MAC")


def usage(label, graph):
    for t in graph["types"]:
        ps = [p for p in graph["placements"] if p["type"] == t["name"]]
        coords = " ".join(f'{p["level"]+1}:{p["lane"]+1}-{p["lane"]+p["w"]}' for p in ps)
        yield dict(model=label, **t, uses=len(ps),
                   distinct_levels=len({p["level"] for p in ps}),
                   distinct_lane_starts=len({p["lane"] for p in ps}),
                   level_and_lanes=coords)


def render(path, label, graph):
    depth, width = graph["depth"], graph["width"]
    dx, dy, x0, y0 = 49, 39, 48, 79
    w, h = width * dx + x0 + 20, depth * dy + y0 + 16
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>',
             '<g font-family="DejaVu Sans,sans-serif" fill="#16304a" text-anchor="middle">']

    def text(x, y, value, size=13):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(value))}</text>')

    text(w/2, 25, f'{label} · {depth}×{width} · {len(graph["types"])} тип. · {len(graph["placements"])} вх.', 16)
    text(w/2, 47, "Дорожки →")
    text(24, 68, "↓", 18)
    for col in range(width):
        text(x0 + (col + .5)*dx, y0-10, col+1)
    for row in range(depth):
        text(24, y0 + (row + .5)*dy + 5, row+1)
    for p in graph["placements"]:
        x, y = x0 + p["lane"]*dx, y0 + p["level"]*dy
        tw, th = p["w"]*dx, p["d"]*dy
        color = COLORS[p["d"], p["w"]]
        parts.append(f'<rect x="{x+1}" y="{y+1}" width="{tw-2}" height="{th-2}" '
                     f'rx="4" fill="{color}" stroke="#394e66"/>')
        text(x+tw/2, y+th/2+5, p["type"], 16)
        for offset in range(p["w"]):
            cx = x + (offset+.5)*dx
            parts.append(f'<path d="M{cx-4} {y-2}h8l-4 6Z" fill="#16304a"/>')
    path.write_text("\n".join(parts + ["</g></svg>\n"]), encoding="utf-8")
