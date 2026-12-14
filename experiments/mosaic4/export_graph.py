"""Independent walk over hard RGB maps. No imports from training.

Addresses in a definition are local. Expanded addresses are absolute within
one spatial tile, replicated at all 64 image positions. Repeated aliases of
an output refer to the same scalar value.
"""
from collections import Counter


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indices(items, stop):
    return (isinstance(items, (tuple, list)) and len(items) and
            all(type(i) is int and 0 <= i < stop for i in items))


def validate(lib, graph, weights):
    """Check all definitions including unused types before traversing."""
    check(weights.ndim == 2, "Invalid weight rank")
    widths = []
    for id_, g in enumerate([*lib, graph]):
        n = g["n"]
        check(type(n) is int and n > 0, "Bad arity")
        if "nodes" not in g:
            check(id_ < len(lib), "Expected a hard map")
            check(n < weights.shape[1], "Too many primitive inputs")
            check(indices(g["addr"], weights.shape[0]), "Invalid parameter row")
            check(len(g["act"]) == len(g["addr"]), "Missing activation")
            widths.append(len(g["addr"]))
            continue
        end = n
        for tid, inputs in g["nodes"]:
            check(type(tid) is int and 0 <= tid < id_, "Forward or recursive type")
            check(indices(inputs, end) and len(inputs) == lib[tid]["n"], "Bad source")
            end += widths[tid]
        check(indices(g["out"], end), "Unbound outputs")
        widths.append(len(g["out"]))


def expand(lib, graph, weights, *, require_all=True):
    """Flat scalar trace with occurrence paths for the interactive atlas."""
    validate(lib, graph, weights)
    n = graph["n"]
    rows, calls, depths = [], [], [0]*n

    def walk(g, path, vals):
        for i, (tid, inputs) in enumerate(g["nodes"]):
            check(len(calls) < 100000, "Trace budget exceeded")
            ports = [vals[k] for k in inputs]
            child = lib[tid]
            call = dict(path=path+[i], type=tid, inputs=ports,
                        layer=1+max(depths[k] for k in ports))
            calls.append(call)
            if "nodes" in child:
                dest = walk(child, call["path"], ports.copy())
            else:
                dest = []
                for addr, act in zip(child["addr"], child["act"]):
                    dest.append(len(depths))
                    depths.append(call["layer"])
                    rows.append(dict(inputs=ports, path=call["path"], type=tid,
                                     act=act, addr=addr))
            call["outputs"] = dest
            vals.extend(dest)
        return [vals[k] for k in g["out"]]

    out = walk(graph, [], list(range(n)))
    live = set(out)
    for k in reversed(range(len(rows))):
        if n+k in live:
            live.update(rows[k]["inputs"])
    missing = sorted(set(range(n))-live)
    if require_all:
        check(not missing, f"Unreachable patch inputs {missing}")
    return dict(n=n, calls=calls, rows=rows, depth=depths, outputs=out,
                unused=sorted(set(range(len(depths)))-live), missing=missing)


def profile(trace, head):
    """Logical MACs for affine operations; no padding, pooling, activations or bias additions."""
    dead = set(trace["unused"])
    n = trace["n"]
    rows = trace["rows"]
    edges = [len(r["inputs"]) for r in rows]
    calls = trace["calls"]
    check(n == 48 and head.shape[0] == 4*len(trace["outputs"])+1,
          "Expected 48 input ports and 2×2 pooled features")
    head_mac = (head.shape[0]-1)*head.shape[1]
    return dict(scalars=len(rows), edges=sum(edges), depth=max(trace["depth"]),
                calls=len(calls), unused=len(dead), missing=len(trace["missing"]),
                types=dict(Counter(c["type"] for c in calls)),
                rows=dict(Counter(r["addr"] for r in rows)),
                mac=64*sum(edges)+head_mac, head_mac=head_mac,
                live_mac=64*sum(e for i, e in enumerate(edges, n) if i not in dead)+head_mac)
