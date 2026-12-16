"""Extract actual FFN motifs, check lossless expansion and propose one new assembly.

Standard library only. Source is the final route tensor, never the planned grammar.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path


def extract(routes, stages):
    """Keep order across stages and multiplicity within each unordered sum."""
    if not routes or stages < 1 or not routes[0] or len(routes[0]) % stages:
        raise ValueError("Empty graph or uneven stages")
    width = len(routes[0]) // stages
    parallel, chains, layers, pairs = {}, {}, [], {}
    for layer, row in enumerate(routes):
        if len(row) != width*stages or any(type(i) is not int or i < 0 for i in row):
            raise ValueError("Invalid route tensor")
        ids, permutations = [], []
        for stage in range(stages):
            values = row[stage*width:(stage+1)*width]
            order = sorted(range(width), key=values.__getitem__)
            signature = tuple(values[i] for i in order)
            sites = parallel.setdefault(signature, dict(id=len(parallel), blocks=list(signature),
                                                        sites=[]))
            sites["sites"].append([layer, stage])
            ids.append(sites["id"])
            permutations.append(order)
            for pair in sorted(set(combinations(signature, 2))):
                pairs.setdefault(pair, []).append([layer, stage])
        chain = chains.setdefault(tuple(ids), dict(id=len(chains), branches=ids, layers=[]))
        chain["layers"].append(layer)
        layers.append(dict(chain=chain["id"], permutations=permutations))
    return dict(parallel=list(parallel.values()), chains=list(chains.values()), layers=layers,
                repeated_pairs=[dict(blocks=list(p), sites=s) for p,s in pairs.items()
                                if len({k for k,_ in s}) > 1],
                repeated_chains=[c["id"] for c in chains.values()
                                 if len(c["layers"]) > 1 and stages > 1])


def expand(graph):
    rows = []
    for layer in graph["layers"]:
        row = []
        ids = graph["chains"][layer["chain"]]["branches"]
        for branch, order in zip(ids, layer["permutations"], strict=True):
            values = graph["parallel"][branch]["blocks"]
            if sorted(order) != list(range(len(values))):
                raise ValueError("Not a permutation")
            out = [None]*len(values)
            for i, pos in enumerate(order):
                out[pos] = values[i]
            row.extend(out)
        rows.append(row)
    return rows


def selection_only(probe):
    """Exclude all documents outside the preregistered 0..7 before scoring."""
    rows = []
    for row in probe["rows"]:
        docs = [d for d in row["docs"] if d["id"] in range(8)]
        if [d["id"] for d in docs] != list(range(8)):
            raise ValueError("Selection requires exactly one row for each dev ID 0..7")
        n = sum(d["n_tokens"] for d in docs)
        total = math.fsum(d["nll_sum"] for d in docs)
        if n <= 0 or not math.isfinite(total):
            raise ValueError("Invalid selection losses")
        if not rows:
            baseline = total/n
        rows.append(dict(row, docs=docs, n_tokens=n, nll_sum=total, delta_nats=total/n-baseline))
    return dict(probe, rows=rows)


def attach_dev(result, probe):
    """Associate whole-FFN ablations with uses. Never infer a pair-only ablation."""
    if (probe["split"] != "dev" or probe["graph"] != result["source_graph"]
            or any(probe[k] != result[k] for k in ("step", "seed", "data_sha256"))):
        raise ValueError("Mismatched dev probe")
    graph = result["extracted"]
    effects = {}
    sensitivity = []
    docs = None
    for r in probe["rows"]:
        counts = [(d["id"],d["n_tokens"]) for d in r["docs"]]
        n = sum(t for _,t in counts)
        loss = math.fsum(d["nll_sum"] for d in r["docs"])
        if n != r["n_tokens"] or not math.isclose(r["nll_sum"], loss, rel_tol=1e-10):
            raise ValueError("Inconsistent document totals")
        if docs is None:
            if r["op"] != "base":
                raise ValueError("First row must be the baseline")
            docs, base = counts, loss/n
            baseline = [d["nll_sum"] for d in r["docs"]]
        if counts != docs or not math.isclose(loss/n-base, r["delta_nats"], abs_tol=1e-10):
            raise ValueError("Unpaired dev evaluation")
        if r["op"] != "swap_second" and r["routes"] != result["source_graph"]["routes"]:
            raise ValueError("Unexpected routes in ablation")
        key = (r["op"], tuple(r["layers"]))
        if key in effects:
            raise ValueError("Duplicate intervention")
        effects[key] = loss/n-base
        if r["op"] != "base" and len(docs) > 1:
            changes = [d["nll_sum"] - old for d,old in zip(r["docs"], baseline, strict=True)]
            loo = [(math.fsum(changes)-delta)/(n-size) for (_,size),delta in zip(docs,changes)]
            sensitivity.append(dict(op=r["op"], layers=r["layers"],
                                    positive_documents=sum(delta>0 for delta in changes),
                                    leave_one_out_nats=loo))
    drops = [effects["drop", (i,)] for i in range(len(graph["layers"]))]
    for chain in graph["chains"]:
        indices = chain["layers"]
        chain["drop_nats"] = [drops[i] for i in indices]
        group = effects.get(("drop_group", tuple(indices)))
        if group is not None:
            chain["group_nats"] = group
            chain["interaction_nats"] = group-sum(chain["drop_nats"])
    for pair in graph["repeated_pairs"]:
        pair["containing_ffn_drop_nats"] = [drops[i] for i,_ in pair["sites"]]
    result["dev"] = dict(documents=len(docs), doc_ids=[i for i,_ in docs],
                         tokens=sum(t for _,t in docs), tokens_by_document=[t for _,t in docs],
                         sensitivity=sensitivity,
                         base_nll=base, drop_nats=drops,
                         checkpoint_sha256=probe["checkpoint_sha256"],
                         interventions=[dict(op=op, layers=list(pos), delta_nats=delta)
                                        for (op,pos), delta in effects.items()])


def propose(result):
    """Predeclared flat_17 selection. No weights, test metrics or topology search."""
    graph = result["extracted"]
    if result["kind"] != "flat" or result["seed"] != 17 or result["source_graph"]["stages"] != 2:
        raise ValueError("Selection requires flat seed 17")
    if result["dev"]["doc_ids"] != list(range(8)):
        raise ValueError("Selection must use dev IDs 0..7 exclusively")
    rows = expand(graph)
    width = len(rows[0])//2
    ids = [graph["chains"][x["chain"]]["branches"] for x in graph["layers"]]
    candidates = []
    for src, (a,b) in enumerate(ids):
        for dst, (c,d) in enumerate(ids):
            if c != a or d == b:
                continue
            for donor, (e,f) in enumerate(ids):
                if f == b and e != a:
                    candidates.append((src, dst, donor))
    if not candidates:
        raise ValueError("No chain with reusable stages")
    scores = result["dev"]["drop_nats"]
    src, dst, donor = min(candidates, key=lambda x: (-scores[x[0]], x))
    edited = [row[:] for row in rows]
    edited[dst][width:], edited[donor][width:] = rows[donor][width:], rows[dst][width:]
    new_graph = extract(edited, 2)
    if (new_graph["layers"][src]["chain"] != new_graph["layers"][dst]["chain"]
            or list(map(Counter, zip(*edited))) != list(map(Counter, zip(*rows)))):
        raise ValueError("Reuse or frequency check failed")
    return dict(source=src, target=dst, donor=donor, source_drop_nats=scores[src],
                selection_ids=list(range(8)), evaluation_ids=list(range(8,60)),
                tie_break="lexicographically smallest (source, target, donor)",
                scores={i:scores[i] for i,_,_ in candidates},
                candidates=candidates, model_patch=dict(kind="hier", motif_routes=edited),
                flat_control=rows, graph=new_graph)


def analyze(run, probe=None, select=False):
    rows = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    start, end = rows[0], rows[-1]
    if start["event"] != "start" or end["event"] != "end":
        raise ValueError("Expected completed run")
    cfg, source = start["config"], end["graph"]
    kind = cfg["model"]["kind"]
    if kind not in ("hier","flat","shared","independent","random","local","nearby"):
        raise ValueError("Expected a static bank with additive ports")
    routes = end["routes"]
    if routes != source["routes"] or routes != start["routes"] or end["step"] != cfg["steps"]:
        raise ValueError("Graph changed or training incomplete")
    extracted = extract(routes, source.get("stages", 1))
    if expand(extracted) != routes:
        raise ValueError("Lossless expansion failed")
    result = dict(kind=kind, seed=cfg["seed"], step=end["step"], source_graph=source,
                  data_sha256=start["data_sha256"], extracted=extracted)
    if probe:
        values = json.loads(probe.read_text())
        attach_dev(result, selection_only(values) if select else values)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--propose", action="store_true")
    args = parser.parse_args()
    output = analyze(args.run, args.probe, args.propose)
    if args.propose:
        if not args.probe:
            parser.error("--propose requires --probe")
        output["proposal"] = propose(output)
    print(json.dumps(output, indent=2, allow_nan=False))
