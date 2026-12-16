"""Verify dev-only probes, aggregate paired log-PPL contrasts by child."""
import json
import math
from pathlib import Path
from statistics import mean
from evo_pairs import SEEDS, paired
from evo_summary import check, summarize


def analyze(root):
    runs = json.loads((root/"evo_probe.json").read_text())
    check([r["seed"] for r in runs] == list(SEEDS), "seeds")
    metrics = ("prune", "merge", "swap")
    effects = {op: {8: [], 9: []} for op in metrics}
    for r in runs:
        path = root/f"evo_loss_{r['seed']}"/"metrics.jsonl"
        journal = list(map(json.loads, path.read_text().splitlines()))
        edges = summarize(path)["intervention_delta"]
        dev = [x for x in journal if x["event"]=="dev"][-1]
        check(r["split"]=="dev" and r["rule"]=="loss" and r["steps"]==4096 and
              r["lr"]==0.0015 and r["data_sha256"]==journal[0]["data_sha256"], "configuration")
        check(r["baseline"]["docs"] == dev["docs"] and len(dev["docs"]) == 60, "baseline")
        counts = [(d["id"], d["n_tokens"]) for d in dev["docs"]]
        def nll(row):
            check([(d["id"], d["n_tokens"]) for d in row["docs"]] == counts, "documents")
            check(sum(n for i,n in counts) == row["n_tokens"] == 321863, "tokens")
            total = math.fsum(d["nll_sum"] for d in row["docs"])
            value = total / row["n_tokens"]
            check(math.isclose(total,row["nll_sum"]) and math.isclose(math.exp(value),row["ppl"]), "ppl")
            return value
        base = nll(r["baseline"])
        for edge, trial in zip(edges, r["interventions"], strict=True):
            check(all(edge[k] == trial[k] for k in ("step","parent","child","site")), "lineage")
            for op in metrics:
                effects[op][edge["child"]].append(nll(trial[op])-base)
    out = {}
    for op, data in effects.items():
        diff = [a-b for a,b in zip(data[8],data[9])]
        out[op] = {k:dict(nll=values, mean=mean(values), **paired(values))
                   for k,values in {**data,"8_minus_9":diff}.items()}
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(analyze(Path(sys.argv[1])), allow_nan=False, indent=2))
