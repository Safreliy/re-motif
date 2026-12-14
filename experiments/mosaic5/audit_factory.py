"""Independent trial ledger and RNG checks for the two-generation a11 factory."""
import argparse
import json
from pathlib import Path

from audit_splits import require


def generations(logs):
    require([g["generation"] for g in logs] == [1, 2], "generation count")
    defs = []
    summary = []
    for generation, log in enumerate(logs, 1):
        require(log["price"] == 1e-6, "price")
        probes = log["removals"]
        require([r["port"] for r in probes] == list(range(16)), "removal inventory")
        for r in probes:
            require(r["substitute"] != r["port"] and 0 <= r["substitute"] < 16, "probe")
            require(abs(r["ce"]-log["before"]["ce"]-r["delta"]) < 1e-7, "removal delta")
        trials = log["trials"]
        require([t["index"] for t in trials] == list(range(12)), "proposal inventory")
        before = log["before"]
        accepted = []
        total_bits = 0
        for stage in range(3):
            stage_trials = trials[stage*4:stage*4+4]
            for t in stage_trials:
                require(t["stage"] == stage and t["previous"] == before, "stale objective")
                available = 16 + sum(map(len, defs))
                for definition in t["defs"]:
                    require(1 <= len(definition) <= 2, "output count")
                    for output in definition:
                        require(len(output) == 2, "branch count")
                        for child, ports, gain in output:
                            require(0 <= child < available, "cycle or missing predecessor")
                            require(len(ports) == 9 and all(0 <= p < 9 for p in ports), "wiring")
                            require(abs(gain) in (.25, .5, 1), "coefficient")
                    available += len(definition)
                bits = sum(1 + 88*len(d) for d in t["defs"])
                require(bits == t["bits"], "description")
                gain = before["ce"] - t["ce"] - bits * 1e-6
                require(abs(gain - t["gain"]) < 1e-10, "selection gain")
                if generation == 2 and log["growth"]:
                    require(any(child >= 16 for output in t["defs"][-1]
                                for child, _, _ in output), "missing nested proposal")
            best = max(stage_trials, key=lambda t: t["gain"])
            selected = [t for t in stage_trials if t["accepted"]]
            require(selected == ([best] if best["gain"] > 0 else []), "quota or wrong winner")
            if selected:
                accepted.append(best["index"])
                total_bits += best["bits"]
                defs.extend(best["defs"])
                before = dict(ce=best["ce"], acc=best["acc"])
        require(defs == log["definitions"] and accepted == log["accepted"], "ancestry")
        require(before == log["after"], "final score")
        summary.append(dict(accepted=accepted, bits=total_bits,
                            hold_ce_improvement=log["before"]["ce"]-before["ce"],
                            hold_pp=100*(before["acc"]-log["before"]["acc"]),
                            composite_uses=sum(log["uses"][16:]), total=sum(log["uses"])))
    return summary


def rng_test():
    import torch
    from model import Mosaic
    from growth import grow
    torch.set_num_threads(1)
    result = {}
    for key in ("frequency", "removal", "random", "static"):
        torch.manual_seed(54321)
        m = Mosaic(tasks=10, width=8, growth=key != "static")
        x = torch.randn(10, 2, 3, 32, 32)
        y = torch.randint(5, (10, 2))
        state = torch.get_rng_state()
        logs = [grow(m, x, y, generation=i, mode="frequency" if key == "static" else key)
                for i in (1, 2)]
        require(torch.equal(state, torch.get_rng_state()), "factory changed global generator")
        result[key] = generations(logs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rng", action="store_true")
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args()
    out = {"cpu_rng_fixture": rng_test()} if args.rng else {}
    for folder in args.folders:
        rows = {}
        for p in sorted(folder.glob("*.json")):
            job = json.loads(p.read_bytes())
            if job.get("method") == "source":
                rows[p.stem] = generations(job["lineage"])
        require(rows, folder)
        out[folder.name] = rows
    print(json.dumps(out, indent=2))
