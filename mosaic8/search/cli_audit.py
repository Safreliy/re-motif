"""Recompute both CLI map choices on dev, optionally verify captured round trips."""
import argparse
import json
import statistics
from pathlib import Path

from mosaic8.search.index import sha


def select(devall):
    data = json.loads(devall.read_text(encoding="utf-8-sig"))
    result = {"devall_sha256": sha(devall), "seed": 81, "domains": {}}
    for domain in ("pg", "fiqa"):
        rows = [r for r in data["dev"] if r["domain"] == domain and r["base"] == "BGE"
                and sorted(m["seed"] for m in r["maps"]) == [81, 82, 83]]
        if len({(r["n_docs"], r["n_dev"]) for r in rows}) != 1:
            raise ValueError(f"{domain}: inconsistent corpus")
        for r in rows:
            if abs(statistics.mean(m["ndcg10"] for m in r["maps"]) - r["ndcg10"]) > 1e-10:
                raise ValueError("inconsistent seed average")
        out = result["domains"][domain] = {"candidates": len(rows)}
        for key in ("practical", "address"):
            winner = max((r for r in rows if key == "practical" or r["role"] == key),
                         key=lambda r: r["ndcg10"])
            m = next(m for m in winner["maps"] if m["seed"] == result["seed"])
            out[key] = dict(path=m["path"], sha256=m["sha256"], mean_ndcg10=winner["ndcg10"],
                            mean_recall50=winner["recall50"])
    return result


def verify(report, plan_path, practical, address):
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    logs = report["logs"] = {}
    for key, path in (("practical", practical), ("address", address)):
        lines = [s for s in path.read_text(encoding="utf-8-sig").splitlines() if s.startswith('{"domain"')]
        if len(lines) != 3 or lines[0] != lines[-1]:
            raise ValueError(f"{key}: expected three queries with identical PG return")
        for domain, line in zip(("pg", "fiqa", "pg"), lines):
            expected = report["domains"][domain][key]
            actual = json.loads(line)
            if (actual["domain"] != domain or actual["map"] != domain or not actual["hits"]
                    or actual["map_sha256"] != expected["sha256"]
                    or plan["paths"][expected["path"]]["sha256"] != expected["sha256"]
                    or actual["index_sha256"] != plan["datasets"][domain]["index"]):
                raise ValueError(f"{key}: unexpected map or index on {domain}")
        logs[key] = dict(file=path.name, sha256=sha(path), pg_return_identical=True)
    report["plan_sha256"] = sha(plan_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devall", type=Path)
    parser.add_argument("--verify", nargs=3, type=Path, metavar=("PLAN", "PRACTICAL", "ADDRESS"))
    args = parser.parse_args()
    report = select(args.devall)
    if args.verify:
        verify(report, *args.verify)
    print(json.dumps(report, indent=2))
