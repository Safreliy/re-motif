"""Compare the frozen dev replay with runs 268 and 308. Reads summaries only."""
import hashlib
import json
from pathlib import Path
import sys
from .frozen import freeze, receipt_path, sha

KEY = "023a4d2cf0c5faf6992cf497e7da5f42e2e1d940464aa6e9a121d74e284ea19e"


def check(roots, result):
    def path(name):
        return receipt_path(roots, name + ".json")

    def read(name):
        return json.loads(path(name).read_bytes())

    a, b = read("network_dp176"), read("network_domain")
    old = dict(teacher="teacher", bank40="bank40", b7="b7", t4="dp6")
    manifest = freeze(roots, ["bank40", "b7", "t4", "m8"])
    assert result["split"] == "dev" and result["manifest"] == manifest
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == result["frozen_sha256"] == KEY
    variants = manifest["variants"]
    assert variants["bank40"]["banks"] | variants["b7"]["banks"] == a["sha256"]
    assert (a["dp_sha256"], a["dp_calibration_sha256"]) == (variants["t4"]["sha256"], variants["t4"]["metadata"])
    for name in ("t4", "m8"):
        plan = b["domain_plans"][name]
        assert (plan["plan_sha256"], plan["metadata_sha256"]) == (variants[name]["sha256"], variants[name]["metadata"])
    sql = read("sql_dev")
    assert result["sql_sha256"] == sha(path("sql_dev"))
    assert result["tokenizer"] == a["tokenizer"] == b["tokenizer"] == sql["tokenizer"] == manifest["tokenizer"]
    names = set(old) | {"m8"}
    for domain, n in (("pilot", 17), ("prose", 4)):
        d, x, y = (r if domain == "pilot" else r["prose"] for r in (result, a, b))
        assert d["data"] == x["data"] == y["data"] == read(domain)["files"]["dev"]["sha256"]
        assert len(d["rows"]) == n and len({r["id"] for r in d["rows"]}) == n
        assert set(d["summary"]) == names
        for row, rx, ry in zip(d["rows"], x["rows"], y["rows"], strict=True):
            for k in ("id", "domain", "token_sha256"):
                assert row[k] == rx[k] == ry[k], (domain, k)
            assert set(row["metrics"]) == names
            # All runs use metrics.score with ids[1:] and identical 256-token inputs.
            for name, metrics in row["metrics"].items():
                assert metrics["targets"] == 255
                if name in old:
                    assert metrics == rx["metrics"][old[name]], (row["id"], name, 268)
                if name in ry["metrics"]:
                    assert metrics == ry["metrics"][name], (row["id"], name, 308)
        for name in names:
            ref = y["summary"][name] if name == "m8" else x["summary"][old[name]]
            assert d["summary"][name] == ref
    assert len(sql["tasks"]) == 24 and set(result["sql"]) == names
    for name, scores in result["sql"].items():
        if name in old:
            assert scores == a["sql"][old[name]], name
        for task, row in zip(sql["tasks"], scores["rows"], strict=True):
            assert task["choices"] == [357, 417, 351, 414]
            for k in ("id", "db_sha256", "gold", "prompt_sha256", "token_sha256"):
                assert task[k] == row[k], (name, k)
            assert row["correct"] == int(task["gold"] == row["pred"])
        assert scores["correct"] == sum(row["correct"] for row in scores["rows"])
    return {name: scores["correct"] for name, scores in result["sql"].items()}


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:]))
    print(check(roots, json.loads(receipt_path(roots, "network_frozen_dev.json").read_bytes())))
