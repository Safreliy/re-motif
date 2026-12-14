"""Cross-check the two independent same-device reruns against the CPU manifest."""
from pathlib import Path
import csv
from hashlib import sha256
import json
from zipfile import ZipFile


def check(root):
    test, rtx = root / "report-test", root / "report-rtx"
    with (test / "manifest.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    primary = [r for r in runs if r["raw_file"] == "t100.jsonl"]
    result = json.loads((rtx / "result.json").read_text())
    plans = rtx / "t100-check.csv"
    assert result["plans"] == sha256(plans.read_bytes()).hexdigest()
    assert result["archive"] == sha256((rtx / "t100-models.zip").read_bytes()).hexdigest()
    assert not result["different"] and result["count"] == len(primary) == 540
    assert sum(int(r["n"]) for r in primary) == result["n"] == 840000
    with plans.open(newline="") as f:
        actual = [tuple(r.values()) for r in csv.DictReader(f)]
    expected = [(r["task"], r["shared_sha"], r["task_sha"], r["official_pred_sha256"])
                for r in primary]
    assert sorted(expected) == sorted(actual)
    changes = json.loads((test / "differences.json").read_text())
    assert len(changes) == sum(int(r["disagree"]) for r in runs)
    changed = {r["task_sha"]: r for r in runs if int(r["disagree"])}
    assert len(changed) == len(changes)
    for c in changes:
        run = changed[c["task_sha"]]
        assert all(str(c[k]) == run[k] for k in ("task","method","seed","support","k"))
        assert c["gpu"] != c["cpu_class"] == c["cpu"]["top"][0]
        assert c["correct_change"] == int(run["correct"]) - int(run["reference_correct"])
        assert c["correct_change"] == (c["cpu_class"] == c["true_class"]) - (c["gpu"] == c["true_class"])
    extra = json.loads((rtx / "extra.json").read_text())
    archive = rtx / "changed.zip"
    assert sha256(archive.read_bytes()).hexdigest() == extra["archive_sha256"]
    outside = {k for k,r in changed.items() if r["raw_file"] != "t100.jsonl"}
    with ZipFile(archive) as z:
        cases = json.loads(z.read("cases.json"))
        assert len(outside) == len(cases) == len(extra["records"])
        for c, e in zip(cases, extra["records"]):
            key = e["task_sha"]
            outside.remove(key)
            row = changed[key]
            d = next(x for x in changes if x["task_sha"] == key)
            assert c["idx"] == [d["rank"]] and e["predictions"] == [d["gpu"]]
            assert e["same"] and e["sha256"] == c["pred_sha"] == row["official_pred_sha256"]
            assert int(row["n"]) == e["n"]
            for kind, name in c["paths"].items():
                assert name == row[kind + "_sha"] + ".nm4" == sha256(z.read(name)).hexdigest() + ".nm4"
    return dict(runs=result["count"]+len(cases), predictions=result["n"]+sum(e["n"] for e in extra["records"]),
                affected=len(changes), delta=sum(c["correct_change"] for c in changes))


if __name__ == "__main__":
    print(check(Path("docs/mosaic4")))
