"""Tabulate all catalogued compounds, including zero-call rows."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        assert r["correct"] - r["base"] == r["gained"] - r["lost"]
        assert r["calls"] or (r["changed"] == 0 and r["delta_pp"] == 0 and r["rms"] == 0)
        groups[r["bank"], r["kind"], r["usage"]].append(r)
    ret = []
    for b in range(3):
        counts = {r["types"] for r in rows if r["bank"] == b}
        assert len(counts) == 1
        count = counts.pop()
        for kind in range(16, 16 + count):
            for usage in ("direct", "nested"):
                rr = groups[b, kind, usage]
                assert len(rr) == 6 and {(r["task"], r["support"]) for r in rr} == {
                    (task, idx) for task in ("c10", "c11") for idx in range(3)}
                item = dict(bank=b, kind=kind, generation=rr[0]["generation"], usage=usage,
                            **{k:sum(r[k] for r in rr) for k in (
                                "n", "base", "correct", "calls", "changed", "gained", "lost")})
                for task in ("c10", "c11", "both"):
                    subset = [r for r in rr if r["task"] == task or task == "both"]
                    item[task] = 100 * sum(r["gained"] - r["lost"] for r in subset) / sum(r["n"] for r in subset)
                ret.append(item)
    assert 6 * len(ret) == len(rows)
    return ret


if __name__ == "__main__":
    result = summarize([json.loads(x) for x in Path(sys.argv[1]).read_bytes().splitlines()])
    print("bank ID gen usage calls changed gained lost c10 c11 mean")
    for r in result:
        print(*(r[k] for k in ("bank", "kind", "generation", "usage", "calls", "changed", "gained", "lost")),
              *("%.3f" % r[k] for k in ("c10", "c11", "both")))
