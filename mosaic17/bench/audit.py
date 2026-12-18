"""Validate a full benchmark log and regenerate a flat table from raw ABBA samples."""
import csv
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

from .metrics import LIMIT, summarize


def audit(path, supplemental=False):
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    cfg = records[0]
    args = cfg["args"]
    assert cfg["kind"] == "config" and cfg["seed"] == 170704
    assert args["warm"] == 4 and args["iters"] is None
    if not supplemental:
        assert args["blocks"] == 7
        assert args["batches"] == [16, 1] and args["modes"] == ["train", "prefill", "decode"]
        assert args["precisions"] == ["bf16", "fp32"]
        assert args["pairs"] == [["stock+graph", "views+graph"], ["stock", "views+graph"],
                             ["views", "views+graph"], ["views", "pack"], ["pack", "fusion"]]
    checks, peaks, groups = {}, {}, defaultdict(list)
    output = {}
    for r in records[1:]:
        kind = r["kind"]
        if kind in ("end", "time_limit"):
            break
        shape = r["batch"], r["mode"], r["precision"]
        batch, mode, precision = shape
        if kind == "check":
            metrics = r["metrics"]
            assert set(metrics) == ({"logits", "grad", "delta"} if mode == "train" else {"logits"})
            limits = dict(zip(("logits", "grad", "delta"), LIMIT[precision]))
            assert all(m["limit"] == limits[k] for k, m in metrics.items())
            passed = all(0 <= m["relative"] <= limits[k] and math.isfinite(m["max_abs"])
                         for k, m in metrics.items())
            assert passed == r["passed"] and (*shape, r["path"]) not in checks
            checks[(*shape, r["path"])] = passed
            continue
        pair = r["A_path"], r["B_path"]
        key = (*shape, *pair)
        assert key not in output
        eligible = all(checks[batch, mode, p, impl] for p in LIMIT for impl in pair)
        assert eligible == (kind != "excluded")
        if kind == "setup":
            assert r["peak_allocated_bytes"] > 0
            peaks[(*key, r["side"])] = r["peak_allocated_bytes"]
        elif kind == "abba":
            assert r["block"] == len(groups[key])
            for s in r["samples"]:
                n = {"train": 6, "decode": 64, "prefill": 12}[mode]
                count = n * batch * (1 if mode == "decode" else 512)
                assert s["iterations"] == n and s["seconds"] > 0
                assert math.isclose(count/s["seconds"], s["tok_s"], rel_tol=1e-10)
            groups[key].append(r["samples"])
        elif kind == "summary":
            stats = summarize(groups[key])
            assert all(v == r[k] for k, v in stats.items())
            assert r["complete"] == (stats["blocks"] == args["blocks"])
            if not r["complete"]:
                print(f"Incomplete {key}: {stats['blocks']}/{args['blocks']}", file=sys.stderr)
                output[key] = [stats["blocks"]] + [""]*11
                continue
            output[key] = [stats["blocks"], *stats["A"], *stats["B"], *stats["ratio"],
                           peaks[(*key, "A")], peaks[(*key, "B")]]
        else:
            assert kind == "excluded"
            output[key] = [0] + [""]*11
    expected = {(*shape, *pair) for shape in product(args["batches"], args["modes"], args["precisions"])
                for pair in args["pairs"]}
    print(f"{sum(checks.values())}/{len(checks)} checks, {len(output)}/{len(expected)} contrasts",
          file=sys.stderr)
    if records[-1]["kind"] == "end":
        paths = {p for pair in args["pairs"] for p in pair}
        assert set(output) == expected
        assert set(checks) == set(product(args["batches"], args["modes"], LIMIT, paths))
    return output


if __name__ == "__main__":
    table = audit(sys.argv[1], supplemental="--supplemental" in sys.argv[2:])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("batch mode precision A_path B_path blocks A A_lo A_hi B B_lo B_hi "
                    "ratio ratio_lo ratio_hi A_bytes B_bytes".split())
    for key, row in table.items():
        writer.writerow([*key, *row])
