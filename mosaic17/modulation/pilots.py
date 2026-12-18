"""Aggregate the seven B pilots and matrix control after checking pairing."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from .pairs import summarize


def generate(root, output):
    names = ["matrix"] + ["b_" + s for s in
                          ("layer", "group", "const", "pre", "post", "tilelayer", "tilecall")]
    paths = [root / ("p_" + name) for name in names]
    contrasts = list(summarize(paths))
    if len(contrasts) != 7:
        raise ValueError("missing matched contrasts")
    maps, rows = {}, []
    for name, path in zip(names, paths):
        r = json.loads((path / "result.json").read_text())
        f = json.loads((path / "ffn.json").read_text())
        if (r["seed"] != 170701 or r["step"] != 1024 or r["tokens"] != 8388608 or
                r["variant"].split(":")[-1] != name or
                f["maps"] != maps.setdefault(f["tile"], f["maps"])):
            raise ValueError(path)
        dev = r["dev"]
        ppl = math.exp(dev["nll_sum"] / dev["tokens"])
        row = dict(variant=r["variant"], seed=r["seed"], steps=r["step"],
                   train_seconds=r["seconds"], params=r["params"], tile=f["tile"],
                   dev_tokens=dev["tokens"], dev_ppl=ppl)
        if name != "matrix":
            p = json.loads((path / "probe.json").read_text())
            if sorted(i["layer"] for i in p) != list(range(12)):
                raise ValueError("missing probe layer")
            for key in sorted(p[0].keys() - {"layer", "mode"}):
                row[key] = statistics.mean(i[key] for i in p)
        rows.append(row)
    with (output / "pilots.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "contrasts.jsonl").open("w", encoding="utf-8") as out:
        for row in contrasts:
            print(json.dumps(row, allow_nan=False), file=out)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(__file__).parent)
