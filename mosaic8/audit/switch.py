"""Independent analysis of the separate B3 pre-test hypothesis."""
import argparse
import json
from pathlib import Path

import numpy as np

from .bank import read
from .paired import digest, replay, unique, rows, compare
from .real_a import dev
from .domains import manifest_check

CHOICE = "739a971e73fa98ca992499b154049b691f79307627fee8ac75cdb8d8ae0fd6d3"


def audit_b3(folder, split, datasets, root=None):
    selection = folder / "selection.json"
    if digest(selection) != CHOICE:
        raise ValueError("B3 variant changed")
    meta = read(selection)
    if meta["bank_sha256"] != read(folder / "deploy/manifest.json")["files"]["bank.pt"]["sha256"]:
        raise ValueError("different bank")
    output = {}
    fixed = np.fromfile(folder / "maps/fixed.u16", dtype="<u2")
    for name, item in meta["maps"].items():
        path = folder / "maps" / item["file"]
        values = np.fromfile(path, dtype="<u2")
        if (path.stat().st_size != 3072 or digest(path) != item["sha256"] or
                values.max() >= meta["storage"]["unique"] or
                np.count_nonzero(values != fixed) != item["changed"]):
            raise ValueError(f"incorrect compact map {name}")
    ranks = root or folder / split
    result = read(ranks / "replay.json")
    baseline = meta["dev_base"] if split=="dev" else read(ranks / "baseline.json")
    if not result["return_identical"] or result["selection"] != CHOICE:
        raise ValueError("B3 replay or selection mismatch")
    for domain, queries in datasets.items():
        scores = {}
        for key in ("base", "fixed", "808", "809", "810", "return"):
            path = ranks / f"{key}.{domain}.jsonl"
            info = baseline[domain] if key == "base" else result["metrics"][key][domain]
            if info["rank_sha256"] != digest(path):
                raise ValueError(f"digest mismatch {path}")
            scores[key] = replay(queries, unique(rows(path)))
            np.testing.assert_allclose(scores[key].mean(0), [info["ndcg10"], info["recall50"]], atol=1e-7)
        if digest(ranks / f"fixed.{domain}.jsonl") != digest(ranks / f"return.{domain}.jsonl"):
            raise ValueError("different ranks on return")
        groups = [queries[q]["family"] if domain == "pg" else q for q in sorted(queries)]
        output[domain] = {key: compare([scores[key]], [scores[str(s)] for s in meta["seeds"]], groups)
                          for key in ("base", "fixed")}
    return dict(selection=CHOICE, rerouted=[meta["maps"][str(s)]["changed"] for s in meta["seeds"]],
                split=split, paired=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pg", type=Path)
    parser.add_argument("fiqa_zip", type=Path)
    args = parser.parse_args()
    manifest_check(args.directory / "switch.manifest.json")
    print(json.dumps(audit_b3(args.directory / "ab/b/switch", "dev",
                              {"pg": unique(rows(args.pg)), "fiqa": dev(args.fiqa_zip)}), indent=2))
