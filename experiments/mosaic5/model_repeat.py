"""Compare two archived paired source and transfer results, including actual tensors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load(path):
    return torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")


def compare(left, right):
    a, b = load(left), load(right)
    assert a["config"] == b["config"]
    result = dict(left=left.stem, right=right.stem, hard_equal=a["hard"] == b["hard"])
    result["max_abs"] = {k: float((a["state"][k] - v).abs().max()) for k, v in b["state"].items()}
    result["slots"] = int(np.size(a["hard"]["ids"]))
    result["map_diff"] = int(np.sum(np.asarray(a["hard"]["ids"]) != np.asarray(b["hard"]["ids"])))
    if left.with_suffix(".npz").exists():
        with np.load(left.with_suffix(".npz")) as x, np.load(right.with_suffix(".npz")) as y:
            for key in ("example_id", "support_id", "y"):
                np.testing.assert_array_equal(x[key], y[key])
            result["pred_diff"] = int(np.sum(x["pred"] != y["pred"]))
            result["examples"] = int(len(x["pred"]))
    return result


def run(root):
    for family, control in (("grow", "frequency"), ("static", "static")):
        for bank in range(2):
            records = [compare(root / "a07" / f"s_{family}{bank}", root / "a11" / f"s_{control}{bank}")]
            for path in sorted((root / "a07").glob(f"{family}_c*_100_{bank}_*.pt")):
                records.append(compare(path, root / "a11" / path.name.replace(family, control)))
            assert len(records) == 7
            yield dict(family=family, bank=bank, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(list(run(args.root)), allow_nan=False, indent=2))
