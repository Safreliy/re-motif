"""Independently verify trial ranks against raw cosine scores in series A."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .paired import digest


def check(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    scores = np.array(data["base_scores"])
    if scores.shape != (len(data["queries"]), len(data["docs"])):
        raise ValueError("matrix dimensions do not match inputs")
    order = np.argsort(-scores, kind="stable", axis=1)
    if not np.array_equal(order, data["base_rank"]):
        raise ValueError("baseline ranking mismatch")
    out = []
    for trial in data["trials"]:
        current = np.array(trial["scores"])
        layers = np.asarray(trial["layer_max_rms"])
        if current.shape != scores.shape or layers.shape != (24, 2):
            raise ValueError("unexpected dimensions")
        if not np.isfinite(layers).all() or (layers < 0).any():
            raise ValueError("invalid errors")
        ranks = np.argsort(-current, kind="stable", axis=1)
        error = float(abs(scores - current).max())
        changed = int((ranks != order).sum())
        top1 = int((ranks[:, 0] != order[:, 0]).sum())
        if (not np.array_equal(ranks, trial["rank"]) or
                not math.isclose(error, trial["score_max"], abs_tol=1e-12)
                or changed != trial["changed_positions"] or top1 != trial["changed_top1"]):
            raise ValueError("inconsistent ranking or error")
        out.append(dict(width=trial["width"], grouping=trial["grouping"],
                        layer_max=layers[:, 0].max(), worst_layer_rms=layers[:, 1].max(),
                        embedding_max=trial["embedding_max"], min_cos=trial["min_cos"],
                        score_max=error, changed=changed, top1=top1))
    return dict(dtype=data["dtype"], shape=scores.shape, sha256=digest(path), trials=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    print(json.dumps([check(p) for p in parser.parse_args().paths], indent=2))
