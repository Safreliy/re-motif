"""Validation-only paired normalization drift and support/validation trade-off."""
import json
import sys
from pathlib import Path

import numpy as np
from audit_splits import require


def audit(root):
    out = {}
    for name in ("grow", "static"):
        for layer in ("full", "fixed", "early", "late"):
            rows = []
            for file in sorted((root / "a08").glob(f"{name}_{layer}_*.json")):
                obs = json.loads(file.read_bytes())
                job = json.loads((root / "a05" / file.name).read_bytes())
                fit, val = obs["support"], obs["validation"]
                require(obs["id"] == job["id"] == file.stem, file)
                require(abs(fit["acc"]-job["train_acc"]) < 1e-6, file)
                require(abs(val["acc"]-job["acc"]) < 1e-6, file)
                rows.append([fit["acc"]*100, val["acc"]*100, fit["ce"], val["ce"],
                             *np.mean(fit["moments"], axis=0),
                             *np.mean(val["moments"], axis=0)])
            require(len(rows) == 6, layer)
            out[name+"_"+layer] = dict(zip(("train", "val", "ce_train", "ce_val",
                "mean_rms_train", "std_rms_train", "mean_rms_val", "std_rms_val"),
                np.mean(rows, axis=0).tolist()))
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
