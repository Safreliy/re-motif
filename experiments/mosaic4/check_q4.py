"""Independent NumPy FP64 retraining check of linear_q4 on a validation task."""
import argparse
from hashlib import sha256
import zipfile
import json
from pathlib import Path
import numpy as np
from audit import manifest, ROOT, require
from data import read


def refit(x, y):
    centered = x - x.mean(0)
    target = np.eye(y.max()+1)[y]
    weights = centered.T @ np.linalg.solve(centered @ centered.T + np.eye(len(x))*(.1*len(x)), target)
    scales = np.maximum(np.abs(weights).max(0),1e-12)/7
    return weights/scales, scales, x.mean(0), target.mean(0)


def evaluate(archive, raw, checkpoint):
    plan = manifest(ROOT / "manifest.json")
    task = plan["tasks"][raw["task"]]
    require(task["split"]==raw["split"]=="validation" and raw["method"]=="linear_q4", "validation only")
    xs, labels = read(archive, "c100")
    def xy(rows):
        indices = np.array(rows).flatten()
        x = xs["train"][indices].reshape(len(indices),-1).astype(np.float64)/127.5-1
        y = np.searchsorted(task["classes"], labels[indices,-1])
        return x,y
    x, y = xy([row[:raw["k"]] for row in task["support"][str(raw["support"])]])
    ratios, scales, mu, b = refit(x, y)
    q = np.rint(ratios).clip(-7,7)
    w = q*scales
    v, labels = xy(task["hold"])
    logits = (v-mu) @ w + b
    pred = logits.argmax(1)
    got = np.array(raw["pred"])
    require((got==labels).sum()==raw["correct"] and len(labels)==raw["n"], "reported count")
    require(sha256(checkpoint.read_bytes()).hexdigest()==raw["sha256"], "checkpoint digest")
    # Inspect only the three tensor storages in the v1 Q4 state dictionary.
    with zipfile.ZipFile(checkpoint) as z:
        prefix = next(k[:-1] for k in z.namelist() if k.endswith("/data/0"))
        q_gpu = np.frombuffer(z.read(prefix+"0"),"i1").reshape(w.shape)
        scale_gpu = np.frombuffer(z.read(prefix+"1"),"<f4")
        bias_gpu = np.frombuffer(z.read(prefix+"2"),"<f4")
    require(abs(q_gpu.astype(int)).max()<=7, "Invalid Q4 range")
    replay = (v @ (q_gpu*scale_gpu) + bias_gpu).argmax(1)
    changed = ratios[q!=q_gpu]
    return dict(checkpoint_sha256=raw["sha256"],
                replay_different=int((replay!=got).sum()),
                changed_codes=len(changed), total_codes=q.size,
                max_distance_to_rounding_boundary=float(np.max(np.abs(changed%1-.5),initial=0)),
                method=raw["method"],task=raw["task"],support=raw["support"],k=raw["k"],
                n=len(labels),fp64_correct=int((pred==labels).sum()),gpu_correct=raw["correct"],
                mismatch_rows=np.flatnonzero(pred!=got).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive,json.loads(args.run.read_text()), args.run.with_suffix(".pt")),indent=2))
