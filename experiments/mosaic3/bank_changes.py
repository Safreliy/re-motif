"""Descriptive source-library drift, independent of all query labels and predictions."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(initial,trained):
    bank = np.array(trained["bank"],dtype=np.float64)
    start = np.array(initial["bank"],dtype=np.float64)
    if bank.shape != (16,2) or start.shape != (16,2):
        raise ValueError("Expected K16")
    scale0 = np.linalg.norm(start,axis=1)
    scale = np.linalg.norm(bank,axis=1)
    similarity = (bank*start).sum(1)/(scale*scale0)
    report = dict(rms_start=float(np.sqrt(np.mean(start**2))),
                  rms_final=float(np.sqrt(np.mean(bank**2))),
                  relative_shift=float(np.linalg.norm(bank-start)/np.linalg.norm(start)),
                  sign_flips=float(np.mean(np.signbit(bank)!=np.signbit(start))),
                  angle_degrees=float(np.degrees(np.arccos(similarity.clip(-1,1))).mean()))
    if trained["defs"] is not None:
        a,b = (np.array(v["defs"]) for v in (initial,trained))
        if a.shape!=b.shape or a.shape!=(8,2,2):
            raise ValueError("Expected M8")
        changed = a!=b
        original = {tuple(row) for row in a.reshape(8,4)}
        learned = {tuple(row) for row in b.reshape(8,4)}
        report.update(row_refs_changed=float(changed.mean()),
                      l1_changed=float(changed.any(2).mean()),
                      l2_changed=float(changed.any((1,2)).mean()),
                      l2_retained_any_id=len(original&learned),
                      distinct_initial=len(original),distinct_final=len(learned),
                      cycled_changed=float((b[:,1]!=np.roll(b[:,1],1,axis=0)).any(1).mean()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial",type=Path)
    parser.add_argument("libraries",type=Path)
    args = parser.parse_args()
    initial = json.loads(args.initial.read_text(encoding="utf-8-sig"))
    result = {}
    for method in ("ff","fl","hf","hl"):
        rows = {}
        for seed in range(200,220):
            trained = json.loads((args.libraries/f"main_cifar_{method}_{seed}.json").read_text())
            rows[seed] = compare(initial[str(seed)],trained)
        result[method] = dict(rows=rows,mean={k:float(np.mean([row[k] for row in rows.values()]))
                                              for k in rows[200]})
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
