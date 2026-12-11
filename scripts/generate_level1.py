from __future__ import annotations

import argparse
import json
from pathlib import Path

from nsgraph.data import build_level1_split_manifest, save_manifest, default_placement_manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/splits/level1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--n-ood", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "seed": args.seed,
        "version": "level1-v1",
        "input_dim": 8,
        "output_dim": 2,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "n_ood_depth": args.n_ood,
        "train_depths": [3, 4, 5, 6],
        "ood_depths": [7, 8, 9, 10],
        "query_size": 256,
        "calibration_size": 256,
    }
    manifest = build_level1_split_manifest(cfg)
    save_manifest(manifest, str(out / "split_manifest.json"))
    pm = default_placement_manifest(q=3, m=32)
    (out / "placement_manifest.json").write_text(json.dumps(pm, indent=2), encoding="utf-8")
    (out / "README.json").write_text(json.dumps({
        "primary_h1_cell": manifest.task_meta["primary_h1_cell"],
        "support_sizes": manifest.task_meta["support_sizes"],
        "eval_steps": manifest.task_meta["eval_steps"],
        "notes": "Fixed manifests. Use same episode index/streams for paired evaluation."
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
