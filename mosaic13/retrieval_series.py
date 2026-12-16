"""Frozen retrieval runs with alternating order; log timing and failures."""
import gc
import json
import time
import traceback
from argparse import Namespace
from pathlib import Path

import torch
import retrieval


def run(data=Path("data"), out=Path("retrieval")):
    out.mkdir(exist_ok=True)
    families = ["shared", "dense", "tied", "narrow"]
    for i, seed in enumerate((17, 29, 43)):
        for kind in families[i:] + families[:i]:
            key = f"{kind}{seed}"
            log = out / (key + ".jsonl")
            if log.exists():
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                if rows and rows[-1]["event"] == "test":
                    continue
                raise RuntimeError(f"Partial output {log}; keep original before retrying")
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            rec = dict(name=key, start=time.time(), ok=False)
            try:
                retrieval.run(Namespace(kind=kind, seed=seed, epochs=8, data=data,
                                        out=log, device="cuda", test=True))
                torch.cuda.synchronize()
                rec["ok"] = True
            except Exception:
                rec["error"] = traceback.format_exc()
                raise
            finally:
                rec.update(end=time.time(), peak=torch.cuda.max_memory_allocated())
                with Path("retrieval_queue.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(rec), file=f)


if __name__ == "__main__":
    run()
