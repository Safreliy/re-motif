"""Start one timed dev run and retain process-local CUDA peak separately."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import torch
import timed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=timed.JOBS)
    args = parser.parse_args()
    record = dict(name=args.job, start=time.time(), ok=False, pid=os.getpid())
    try:
        torch.cuda.reset_peak_memory_stats()
        timed.run(args.job, Path("data"), Path("timed"))
        record["ok"] = True
    except Exception:
        record["error"] = traceback.format_exc()
        raise
    finally:
        record.update(end=time.time(), peak=torch.cuda.max_memory_allocated())
        with Path("timed_queue.jsonl").open("a", encoding="utf8") as handle:
            print(json.dumps(record), file=handle)


if __name__ == "__main__":
    main()
