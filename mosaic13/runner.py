"""Run a fixed batch on the isolated host. Restart skips completed jobs."""
import os, sys, json, time, threading, traceback, gc, shutil, datetime
from pathlib import Path

def execute(plan):
    deadline = datetime.datetime.fromisoformat(plan["stop"]).timestamp()
    def guard():
        while time.time() < deadline:
            if shutil.disk_usage(".").free < 6 * 1024**3:
                os._exit(75)
            time.sleep(1)
        os._exit(124)
    threading.Thread(target=guard, daemon=True).start()
    import torch, train
    for name, cfg in plan["jobs"].items():
        out = Path("runs", name)
        log = out/"metrics.jsonl"
        if log.exists() and json.loads(log.read_text().splitlines()[-1])["event"] == "end":
            continue
        if time.time()+plan["reserve_s"] >= deadline:
            break
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        record = dict(name=name, start=time.time())
        try:
            train.run(cfg, Path("data"), out, resume=(out/"last.pt").exists())
            record["ok"] = True
        except Exception:
            record.update(ok=False, error=traceback.format_exc())
            traceback.print_exc()
        record.update(end=time.time(), peak=torch.cuda.max_memory_allocated())
        with open("queue.jsonl", "a") as f:
            print(json.dumps(record), file=f)
        if not record["ok"]:
            break

if __name__ == "__main__":
    execute(json.loads(Path(sys.argv[1]).read_text()))

