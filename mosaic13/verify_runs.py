"""Check every saved model against its final dev result before optional test scoring."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from model import Config, Model
from train import evaluate, read, run


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(name, cfg, data):
    root = Path("runs", name)
    ckpt = root / "last.pt"
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "end"
    final = next(r for r in reversed(rows) if r["event"] == "dev")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert cfg == state["config"] and state["step"] == cfg["steps"] == final["step"]
    assert digest(data / "data.json") == state["data_sha256"]
    model = Model(Config(**dict(cfg["model"], seed=cfg["seed"])))
    model.load_state_dict(state["model"], strict=True)
    model.to("cuda")
    dev = evaluate(model, data, "dev", cfg["batch"], model.cfg.seq,
                   "cuda", cfg.get("bf16", True), cfg.get("dev_docs", 0))
    assert final["n_tokens"] == dev["n_tokens"]
    delta = (dev["nll_sum"] - final["nll_sum"]) / dev["n_tokens"]
    record = dict(name=name, path=ckpt.as_posix(), sha256=digest(ckpt), bytes=ckpt.stat().st_size,
                  dev_ppl=dev["ppl"], delta_per_token=delta, n_tokens=dev["n_tokens"],
                  before=final["nll_sum"], after=dev["nll_sum"],
                  equal_docs=final["docs"] == dev["docs"], checked_epoch=time.time())
    if not math.isfinite(delta) or abs(delta) > 1e-6:
        raise ValueError(record)
    print(name, delta, record["sha256"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    jobs = read(args.plan)["jobs"]
    records = [check(name, cfg, args.data) for name, cfg in jobs.items()]
    for record in records:
        target = Path("runs", record["name"], "reload.json")
        target.write_text(json.dumps(record, indent=2), encoding="utf8")
    if args.test:
        # Seal the exact cohort and dev choice before reading test data.
        entries = {r["name"]: dict(config=jobs[r["name"]], sha256=r["sha256"],
                                   dev_ppl=r["dev_ppl"]) for r in records}
        best = min(entries, key=lambda k: entries[k]["dev_ppl"])
        scores = {}
        for key, value in entries.items():
            scores.setdefault(key.rsplit("_", 1)[0], []).append(math.log(value["dev_ppl"]))
        means = {k: math.exp(sum(v)/len(v)) for k, v in scores.items()}
        lock = Path("runs/selection.json")
        selection = dict(plan_sha256=digest(args.plan), jobs=entries,
                         best_checkpoint=best, geometric_dev_ppl=means,
                         best_family=min(means, key=means.get))
        if lock.exists():
            prior = read(lock)
            for key, value in selection.items():
                if value != prior[key]:
                    raise ValueError(f"selection changed: {key}")
        else:
            with lock.open("x", encoding="utf8") as f:
                json.dump(dict(**selection, locked_epoch=time.time()), f, indent=2)
        for name, cfg in jobs.items():
            root = Path("runs", name)
            if (root / "test.jsonl").exists():
                previous = read(root / "test.jsonl")
                assert previous["event"] == "test" and previous["step"] == cfg["steps"]
                continue
            run(cfg, args.data, root, test=True)


if __name__ == "__main__":
    main()
