"""Optional dev throughput study, same 27 models and order as batch one."""
import argparse
import json
from pathlib import Path


def commands(jobs):
    for seed, batches in ((17, (16, 64)), (29, (64, 16)), (43, (16, 64))):
        runs = ["runs/" + k for k, cfg in jobs.items() if cfg["seed"] == seed]
        if len(runs) != 9:
            raise ValueError("Expected nine original models per seed")
        for batch in batches:
            yield ["bench", "--runs", *runs, "--batch", str(batch),
                   "--prompt", "128", "--decode", "32", "--repeat", "8",
                   "--warmup", "2", "--rounds", "10", "--data", "data",
                   "--out", f"batched/b{batch}_{seed}.jsonl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    jobs = json.loads(Path("matrix.json").read_text(encoding="utf-8-sig"))["jobs"]
    planned = list(commands(jobs))
    if args.list:
        print(json.dumps(planned, indent=2))
        return
    from followup import measure
    Path("batched").mkdir(exist_ok=True)
    if any(Path(cmd[-1]).exists() for cmd in planned):
        raise FileExistsError("Preserving previous batched measurements")
    for cmd in planned:
        measure(cmd)
        if not Path(cmd[-1]).is_file() or len(Path(cmd[-1]).read_text().splitlines()) != 90:
            raise RuntimeError(f"Incomplete job: {cmd[-1]}")


if __name__ == "__main__":
    main()
