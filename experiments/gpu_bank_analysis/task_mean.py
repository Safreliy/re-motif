"""Score one constant per task, estimated from the SFT targets."""
import argparse
from collections import defaultdict
import json
import math

from nsgraph.data.scaling import RegressionDataset


def evaluate(seed):
    dataset = RegressionDataset("scaled", seed=seed)
    sums = defaultdict(float)
    counts = defaultdict(int)
    for batch in dataset.iter_batches("sft", 256):
        sums[batch.task_id] += batch.y.double().sum().item()
        counts[batch.task_id] += batch.y.numel()

    squared_errors = []
    rows = 0
    for batch in dataset.iter_batches("eval", 256):
        mean = sums[batch.task_id] / counts[batch.task_id]
        squared_errors.append((batch.y.double() - mean).square().sum().item())
        rows += batch.y.numel()
    return {"seed": seed, "mse": math.fsum(squared_errors) / rows,
            "rows": rows, "splits": dataset.summary()["splits"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    for seed in args.seeds:
        print(json.dumps(evaluate(seed), sort_keys=True))
