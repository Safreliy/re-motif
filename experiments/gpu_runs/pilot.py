"""Time the existing four-occurrence benchmark on CUDA with synthetic episodes."""

import json
import statistics
import time

import torch

from benchmarks.models import accounting, make_model, placement
from nsgraph.training import Episode, train_step


def main():
    torch.manual_seed(601)
    device = torch.device("cuda")
    model = make_model("coherent", 196, 5).to(device)
    graph = placement(601)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    episodes = []
    for _ in range(11):
        support_x = torch.rand(25, 196, device=device)
        query_x = torch.rand(75, 196, device=device)
        support_y = torch.eye(5, device=device).repeat_interleave(5, dim=0)
        query_y = torch.eye(5, device=device).repeat_interleave(15, dim=0)
        episodes.append(Episode(support_x, support_y, query_x, query_y, graph))
    rows = []
    for index, episode in enumerate(episodes):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss = train_step(model, optimizer, [episode], steps=5, lr=0.1, mode="full")
        torch.cuda.synchronize()
        rows.append({
            "update": index,
            "seconds": time.perf_counter() - start,
            "query_mse": loss,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        })
    print(json.dumps({
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "parameters": accounting(model, graph),
        "seed": 601,
        "inner_steps": 5,
        "inner_lr": 0.1,
        "outer_lr": 0.001,
        "median_seconds_after_warmup": statistics.median(row["seconds"] for row in rows[1:]),
        "updates": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
