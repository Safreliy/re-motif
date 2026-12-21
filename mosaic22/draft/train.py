"""Small, equal-update distillation on supervised open tokens only."""
from collections import Counter
import torch
from torch.nn import functional as F


@torch.no_grad()
def collect(target, examples, clip=128):
    records = []
    counts = Counter()
    for tokens in examples:
        sequence = tokens[:clip]
        if len(sequence) < 3:
            raise ValueError("Too few development tokens")
        _, hidden = target.hidden(sequence, use_cache=False)
        logits = target.head(hidden[1:]).float()
        values, ids = logits.topk(32, dim=-1)
        labels = torch.tensor(sequence[1:], dtype=torch.long, device=hidden.device)
        counts.update(sequence)
        records.append((hidden[:-1], labels, hidden[1:], ids, values))
    return records, counts


def fit(graph, samples, validation, counts, *, seed=2201, checks=(16, 32, 64)):
    if sorted(set(checks)) != list(checks) or not validation:
        raise ValueError("Invalid training schedule")
    optimizer = torch.optim.AdamW(graph.parameters(), lr=3e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    graph.frequent = graph.frequent.new_tensor([token for token, _ in counts.most_common(128)])
    best_loss, best, chosen_step = float("inf"), None, None
    checkpoints = []

    def losses(record):
        prev, token, hidden, candidates, teacher = record
        output = graph.state_step(prev, token)
        pred = graph.score(output, candidates)
        kl = F.kl_div(pred.log_softmax(-1), teacher.softmax(-1), reduction="batchmean")
        mse = F.mse_loss(output.float(), hidden.float()) / hidden.float().square().mean().clamp_min(1e-8)
        return kl, mse

    for step in range(1, checks[-1] + 1):
        choice = int(torch.randint(len(samples), (), generator=generator))
        optimizer.zero_grad(set_to_none=True)
        kl, mse = losses(samples[choice])
        (kl + 0.1 * mse).backward()
        optimizer.step()
        if step in checks:
            with torch.no_grad():
                dev_kl = sum(float(losses(row)[0]) for row in validation) / len(validation)
            checkpoints.append({"step": step, "validation_top32_kl": dev_kl})
            if dev_kl < best_loss:
                chosen_step = step
                best_loss = dev_kl
                best = {k: v.detach().clone() for k, v in graph.state_dict().items()}
    if best is None:
        raise RuntimeError("No finite validation checkpoint")
    graph.load_state_dict(best)
    return {"checkpoints": checkpoints, "selected_step": chosen_step, "updates": checks[-1]}
