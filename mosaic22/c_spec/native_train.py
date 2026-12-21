"""Bounded sequential J30 continuation distillation and shortlist diagnostics."""
from collections import Counter
import torch

EOS = {248046, 248044}
KS = (1, 2, 3, 4, 8)


@torch.no_grad()
def collect_greedy(target, prompts, anchor_steps=16):
    samples, frequency, observations = [], Counter(), []
    for prompt in prompts:
        prev = target.prefill(prompt[:64])
        anchor = target.ids(prev.logits)[-1]
        rows = []
        frequency.update(prompt[:64])
        for offset in range(anchor_steps):
            if anchor in EOS:
                break
            block = target.forward([anchor], prev.state)
            teacher, ids = block.logits[-1].topk(32)
            next_id = target.ids(block.logits)[-1]
            prior_top = prev.logits[-1].topk(128).indices
            rows.append((prev.hidden[-1].clone(), anchor, block.hidden[-1].clone(), ids, teacher,
                         prior_top.cpu().tolist(), next_id))
            frequency.update((anchor,))
            prev, anchor = block, next_id
        if not rows:
            raise RuntimeError("Zero complete continuation rows in an open training input")
        a, t, h, ids, logits, head, result = zip(*rows, strict=True)
        samples.append((torch.stack(a), torch.tensor(t, device=a[0].device), torch.stack(h),
                        torch.stack(ids), torch.stack(logits)))
        observations.append({"previous_top128": list(head), "next": list(result)})
    return samples, frequency, observations


def shortlist_coverage(rows, train_vocab):
    reports = {}
    frequency = set(train_vocab)
    for k in KS:
        coverage = [[0, 0, 0, 0] for _ in range(k)]
        for row in rows:
            ids = row["next"]
            for start, direct in enumerate(row["previous_top128"]):
                allowed = set(direct) | frequency
                previous_all_present = True
                for offset, token in enumerate(ids[start:start + k]):
                    present = token in allowed
                    observed = coverage[offset]
                    observed[0] += int(present)
                    observed[1] += 1
                    if previous_all_present:
                        observed[2] += int(present)
                        observed[3] += 1
                    previous_all_present &= present
        reports[str(k)] = [
            {"hits": hit, "possible": total, "fraction": hit / total if total else None,
             "conditional_hits": cond_hit, "conditional_possible": cond_total,
             "conditional_fraction": cond_hit / cond_total if cond_total else None}
            for hit, total, cond_hit, cond_total in coverage
        ]
    return reports
