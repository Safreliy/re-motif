"""Build one shared training schedule and record all selected passage IDs."""
from collections import defaultdict
import json
import random
import numpy as np
import torch
from torch.nn import functional as F


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def subset(n, limit, seed):
    return sorted(random.Random(seed).sample(range(n), min(n, limit or n)))


def english_targets(queries, teacher):
    """Substitute only paired RU training targets, after mining on the original."""
    ids = {row["id"]:i for i,row in enumerate(queries)}
    ix = []
    for i,row in enumerate(queries):
        j = i
        if row["lang"] == "ru":
            if not row["id"].endswith("-ru"):
                raise ValueError("paired PG ids required")
            j = ids[row["id"][:-2]+"en"]
            if queries[j]["lang"]!="en" or queries[j]["pos"]!=row["pos"]:
                raise ValueError("mismatched paired target")
        ix.append(j)
    return teacher[ix]


def mine(queries, docs, teacher, index, negatives, path):
    """Highest scoring passage per train positive, lexical and dense negatives."""
    pages = defaultdict(list)
    for i, doc in enumerate(docs):
        pages[doc["page"]].append(i)
    rows, targets = [], []
    with path.open("w", encoding="utf-8") as fp:
        for start in range(0, len(queries), 128):
            scores = (teacher[start:start+128] @ index.T).cpu().numpy()
            for q, scores_q in zip(queries[start:start+128], scores):
                def best(page):
                    ix = pages[page]
                    return ix[0] if len(ix) == 1 else ix[int(scores_q[ix].argmax())]

                pos = list(dict.fromkeys(q["pos"]))
                if not pos or not all(p in pages for p in pos):
                    raise ValueError(f"no matching positive for {q['id']}")
                chosen = [best(p) for p in pos]
                seen = set(pos)
                n = len(pos)
                for p in q.get("neg", []):
                    if len(chosen) >= n + negatives // 4:
                        break
                    if p in pages and p not in seen:
                        seen.add(p)
                        chosen.append(best(p))
                k = min(len(scores_q), (negatives + n) * 8)
                ids = np.argpartition(-scores_q, k - 1)[:k]
                for idx in ids[np.argsort(-scores_q[ids])]:
                    if len(chosen) >= n + negatives:
                        break
                    p = docs[idx]["page"]
                    if p not in seen:
                        seen.add(p)
                        chosen.append(int(idx))
                if n == len(chosen):
                    raise ValueError("need at least one negative page")
                rows.append(chosen)
                targets.append(n)
                fp.write(json.dumps(dict(id=q["id"], npos=n,
                                         docs=[docs[j]["id"] for j in chosen])) + "\n")
    width = max(map(len, rows))
    candidates = torch.tensor([v + [-1]*(width-len(v)) for v in rows], device=index.device)
    positive = torch.arange(width, device=index.device)[None, :] < torch.tensor(
        targets, device=index.device)[:, None]
    return candidates, positive


def schedule(lengths, batch, steps, seed):
    rng = random.Random(seed)
    batches = []
    while len(batches) < steps:
        order = list(range(len(lengths)))
        rng.shuffle(order)
        order.sort(key=lambda i: lengths[i] // 16)
        parts = [order[j:j+batch] for j in range(0, len(order), batch)]
        rng.shuffle(parts)
        for rows in parts:
            length = (max(lengths[i] for i in rows) + 7) // 8 * 8
            batches.append((rows, length))
    return batches[:steps]


def batch_rank(q, docs, candidates, positive, pages, scores, temp):
    """Supplement the hard pool with positives from other queries as negatives.

    A different passage of an annotated positive page is never a negative.
    Repeated pages on the negative side use only the first batch occurrence.
    """
    extra = candidates[:, 0]
    extra_pages = pages[extra]
    first = ~(extra_pages[:, None] == extra_pages[None, :]).tril(-1).any(-1)
    duplicate = (pages[candidates.clamp_min(0)][:, :, None] == extra_pages[None,None,:])
    duplicate = (duplicate & positive[:, :, None]).any(1)
    other = (q @ docs[extra].T / temp).masked_fill(duplicate | ~first[None,:], -1e4)
    denom = torch.cat((scores.masked_fill(~positive, -1e4),other), dim=1).logsumexp(-1)
    return (denom - (scores * positive).sum(-1) / positive.sum(-1)).mean()


def smooth_rank(scores, candidates, positive):
    """Pairwise soft ranks against negatives only, log-discounted utility."""
    probability = (scores[:, None, :] - scores[:, :, None]).sigmoid()
    valid = (candidates >= 0) & ~positive
    above = (probability * valid[:,None,:]).sum(-1)
    penalty = 1 - (2 + above).log2().reciprocal()
    return ((penalty * positive).sum(-1) / positive.sum(-1)).mean()


def objective(q, teacher, docs, candidates, positive, kd=.2, anchor=1., temp=.025,
              mode="ce", pages=None, supervised=1.):
    pool = docs[candidates.clamp_min(0)]
    scores = (pool * q[:, None]).sum(-1) / temp
    teacher_scores = (pool * teacher[:, None]).sum(-1) / temp
    scores = scores.masked_fill(candidates < 0, -1e4)
    teacher_scores = teacher_scores.masked_fill(candidates < 0, -1e4)
    logp = scores.log_softmax(-1)
    rank = -((logp * positive).sum(-1) / positive.sum(-1)).mean()
    if mode in ("batch", "hybrid"):
        mixed = batch_rank(q, docs, candidates, positive, pages, scores, temp)
        rank = mixed if mode == "batch" else rank * .5 + mixed
    elif mode == "smooth":
        rank = .25 * rank + 8. * smooth_rank(scores, candidates, positive)
    elif mode != "ce":
        raise ValueError(mode)
    distill = F.kl_div(logp, teacher_scores.softmax(-1), reduction="batchmean")
    drift = 1 - (q * teacher).sum(-1).mean()
    loss = supervised * rank + kd * distill + anchor * drift
    return loss, torch.stack([loss, rank, distill, drift]).detach()
