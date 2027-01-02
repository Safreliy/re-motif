"""Train/dev preparation using the declared S20 partitions."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from a_base import CONTEXT, panel, sha

DOMAINS = ("wt", "brown", "pg_sql", "pg_ops")
WINDOW = CONTEXT + 1
DEV_PER_DOC = 32


@dataclass
class Pool:
    data: np.ndarray
    positions: np.ndarray
    eligible: int
    duplicates: int
    selected: int

    def take(self, idx):
        return torch.from_numpy(self.data[idx]).long()


def make_pool(rows, prior, *, per_doc_cap=None):
    data, positions = [], []
    eligible, duplicates = 0, 0
    for doc_id, (key, _, raw) in enumerate(rows):
        offsets = range(0, len(raw) - CONTEXT, CONTEXT)
        eligible += len(offsets)
        unique = []
        for start in offsets:
            window = raw[start:start + WINDOW]
            digest = sha(window)
            if digest in prior:
                duplicates += 1
                continue
            prior.add(digest)
            unique.append((start, window))
        if per_doc_cap is not None and len(unique) > per_doc_cap:
            unique.sort(key=lambda item: sha(f"S20/A/dev/{key}/{item[0]}".encode()))
            unique = sorted(unique[:per_doc_cap])
        for start, window in unique:
            data.append(window)
            positions.append((doc_id, start))
    return Pool(np.frombuffer(b"".join(data), dtype=np.uint8).reshape(-1, WINDOW),
                np.array(positions, dtype="<u4"), eligible, duplicates, len(positions))


def prepare_open():
    roster = {}
    prior_docs = defaultdict(list)
    all_keys = set()
    for domain in DOMAINS:
        roster[domain] = {}
        seen_groups = set()
        for part in ("train", "dev"):
            docs = panel.load(domain, part)
            groups = {g for _, g, _ in docs}
            keys = {k for k, _, _ in docs}
            is_pg = domain in panel.PG_TEST
            if len(keys) != len(docs) or all_keys & keys or seen_groups & groups:
                raise ValueError(f"Non-disjoint roster for {domain}/{part}")
            if is_pg and groups & (set(panel.PG_TEST[domain]) | set(panel.Q12_EXCLUDED)):
                raise ValueError(f"Reserved chapter in {domain}/{part}")
            all_keys.update(keys)
            seen_groups.update(groups)
            entries = []
            for key, group, raw in docs:
                digest = sha(raw)
                prior_docs[digest].append((domain, part, key))
                entries.append(dict(key=key, group=group, bytes=len(raw), sha256=digest))
            roster[domain][part] = dict(
                documents=len(entries), groups=sorted(groups), entries=entries,
                source_bytes=sum(row["bytes"] for row in entries),
                roster_sha256=sha(json.dumps(entries, separators=(",", ":")).encode()),
            )
    exact_repeated_documents = [items for items in prior_docs.values() if len(items) > 1]
    return roster, exact_repeated_documents


def setup():
    wt_train = panel.load("wt", "train")
    wt_dev = panel.load("wt", "dev")
    prior = set()
    train = make_pool(wt_train, prior)
    dev = make_pool(wt_dev, prior, per_doc_cap=DEV_PER_DOC)
    if not len(train.data) or not len(dev.data):
        raise ValueError("Empty deduplicated WT train/dev pool")
    return train, dev, wt_dev


@torch.inference_mode()
def evaluate(base, dev, docs):
    per_doc = defaultdict(lambda: [0.0, 0])
    for start in range(0, len(dev.data), 32):
        stop = min(start + 32, len(dev.data))
        z = dev.take(slice(start, stop))
        logits = base.net(z[:, :-1], base.weights)
        nll = F.cross_entropy(logits.flatten(0, 1), z[:, 1:].reshape(-1), reduction="none")
        totals = nll.reshape(len(z), CONTEXT).double().sum(1).tolist()
        for (doc_id, _), total in zip(dev.positions[start:stop], totals, strict=True):
            counters = per_doc[int(doc_id)]
            counters[0] += total
            counters[1] += CONTEXT
    rows = [dict(key=docs[i][0], nll=value[0], targets=value[1]) for i, value in per_doc.items()]
    nll = sum(row["nll"] for row in rows)
    targets = sum(row["targets"] for row in rows)
    return dict(nll=nll, targets=targets, bpb=nll / (targets * math.log(2)), documents=rows)
