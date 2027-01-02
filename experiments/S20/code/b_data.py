"""Open support and development positions for Stage B."""

from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from a_base import CONTEXT, PANEL_REFERENCE, panel, sha
from a_data import make_pool

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "b_protocol.json"
CFG = json.loads(PROTOCOL.read_bytes())
DOMAINS = tuple(CFG["domain_order"])
BATCH = CFG["support"]["batch_size"]

PANEL_PINS = {
    "brown_fit_s18.py": "dbebb186ffd7ab1b78b09d28f724f99e19538f314167bccdb6775c0f0e5985ba",
    "panel_s19.py": "53c6a35430590ddd9d5ec0c6a2e7520ef5da481d4a6a17304a53576d079a7691",
    "train_roster.json": "46a43db76c05cfb564d432965786dd59d06e09d9893f03281abef39176f8cf7e",
}


@lru_cache(maxsize=1)
def check_panel_references():
    for name, expected in PANEL_PINS.items():
        if sha((PANEL_REFERENCE / name).read_bytes()) != expected:
            raise ValueError(f"Open panel reference changed: {name}")
    if Path(panel.s19.__file__).resolve() != PANEL_REFERENCE / "panel_s19.py":
        raise ValueError("Unexpected S19 panel module")


@dataclass
class Support:
    pool: object
    order: np.ndarray
    order_rows: np.ndarray
    roster: list
    dev: object
    dev_rows: list

    def batch(self, step):
        return self.pool.take(self.order[step * BATCH:(step + 1) * BATCH])

    def ledger(self, steps):
        n = steps * BATCH
        ids = self.order[:n]
        return {
            "updates": steps,
            "examples": n,
            "target_bytes": n * CONTEXT,
            "unique_examples": int(len(np.unique(ids))),
            "repeats": n - int(len(np.unique(ids))),
            "effective_passes": n / len(self.pool.data),
            "pool_eligible_windows": self.pool.eligible,
            "pool_exact_duplicates": self.pool.duplicates,
            "pool_windows": self.pool.selected,
            "roster_sha256": sha(json.dumps(self.roster, separators=(",", ":")).encode()),
            "order_sha256": sha(self.order_rows[:n].tobytes()),
            "batch_sha256": sha(self.pool.data[ids].tobytes()),
        }


def support(domain, seed, max_steps=None):
    check_panel_references()
    prior = set()
    train_rows, dev_rows = (panel.load(domain, part) for part in ("train", "dev"))
    if {group for _, group, _ in train_rows} & {group for _, group, _ in dev_rows}:
        raise ValueError("Train and dev groups overlap")
    train = make_pool(train_rows, prior)
    dev = make_pool(dev_rows, prior, per_doc_cap=CFG["pilot"]["max_dev_windows_per_document"])
    needed = (max_steps or CFG["support"]["steps"]) * BATCH
    rng = np.random.default_rng(np.random.SeedSequence([20270101, seed, DOMAINS.index(domain)]))
    order = np.concatenate([rng.permutation(len(train.data))
                            for _ in range(math.ceil(needed / len(train.data)))])[:needed]
    roster = [[key, group, len(raw), sha(raw)] for key, group, raw in train_rows]
    return Support(train, order, train.positions[order], roster, dev, dev_rows)


@torch.inference_mode()
def score_pool(predict, pool, id_groups):
    """Aggregate exact NLL sums per retained document on a common positional panel."""
    counts = np.zeros(len(id_groups), dtype=np.int64)
    nll = np.zeros(len(id_groups), dtype=np.float64)
    for start in range(0, len(pool.data), CFG["scoring"]["batch_size"]):
        stop = start + CFG["scoring"]["batch_size"]
        batch = torch.from_numpy(pool.data[start:stop].astype(np.int64))
        logits = predict(batch[:, :-1])
        losses = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="none")
        window_nll = losses.view(len(batch), CONTEXT).double().sum(1).numpy()
        docs = pool.positions[start:stop, 0]
        np.add.at(nll, docs, window_nll)
        np.add.at(counts, docs, CONTEXT)
    return [dict(key=key, group=group, nll=float(total), targets=int(count))
            for (key, group), total, count in zip(id_groups, nll, counts, strict=True)]


def bpb(rows):
    return math.fsum(row["nll"] for row in rows) / (math.log(2) * sum(r["targets"] for r in rows))
