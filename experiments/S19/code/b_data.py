"""B train/dev/eval byte panels with exact complete-grid window overlap checks."""
from hashlib import sha256

import numpy as np

from a_inputs import make_windows
from panel_s19 import load


def disjoint(left, right, domain):
    for column in (0, 1):
        if {row[column] for row in left} & {row[column] for row in right}:
            raise ValueError(f"B {domain} shares a document or chapter across splits")


def build_panels(protocol, final_lock=None):
    domains = protocol["domains"]
    splits = {split: {domain: load(domain, split) for domain in domains}
              for split in ("train", "dev")}
    for domain in domains:
        disjoint(splits["train"][domain], splits["dev"][domain], domain)
    full_dev = {domain: make_windows(splits["dev"][domain]).fingerprints for domain in domains}
    reserved_dev = set().union(*full_dev.values())
    # Keep the exact A WT dev grid. Each profile is scored independently.
    dev = {domain: make_windows(splits["dev"][domain],
                                limit=protocol["windows_per_document_cap"])
           for domain in domains}
    train = {domain: make_windows(splits["train"][domain], exclude=reserved_dev)
             for domain in domains}
    full_train = {domain: make_windows(splits["train"][domain]).fingerprints for domain in domains}
    audit = {
        "train_vs_dev_full_grid": {
            src: {dst: len(full_train[src] & full_dev[dst]) for dst in domains}
            for src in domains},
        "train_vs_dev_after_exclusion": {
            src: {dst: len(train[src].fingerprints & full_dev[dst]) for dst in domains}
            for src in domains},
        "within_domain_train": {domain: train[domain].inventory for domain in domains},
        "within_domain_dev": {domain: dev[domain].inventory for domain in domains},
    }
    if any(count for row in audit["train_vs_dev_after_exclusion"].values() for count in row.values()):
        raise ValueError("B scored dev grid leaked into adaptation train")
    if final_lock is None:
        return train, dev, audit
    lock_path, lock_sha = final_lock
    rows = {domain: load(domain, "eval", lock_path=lock_path, fixed_sha=lock_sha)
            for domain in domains}
    for domain in domains:
        for split in ("train", "dev"):
            disjoint(rows[domain], splits[split][domain], domain)
    full_eval = {domain: make_windows(rows[domain]).fingerprints for domain in domains}
    excluded = reserved_dev | set().union(*full_train.values())
    evaluation = {domain: make_windows(rows[domain], limit=protocol["windows_per_document_cap"],
                                      exclude=excluded) for domain in domains}
    audit["eval_vs_train_full_grid"] = {
        src: {dst: len(full_eval[src] & full_train[dst]) for dst in domains} for src in domains}
    audit["eval_vs_dev_full_grid"] = {
        src: {dst: len(full_eval[src] & full_dev[dst]) for dst in domains} for src in domains}
    audit["eval_vs_any_train_dev_after_exclusion"] = {
        domain: len(evaluation[domain].fingerprints & excluded) for domain in domains}
    if any(audit["eval_vs_any_train_dev_after_exclusion"].values()):
        raise ValueError("B holdout full-grid repeat survived")
    audit["within_domain_eval"] = {domain: evaluation[domain].inventory for domain in domains}
    return train, evaluation, audit


class BatchStream:
    def __init__(self, panel, seed, domain_index, batch_size):
        self.values = panel.values
        self.batch_size = batch_size
        self.rng = np.random.default_rng(np.random.SeedSequence([19, seed, domain_index]))
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = 0
        self.batch_digest = sha256()
        self.seen = set()

    def take(self):
        import torch

        if self.cursor + self.batch_size > len(self.order):
            self.order = self.rng.permutation(len(self.values))
            self.cursor = 0
        indices = self.order[self.cursor:self.cursor + self.batch_size]
        if len(indices) != self.batch_size:
            raise ValueError("B train panel smaller than one batch")
        self.cursor += self.batch_size
        self.seen.update(indices.tolist())
        windows = self.values[indices]
        self.batch_digest.update(windows.tobytes())
        return torch.from_numpy(windows.astype(np.int64))
