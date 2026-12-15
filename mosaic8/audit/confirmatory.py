"""Locked paired comparisons, deliberately independent of GPU/transformers.

Each result family is an explicit seed -> path mapping. The lock digest must
come from the public, pre-unlock record, never from a newly recomputed lock.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
import re

import numpy as np

from .bank import read
from .paired import rows, unique, replay, digest, slices

ADDENDUM_HASH = "0d1b4daa0bf39bf2d8816aaddf989ba0e0770d72b8f884e6441c1a27bd39c477"
PROTOCOL_HASH = "6c4af6ef332f2ad3ef6085353e569017de80368faf8358e78052dac10ce342ce"


def lock_record(path, expected):
    if not re.fullmatch("[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError("lock differs from pre-unlock record")
    frozen = read(path)
    if (digest(Path(__file__).with_name("PROTOCOL.md")) != PROTOCOL_HASH or
            frozen["protocol_sha256"] != PROTOCOL_HASH):
        raise ValueError("protocol digest mismatch")
    if not frozen.get("created_utc") or not frozen.get("variants") or not frozen.get("files"):
        raise ValueError("incomplete lock")
    if datetime.fromisoformat(frozen["created_utc"].replace("Z", "+00:00")).utcoffset() != timedelta(0):
        raise ValueError("lock time is not UTC")
    if frozen["model_revision"] != "5617a9f61b028005a4858fdac845db406aefb181":
        raise ValueError("unexpected model revision")
    for group in ("files", "base_files"):
        if not frozen[group] or not all(re.fullmatch("[a-f0-9]{64}", value) for value in frozen[group].values()):
            raise ValueError("invalid locked hash")
    if (digest(Path(__file__).with_name("ADDENDUM.md")) != ADDENDUM_HASH
            or frozen["files"].get("ADDENDUM.md") != ADDENDUM_HASH
            or frozen.get("addendum_sha256") != ADDENDUM_HASH
            or frozen["files"].get("PROTOCOL.md") != PROTOCOL_HASH):
        raise ValueError("secondary hypotheses missing or changed")
    ids = [v["id"] for v in frozen["variants"]]
    if len(set(ids)) != len(ids):
        raise ValueError("ambiguous variant ID")
    for item in frozen["variants"]:
        if set(item["inputs"]) - frozen["files"].keys():
            raise ValueError(f"{item['id']}: inputs omitted from lock")
    return frozen


def examples(labels, control, candidate, limit=4):
    """Deterministic selection by absolute query-level nDCG change, ties by ID."""
    ids = sorted(labels)
    delta = np.mean(candidate, axis=0)[:, 0] - np.mean(control, axis=0)[:, 0]
    result = {}
    for label, sign in (("wins", 1), ("losses", -1)):
        valid = [(float(d), qid) for d, qid in zip(delta, ids) if d * sign > 1e-12]
        result[label] = sorted(valid, key=lambda p: (-sign * p[0], p[1]))[:limit]
    return result


class Cohort:
    """One fixed set of queries, qrels and document IDs across all comparisons."""

    def __init__(self, domain, questions, pages, token=None):
        if domain not in ("pg", "fiqa") or not questions:
            raise ValueError("missing domain or qrels")
        self.domain, self.questions = domain, questions
        self.pages = set(pages)
        self.token = token
        self.scores = {}
        self.files = {}
        self.cache = {}
        self.positions = {}
        self.schedule = {}

    def add(self, name, files, index, rank_hashes=None, metadata=None):
        if name in self.scores or not files:
            raise ValueError(f"duplicate or empty method {name}")
        if len(set(map(str, files))) != len(files):
            raise ValueError(f"{name}: duplicate seed")
        if len({p.resolve() for p in files.values()}) < len(files):
            raise ValueError(f"{name}: cannot use one file for multiple seeds")
        if rank_hashes is not None and rank_hashes.keys() != files.keys():
            raise ValueError(f"{name}: rank hash keys disagree")
        ordered, hashes, by_seed = [], {}, {}
        for seed, path in sorted(files.items(), key=lambda pair: str(pair[0])):
            sha = digest(path)
            if rank_hashes is not None and sha != rank_hashes[seed]:
                raise ValueError(f"checksum mismatch {path}")
            data = unique(rows(path))
            ordered.append(replay(self.questions, data, self.pages))
            hashes[str(seed)] = sha
            by_seed[str(seed)] = {
                qid: (row["ranked"][0], min((i + 1 for i, doc in enumerate(row["ranked"][:50])
                                             if doc in self.questions[qid]["pos"]), default=None))
                for qid, row in data.items()}
        self.scores[name] = np.stack(ordered)
        self.files[name] = dict(index=index, ranks=hashes, metadata=metadata)
        self.positions[name] = by_seed
        self.schedule[name] = tuple(hashes)

    def diff(self, candidate, control, *, allow_reindex=False):
        left, right = self.files[control], self.files[candidate]
        if left["index"] != right["index"] and not allow_reindex:
            raise ValueError("different indexes require an explicit cross-index comparison")
        a, b = self.schedule[control], self.schedule[candidate]
        if len(a) > 1 and len(b) > 1 and a != b:
            raise ValueError("unmatched seed sets")
        scores = self.scores[control], self.scores[candidate]
        by_lang = slices(self.domain, self.questions, *scores)
        cases = []
        for direction, selected in examples(self.questions, *scores).items():
            for delta, qid in selected:
                item = {"direction": direction, "qid": qid, "delta": delta,
                        "family": self.questions[qid]["family"],
                        "lang": self.questions[qid]["lang"]}
                for key, name in (("control", control), ("candidate", candidate)):
                    item[key] = {s: values[qid] for s, values in self.positions[name].items()}
                cases.append(item)
        key = f"{candidate} vs {control}"
        self.cache[key] = {"scores": by_lang, "examples": cases}
        return by_lang["all"]

    def export(self):
        return {"domain": self.domain, "pages": len(self.pages), "split_sha256": self.token,
                "files": self.files, "comparisons": self.cache}


def threshold(primary, vs_lora, off_domain, domain_bytes, lora_bytes):
    """Plan gate on point estimates, except for the paired superiority interval."""
    if min(domain_bytes, lora_bytes) <= 0:
        raise ValueError("invalid file size")
    checks = {
        "superior": primary["ndcg10"]["ci95"][0] > 0,
        "close_to_lora": vs_lora["ndcg10"]["delta"] >= -.01,
        "small_file": 4 * domain_bytes <= lora_bytes,
        "outside": off_domain["ndcg10"]["delta"] >= -.01,
    }
    return {"criteria": checks, "passed": all(checks.values())}


def run(root, config):
    lock = lock_record(root / config["lock"], config["lock_sha256"])
    variants = {v["id"] for v in lock["variants"]}
    out = {}
    for domain, spec in config["datasets"].items():
        path = root / spec["queries"]
        if digest(path) != spec["queries_sha256"]:
            raise ValueError("query checksum mismatch")
        docs_path = root / spec["docs"]
        if digest(docs_path) != spec["docs_sha256"]:
            raise ValueError("document checksum mismatch")
        if spec["docs_sha256"] != lock["files"][f"data/{domain}/docs.jsonl"]:
            raise ValueError("corpus changed after lock")
        cohort = Cohort(domain, unique(rows(path)), {r["page"] for r in rows(docs_path)}, digest(path))
        for name, entry in spec["runs"].items():
            if entry["variant"] not in variants:
                raise ValueError(f"{name}: variant absent from lock")
            if entry["index"] != lock["files"][f"cache/{domain}/docs.npy"] and not entry.get("reindexed"):
                raise ValueError(f"{name}: unexpected index")
            files = {seed: root / p for seed, p in entry["paths"].items()}
            cohort.add(name, files, entry["index"], entry["hashes"], entry.get("metadata"))
        for pair in spec["comparisons"]:
            cohort.diff(pair["candidate"], pair["control"], allow_reindex=pair.get("reindex", False))
        out[domain] = cohort.export()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit = run(args.root, read(args.config))
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
