"""Document/chapter-disjoint panels built only from previously open training inputs."""
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

from brown_fit_s18 import fit_documents

ROOT = Path(__file__).resolve().parent
S18_OPEN = Path("data/domain-texts").resolve()
PINNED = {
    "wt_train": "ef2d210fef76d8a5b87f54598eece65306525925c4fa5042983b7d1d6c406be3",
    "pg_train": "a3c4a13ec23e99348f51c723c31d6dabc60bae83ee753afe6eb37e045657a4a8",
}
PROFILES = ("wt", "pg_sql", "pg_ops", "brown")
PG_SQL = frozenset("datatype ddl dml ecpg functions indexes queries sql-commands sql-syntax textsearch triggers tutorial-advanced typeconv views".split())
PG_OPS = frozenset("archive-modules backup charset diskusage high-availability libpq logical-replication managing-databases mvcc performance-tips reference-client reference-server replication-origins runtime-config storage wal".split())


def sha(value):
    return hashlib.sha256(value).hexdigest()


def split_table(domain, groups):
    order = sorted(set(groups), key=lambda group: sha(f"S19/partition-v1/{domain}/{group}".encode("utf-8")))
    held = max(2, len(order) // 8)
    if len(order) < held * 2 + 4:
        raise ValueError(f"Insufficient independent groups in {domain}")
    return {**dict.fromkeys(order[:held], "eval"), **dict.fromkeys(order[held:2 * held], "dev"),
            **dict.fromkeys(order[2 * held:], "train")}


@lru_cache
def source(base):
    index = json.loads((ROOT / "train_roster.json").read_bytes())
    rows = index[base]
    raw = (S18_OPEN / f"{base}.txt.gz").read_bytes()
    if sha(raw) != PINNED[base]:
        raise ValueError(f"Train stream digest mismatch for {base}")
    documents = gzip.decompress(raw).rstrip(b"\n").split(b"\n")
    if len(rows) != len(documents):
        raise ValueError(f"Train roster mismatch for {base}")
    return [(record["key"], record["group"], text) for record, text in zip(rows, documents, strict=True)]


@lru_cache
def grouped(domain):
    if domain == "brown":
        fitting, _ = fit_documents()
        return [(key, key, text) for key, text in fitting]
    if domain == "wt":
        return source("wt_train")
    register = {"pg_sql": PG_SQL, "pg_ops": PG_OPS}
    return [(key, group, text) for key, group, text in source("pg_train") if group in register[domain]]


def load(domain, split, *, fixed_sha=None, lock_path=None):
    if domain not in PROFILES or split not in ("train", "dev", "eval"):
        raise ValueError("Unknown S19 domain or split")
    if split == "eval":
        if not fixed_sha or not lock_path or len(fixed_sha) != 64:
            raise ValueError("S19 eval requires the finalized lock and its SHA")
        frozen = Path(lock_path).read_bytes()
        if sha(frozen) != fixed_sha or json.loads(frozen).get("frozen_for_single_eval") is not True:
            raise ValueError("S19 eval lock mismatch")
    rows = grouped(domain)
    partitions = split_table(domain, [group for _, group, _ in rows])
    selected = [(key, group, text) for key, group, text in rows if partitions[group] == split]
    if len({key for key, _, _ in selected}) != len(selected):
        raise ValueError("Duplicate S19 document identifiers")
    return selected


def measure_inventory():
    inventories = {}
    for domain in PROFILES:
        pairs = [(key, group) for key, group, _ in grouped(domain)]
        indices = split_table(domain, [group for _, group in pairs])
        definitions = {}
        for split in ("train", "dev", "eval"):
            selected = [(key, group) for key, group in pairs if indices[group] == split]
            definitions[split] = {"documents": len(selected), "groups": len({group for _, group in selected}),
                                  "roster_sha256": sha(json.dumps(selected, separators=(",", ":")).encode("utf-8"))}
        inventories[domain] = definitions
    return inventories
