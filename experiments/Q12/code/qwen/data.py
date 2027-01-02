"""Pinned Q12 domain windows. The train/dev runner has no eval command."""

from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import struct

from mount import sha_file

DOMAINS = ("pg_sql", "pg_ops", "brown")
INDEX_SHA = "b1f107dd5041ade0142ee4e239d160485ac8e2e72f28656d4090d730df439100"
SUMS_SHA = "91ff8dc1a965bc98e3e6d8d81335142b64e8e47427bf3b435df1272849be6d3c"
SPAN = 129
STRIDE = 128
TOKEN_BYTES = struct.Struct("<129I")
GRAM = 16
BASE = 1000003
MASK = (1 << 64) - 1
REMOVE = pow(BASE, GRAM - 1, MASK + 1)


@dataclass(frozen=True)
class Window:
    group: str
    tokens: tuple[int, ...]

    def packed(self):
        return TOKEN_BYTES.pack(*self.tokens)


def input_hashes(root):
    if sha_file(root / "index.json") != INDEX_SHA or sha_file(root / "SHA256SUMS") != SUMS_SHA:
        raise ValueError("domain manifest pin mismatch")
    return {parts[1]: parts[0] for row in (root / "SHA256SUMS").read_text().splitlines()
            if (parts := row.split())}


def parse_records(stream, tokenizer):
    ids = set()
    for line in stream:
        record = json.loads(line)
        row_id, group, text = (record[k] for k in ("id", "group", "text"))
        if not all(isinstance(x, str) and x for x in (row_id, group, text)) or row_id in ids:
            raise ValueError("invalid domain record")
        ids.add(row_id)
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        yield sha256(group.encode("utf-8")).hexdigest(), tokens


def records(root, name, pins, tokenizer):
    if name not in {f"{domain}.{split}.jsonl.gz" for domain in DOMAINS for split in ("train", "dev")}:
        raise ValueError("train/dev access only")
    path = root / name
    if sha_file(path) != pins[name]:
        raise ValueError("domain file pin mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from parse_records(stream, tokenizer)


def windows(rows):
    return [Window(group, tuple(tokens[start:start + SPAN]))
            for group, tokens in rows for start in range(0, len(tokens) - SPAN + 1, STRIDE)]


def fit_panels(root, tokenizer, seed, limit=16):
    pins = input_hashes(root)
    train = windows(records(root, "pg_sql.train.jsonl.gz", pins, tokenizer))
    if not train:
        raise ValueError("empty registered Q12 C training panel")
    development = {}
    for domain in DOMAINS:
        counts = {}
        all_windows = windows(records(root, f"{domain}.dev.jsonl.gz", pins, tokenizer))
        development[domain] = []
        for window in all_windows:
            count = counts.get(window.group, 0)
            if count < limit:
                development[domain].append(window)
                counts[window.group] = count + 1
        if not development[domain]:
            raise ValueError("empty Q12 C dev panel")
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    return [train[i] for i in order], development


def panel_digest(panel):
    return sha256(b"".join(w.packed() for w in panel)).hexdigest()


def rolling(tokens):
    if len(tokens) < GRAM:
        return
    value = 0
    for token in tokens[:GRAM]:
        value = (BASE * value + token) & MASK
    yield value
    for lead, tail in zip(tokens, tokens[GRAM:]):
        value = ((value - lead * REMOVE) * BASE + tail) & MASK
        yield value


def screen(panel, exclusion):
    """Conservative 16-token hash filter with counts before and after by group."""
    before, after, kept = {}, {}, []
    for window in panel:
        group = window.group
        before[group] = before.get(group, 0) + 1
        if any(code in exclusion for code in rolling(window.tokens)):
            continue
        kept.append(window)
        after[group] = after.get(group, 0) + 1
    if not before or set(before) != set(after):
        raise ValueError("overlap filter empties a registered evaluation group")
    return kept, {"before": before, "after": after}
