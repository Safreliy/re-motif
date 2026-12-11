"""Build the WikiText-103 raw byte benchmark. Tested with pyarrow 26.0.1.

python lm_large_data.py --cache scratch/wt103 --out data_large_clean
Only train shard 0 is needed. The last row is truncated to the byte budget.
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CONFIG = "wikitext-103-raw-v1"
SOURCE = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/{CONFIG}"
TRAIN_BYTES = 100_663_296 + 1
# Parquet LFS SHA-256, then SHA-256 of the resulting byte stream.
FILES = {
    "train": ("train-00000-of-00002.parquet",
              "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
              "15d17cf86059f28c31d6fcd044a68450be642a24c0d82f2839c3ede93e8c2e45"),
    "val": ("validation-00000-of-00001.parquet",
            "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
            "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f"),
    "test": ("test-00000-of-00001.parquet",
             "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
             "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"),
}


def fetch(cache, name, expected):
    path = cache / name
    candidate = path
    if not path.exists():
        candidate = path.with_suffix(".part")
        with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=120) as src, candidate.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    digest = hashlib.sha256()
    with candidate.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Invalid SHA-256 for {candidate}")
    if candidate != path:
        candidate.replace(path)
    return path


def rows(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        yield from batch.column(0).to_pylist()


def clean_train(lines, removed):
    # Zero-based [239010, 239066) in the checksum-pinned first shard.
    # This whole article also appears in the official test split.
    for i, line in enumerate(lines):
        if 239010 <= i < 239066:
            removed.append(line)
        else:
            yield line


def encode(lines, limit=None):
    data = bytearray()
    included = []
    for line in lines:
        included.append(line)
        data.extend(line.encode("utf-8"))
        if limit is not None and len(data) >= limit:
            excess = len(data) - limit
            if excess:
                included[-1] = line.encode()[:-excess].decode()
            del data[limit:]
            break
    if limit is not None and len(data) != limit:
        raise ValueError("Insufficient training bytes")
    return data, included


def article_titles(lines):
    # Empty rows distinguish article headings from table legends.
    return {row for i, row in enumerate(lines)
            if 0 < i < len(lines) - 1 and lines[i - 1] == lines[i + 1] == ""
            and row.startswith(" = ") and not row.startswith(" = =")}


def overlap(left, right):
    shared = set(left).intersection(right)
    return {
        "shared_titles": sorted(article_titles(left) & article_titles(right)),
        "distinct_shared_rows": len(shared),
        "max_shared_row_chars": max(map(len, shared), default=0),
        "shared_rows_at_least_128_chars": sum(len(row) >= 128 for row in shared),
    }


def audit(train, removed, val, test):
    report = {
        "rule": "Exclude whole train articles sharing a title or exact row >=128 characters with validation or test.",
        "removed_articles": sorted(article_titles(["", *removed])),
        "removed_rows": len(removed),
        "removed_bytes": len("".join(removed).encode()),
        "removed_vs_val": overlap(["", *removed], val),
        "removed_vs_test": overlap(["", *removed], test),
        "distinct_titles": [len(article_titles(lines)) for lines in (train, val, test)],
    }
    for pair, left, right in (("train_val", train, val), ("train_test", train, test),
                              ("val_test", val, test)):
        stats = overlap(left, right)
        if stats["shared_titles"] or stats["shared_rows_at_least_128_chars"]:
            raise ValueError(f"Split overlap in {pair}: {stats}")
        report[pair] = stats
    return report


def build(cache, out):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    splits = {}
    included = {}
    for split, (name, source_hash, expected) in FILES.items():
        path = fetch(cache, name, source_hash)
        if split == "train":
            removed = []
            data, lines = encode(clean_train(rows(path), removed), TRAIN_BYTES)
        else:
            data, lines = encode(rows(path))
        included[split] = lines
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected output SHA-256 for {split}")
        (out / f"{split}.bin").write_bytes(data)
        splits[split] = dict(source_split=name.split("-")[0], parquet=name,
                             parquet_sha256=source_hash, rows=len(lines),
                             tokens=len(data), sha256=digest)
    report = audit(included["train"], removed, included["val"], included["test"])
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    meta = dict(dataset=f"Salesforce/wikitext/{CONFIG}", source=SOURCE, revision=REVISION,
                attribution="Wikipedia contributors, WikiText (Merity et al.), CC BY-SA 3.0",
                tokenizer="concatenate text rows verbatim, UTF-8, one uint8 per byte",
                selection=f"first {TRAIN_BYTES} training bytes after excluding The Hustler (film) [239010,239066) (zero-based train rows), including partial final row, full validation and test",
                vocab_size=256, splits=splits)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("scratch/wt103"))
    parser.add_argument("--out", type=Path, default=Path("data_large_clean"))
    args = parser.parse_args()
    build(args.cache, args.out)
