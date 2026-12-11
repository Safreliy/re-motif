"""Prepare WikiText-2 raw as three contiguous UTF-8 byte streams.

Install pyarrow, then run python lm_data.py --out data.
No normalization, separator insertion, vocabulary fitting, or shuffling.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET = "https://huggingface.co/datasets/Salesforce/wikitext"
BASE = f"{DATASET}/resolve/{REVISION}/wikitext-2-raw-v1"
SOURCES = {
    "train": ("train", "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),
    "val": ("validation", "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),
    "test": ("test", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
}


def load_rows(source, expected, local):
    import pyarrow.parquet as pq

    filename = f"{source}-00000-of-00001.parquet"
    if local is None:
        with urlopen(f"{BASE}/{filename}", timeout=120) as response:
            raw = response.read()
    else:
        raw = (local / filename).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch for {filename}")
    return pq.read_table(BytesIO(raw), columns=["text"])["text"].to_pylist()


def prepare(out, splits):
    metadata = {
        "dataset": "Salesforce/wikitext/wikitext-2-raw-v1",
        "source": BASE,
        "revision": REVISION,
        "attribution": "Wikipedia contributors, WikiText (Merity et al.), CC BY-SA 3.0",
        "tokenizer": "concatenate text rows verbatim, UTF-8, one uint8 per byte",
        "vocab_size": 256,
        "splits": {},
    }
    streams = {}
    seen_titles, seen_rows = set(), set()
    for name, (source, expected) in SOURCES.items():
        rows = splits[name]
        # Table legends can also begin with " = ". Article headings
        # are surrounded by empty rows in the pinned raw parquet.
        titles = {
            row for i, row in enumerate(rows)
            if 0 < i < len(rows) - 1 and rows[i - 1] == rows[i + 1] == ""
            and row.startswith(" = ") and not row.startswith(" = =")
        }
        if not titles or titles & seen_titles:
            raise ValueError(f"Missing or overlapping article titles in {name}")
        shared = seen_rows.intersection(rows)
        longest = max(map(len, shared), default=0)
        if longest >= 128:
            raise ValueError(f"Repeated long row across splits in {name}")
        seen_titles.update(titles)
        seen_rows.update(rows)
        stream = "".join(rows).encode("utf-8")
        streams[name] = stream
        metadata["splits"][name] = {
            "source_split": source,
            "parquet_sha256": expected,
            "rows": len(rows),
            "distinct_title_lines": len(titles),
            "max_shared_row_chars_with_prior_splits": longest,
            "tokens": len(stream),
            "sha256": sha256(stream).hexdigest(),
        }
    out.mkdir(parents=True, exist_ok=True)
    for name, stream in streams.items():
        (out / f"{name}.bin").write_bytes(stream)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--local", type=Path, help="Directory with original parquet files")
    args = parser.parse_args()
    splits = {k: load_rows(s, digest, args.local) for k, (s, digest) in SOURCES.items()}
    print(json.dumps(prepare(args.out, splits), indent=2))


if __name__ == "__main__":
    main()
