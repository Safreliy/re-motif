"""Build XXVI document holdouts from unused WikiText-103 raw articles."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

SOURCE_SHA = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
PREFIX = 4097
NEAR_THRESHOLD = 0.8
PROTOCOL = "mosaic26-c-wt103-r1"
OLALA_PROTOCOL = "mosaic26-d-wt103-r1"
SPLITS = ("train", "cal", "test")
WORDS = re.compile(r"\w+")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(data):
    text = unicodedata.normalize("NFKC", data.decode("utf8", errors="ignore"))
    return " ".join(text.casefold().split())


def article_stream(path):
    """Match the XXV parser so that old prefixes identify their source articles."""
    lines = []
    for batch in pq.ParquetFile(path).iter_batches(4096, use_threads=False):
        for line in batch.column(0).to_pylist():
            if line.startswith(" = ") and not line.startswith(" = ="):
                if lines:
                    yield lines[0], "".join(lines).encode()
                lines = []
            if line:
                lines.append(line)
    if lines:
        yield lines[0], "".join(lines).encode()


def legacy(root):
    by_sha = {}
    manifest = {}
    for split in SPLITS:
        meta = json.loads((root / (split + ".json")).read_text())
        stream_sha = hashlib.sha256()
        with (root / (split + ".bin")).open("rb") as stream:
            for digest, size in meta["docs"]:
                data = stream.read(size)
                if len(data) != size or sha(data) != digest or digest in by_sha:
                    raise ValueError(f"Invalid or duplicate XXV document in {split}")
                by_sha[digest] = split
                stream_sha.update(data)
            if stream.read(1) or stream_sha.hexdigest() != meta["sha256"]:
                raise ValueError(f"XXV {split} stream SHA mismatch")
        manifest[split] = {
            "sha256": meta["sha256"],
            "documents": len(meta["docs"]),
            "bytes": sum(n for _, n in meta["docs"]),
        }
    return by_sha, manifest


def shingles(data):
    words = WORDS.findall(normalize(data))
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


@dataclass(frozen=True)
class Candidate:
    rank: int
    title: str
    document: bytes
    full_sha: str

    def __lt__(self, other):
        # A max heap retains only the strongest pre-specified ranks.
        return (self.rank, self.full_sha) > (other.rank, other.full_sha)


def collect(path, old, size, protocol):
    known_titles = set()
    seen_titles = set()
    seen_full = set()
    seen_old = set()
    candidates = []
    stats = Counter()
    for title, full in article_stream(path):
        stats["source_articles"] += 1
        if not title.startswith(" = ") or len(full) < PREFIX:
            continue
        title = normalize(title.encode())
        full_sha = sha(full)
        prefix_sha = sha(full[:PREFIX])
        hits = {full_sha, prefix_sha}.intersection(old)
        if hits:
            known_titles.add(title)
            seen_old.update(hits)
            continue
        normalized_sha = sha(normalize(full).encode())
        if title in seen_titles or normalized_sha in seen_full:
            stats["source_exact_duplicates"] += 1
            continue
        seen_titles.add(title)
        seen_full.add(normalized_sha)
        rank = int(sha(f"{protocol}:{normalized_sha}".encode()), 16)
        candidate = Candidate(rank, title, full[:PREFIX], full_sha)
        if len(candidates) < size:
            heapq.heappush(candidates, candidate)
        elif rank < candidates[0].rank:
            heapq.heapreplace(candidates, candidate)
    if seen_old != set(old):
        raise ValueError(f"{len(set(old) - seen_old)} legacy IDs not recovered from parquet")
    ranked = sorted(candidates, key=lambda x: (x.rank, x.full_sha))
    eligible = [row for row in ranked if row.title not in known_titles]
    stats["candidates_after_known_title_exclusion"] = len(eligible)
    return eligible, stats


def overlap(query, index, sizes):
    hits = Counter(other for gram in query for other in index.get(gram, ()))
    for other, shared in hits.items():
        yield other, shared / min(len(query), sizes[other])


def choose(path, old, ranked, count, stats):
    grams = [shingles(row.document) for row in ranked]
    sizes = [len(g) for g in grams]
    index = defaultdict(list)
    for i, query in enumerate(grams):
        for gram in query:
            index[gram].append(i)
    nearest_old = [0.0] * len(ranked)
    compared = set()
    for _, full in article_stream(path):
        hits = {sha(full), sha(full[:PREFIX])}.intersection(old)
        if hits - compared:
            for other, rate in overlap(shingles(full), index, sizes):
                nearest_old[other] = max(nearest_old[other], rate)
            compared.update(hits)
    if compared != set(old):
        raise ValueError("Incomplete legacy near-duplicate scan")
    selected = []
    nearest_new = []
    prefix_ids = set()
    for i, row in enumerate(ranked):
        prefix_id = sha(normalize(row.document).encode())
        if not grams[i] or nearest_old[i] >= NEAR_THRESHOLD or prefix_id in prefix_ids:
            stats["rejected_exact_or_near"] += 1
            continue
        max_new = max((
            len(grams[i] & grams[j]) / min(sizes[i], sizes[j]) for j in selected
        ), default=0.0)
        if max_new >= NEAR_THRESHOLD:
            stats["rejected_exact_or_near"] += 1
            continue
        selected.append(i)
        nearest_new.append(max_new)
        prefix_ids.add(prefix_id)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} documents passed screening, need {count}")
    return [(ranked[i], nearest_old[i], r) for i, r in zip(selected, nearest_new)]


def write_split(out, rows):
    corpus = b"".join(row.document for row, _, _ in rows)
    manifest = {
        "sha256": sha(corpus),
        "docs": [[sha(row.document), len(row.document)] for row, _, _ in rows],
        "provenance": [
            {
                "article_sha256": row.full_sha,
                "title_sha256": sha(row.title.encode()),
                "max_legacy_5gram_containment": old,
                "max_prior_holdout_5gram_containment": new,
            }
            for row, old, new in rows
        ],
    }
    out.with_suffix(".bin").write_bytes(corpus)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"sha256": manifest["sha256"], "manifest_sha256": file_sha(out.with_suffix(".json")),
            "documents": len(rows), "bytes": len(corpus)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--docs", type=int, default=64)
    parser.add_argument("--olala-from", type=Path, help="Exclude the XXVI C holdouts from a separate Olala split")
    parser.add_argument("--cal-only", action="store_true", help="Write only the XXVI C calibration panel")
    args = parser.parse_args()
    if args.docs < 1:
        parser.error("--docs must be positive")
    if args.out.exists():
        parser.error("Use a new output directory")
    if args.cal_only and args.olala_from is not None:
        parser.error("--cal-only supports only the XXVI C byte-LM split")
    source = args.legacy / "train.parquet"
    if file_sha(source) != SOURCE_SHA:
        raise ValueError("WikiText parquet SHA mismatch")
    old, legacy_meta = legacy(args.legacy)
    protocol = PROTOCOL
    if args.olala_from is not None:
        protocol = OLALA_PROTOCOL
        for split in ("cal", "test"):
            path = args.olala_from / f"{split}.json"
            meta = json.loads(path.read_text())
            receipt = json.loads((args.olala_from / "split-receipt.json").read_text())
            if receipt["protocol"] != PROTOCOL or file_sha(path) != receipt["splits"][split]["manifest_sha256"]:
                raise ValueError(f"Unverified XXVI C {split} manifest")
            legacy_meta[f"mosaic26_c_{split}"] = receipt["splits"][split]
            for row in meta["provenance"]:
                digest = row["article_sha256"]
                if digest in old:
                    raise ValueError("A XXVI C article occurs in an excluded split")
                old[digest] = f"mosaic26_c_{split}"
    ranked, stats = collect(source, old, max(256, args.docs * 4), protocol)
    selected = choose(source, old, ranked, args.docs * 2 - int(args.cal_only), stats)
    args.out.mkdir(parents=True, mode=0o700)
    # Alternating ranks prevents one split from occupying only the tail of the rank list.
    names = ("cal",) if args.cal_only else ("cal", "test")
    splits = {name: write_split(args.out / name, selected[i::2])
              for i, name in enumerate(names)}
    receipt = {"protocol": protocol, "source_sha256": SOURCE_SHA, "legacy": legacy_meta,
               "near_threshold": NEAR_THRESHOLD, "stats": dict(stats), "splits": splits}
    (args.out / "split-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
