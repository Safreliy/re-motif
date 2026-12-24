"""Audit exact and token-window overlap against the locally supplied Olala corpus."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from zipfile import ZipFile


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def ngrams(tokens, n=5):
    return {tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}


def audit(args):
    legacy = json.loads(args.legacy_tokens.read_bytes())
    new = json.loads(args.windows.read_bytes())
    rows = new["windows"]
    compared = {f"historical:{name}": tokens for name, tokens in legacy.items()}
    for path in args.compare:
        reference = json.loads(path.read_bytes())
        for row in reference["windows"]:
            compared[f"{reference['split']}:{row['window_id']}"] = row["tokens"]
    source_hashes = {digest(tokens): name for name, tokens in compared.items()}
    old_grams = {name: ngrams(tokens) for name, tokens in compared.items()}
    old_document_hashes = set()
    with ZipFile(args.previous_results) as archive:
        manifest = json.loads(archive.read("mosaic25/JOINT/results/ab-holdout.json"))
        for document in manifest["selected"]:
            old_document_hashes.add(document["text_sha256"])
            old_document_hashes.add(document["normalized_sha256"])
            old_document_hashes.update(window["text_sha256"] for window in document["windows"])
    seen = set()
    max_overlap = 0.0
    worst = None
    for row in rows:
        digest_id = digest(row["tokens"])
        if digest_id in seen or digest_id in source_hashes or row["doc_id"] in old_document_hashes:
            raise ValueError(f"Exact duplicate for {row['window_id']}")
        seen.add(digest_id)
        available = ngrams(row["tokens"])
        for name, other in old_grams.items():
            overlap = len(available & other) / min(len(available), len(other))
            if overlap > max_overlap:
                max_overlap = overlap
                worst = [row["window_id"], name]
    if max_overlap >= 0.8:
        raise ValueError(f"Historical near-duplicate: {worst}")
    return dict(split=new["split"], source_sha256=new["source_sha256"], windows=len(rows),
                token_legacy_windows=len(legacy), compared_token_windows=len(compared),
                prior_document_and_window_hashes=len(old_document_hashes),
                max_token_5gram_containment=max_overlap, witness_ids=worst,
                threshold=0.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--legacy-tokens", type=Path, required=True)
    parser.add_argument("--previous-results", type=Path, required=True)
    parser.add_argument("--compare", type=Path, action="append", default=[])
    print(json.dumps(audit(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
