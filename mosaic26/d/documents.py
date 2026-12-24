"""Tokenize document-bound WikiText prefixes for Olala without network access."""
import argparse
import hashlib
import json
from pathlib import Path

TOKENIZER_SHA = "286ead4e29f85215a29ffc035c2529c635ed2dc390d101c8738ab7bcf8f984b5"
WINDOW_TOKENS = 128
WINDOWS_PER_DOCUMENT = 1


def sha(value):
    return hashlib.sha256(value).hexdigest()


def tokenize(args):
    from tokenizers import Tokenizer

    raw = args.text.read_bytes()
    manifest = args.manifest.read_bytes()
    records = json.loads(manifest)["docs"]
    receipt = json.loads(args.receipt.read_bytes())
    seal = receipt["splits"][args.split]
    if (sha(raw) != seal["sha256"] or sha(manifest) != seal["manifest_sha256"]
            or len(records) != seal["documents"]):
        raise ValueError("Text or manifest differs from the independent seal")
    if args.split == "test":
        if args.approved_selection is None:
            raise ValueError("The selection freeze is required before tokenizing test")
        selection = json.loads(args.approved_selection.read_bytes())
        if selection["test_source_sha256"] != sha(raw) or selection["tokenizer_sha256"] != TOKENIZER_SHA:
            raise ValueError("Test source or tokenizer differs from the selection freeze")
    if sha(args.tokenizer.read_bytes()) != TOKENIZER_SHA:
        raise ValueError("Unpinned Olala tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    seen = set()
    windows = []
    offset = 0
    for doc, length in records:
        prefix = raw[offset:offset+length]
        offset += length
        if doc in seen or sha(prefix) != doc:
            raise ValueError("Duplicate or corrupt WikiText prefix")
        seen.add(doc)
        text = prefix.decode("utf-8", errors="ignore")
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if len(tokens) < WINDOW_TOKENS * WINDOWS_PER_DOCUMENT:
            raise ValueError(f"Short document {doc}")
        for i in range(WINDOWS_PER_DOCUMENT):
            left = i * WINDOW_TOKENS
            windows.append(dict(doc_id=doc, window_id=f"{doc}-{i}", score_from=1,
                                tokens=tokens[left:left+WINDOW_TOKENS]))
    if offset != len(raw):
        raise ValueError("Document boundaries do not cover the sealed text")
    result = dict(protocol=receipt["protocol"], split=args.split, source_sha256=sha(raw),
                  manifest_sha256=sha(manifest), tokenizer_sha256=TOKENIZER_SHA, windows=windows)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "windows"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--split", choices=("cal", "test"), required=True)
    parser.add_argument("--approved-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    tokenize(parser.parse_args())


if __name__ == "__main__":
    main()
