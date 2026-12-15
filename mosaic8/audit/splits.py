"""Audit generated query files without using model predictions.

By default reads train/dev only. Pass --after-lock to also inspect released test.
For FiQA the optional --archive checks qid, text and judgments against official TSV.
"""
import argparse
import csv
import io
import itertools
import json
from collections import Counter
from pathlib import Path
import re
import unicodedata
import zipfile

from .paired import digest, rows, unique


def canonical(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"\w+", text))


def compare_splits(domain, records, pages):
    problems, notes, summary = [], [], {}
    seen = {}
    for split, data in records.items():
        languages = Counter()
        seen[split] = {"id": set(), "text": set(), "family": set(), "pos": set(), "neg": set()}
        for q in data:
            qid, phrase = str(q["id"]), canonical(q["text"])
            pos, neg = set(q["pos"]), set(q.get("neg", []))
            if not pos or len(pos) != len(q["pos"]) or pos & neg or not pages.issuperset(pos | neg):
                problems.append([split, "invalid qrels", qid])
            if not phrase or qid in seen[split]["id"]:
                problems.append([split, "missing text or duplicate ID", qid])
            if phrase in seen[split]["text"]:
                notes.append([split, "duplicate normalized text", qid])
            languages[q["lang"]] += 1
            for field, value in (("id", qid), ("text", phrase), ("family", q["family"])):
                seen[split][field].add(value)
            seen[split]["pos"].update(pos)
            seen[split]["neg"].update(neg)
        summary[split] = dict(queries=sum(languages.values()), languages=languages,
                              positive_pages=len(seen[split]["pos"]),
                              families=len(seen[split]["family"]))
    for a, b in itertools.combinations(seen, 2):
        for key in ("id", "text", "pos", "family"):
            overlap = seen[a][key] & seen[b][key]
            if not overlap:
                continue
            critical = key == "id" or domain == "pg" and key != "pos"
            if domain == "pg" and key == "pos" and "diag" not in (a, b):
                critical = True
            (problems if critical else notes).append(
                [a, b, key, len(overlap), sorted(overlap)[:3]])
    for split in seen.keys() - {"train"}:
        overlap = seen["train"]["neg"] & seen[split]["pos"]
        if overlap:
            notes.append(["train negative / positive", split, len(overlap)])
    return {"splits": summary, "problems": problems, "notes": notes}


def verify_fiqa(path, records):
    if digest(path) != "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02":
        raise ValueError("archive hash mismatch")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()

        def file(suffix):
            name, = [n for n in names if n.endswith(suffix)]
            return io.TextIOWrapper(z.open(name), encoding="utf-8-sig")

        with file("/queries.jsonl") as questions:
            original = {str(row["_id"]): row["text"] for row in map(json.loads, questions)}
        for split, data in records.items():
            prepared = unique(data)
            judged = {}
            with file(f"/qrels/{split}.tsv") as tsv:
                for row in csv.DictReader(tsv, delimiter="\t"):
                    if float(row["score"]) > 0:
                        judged.setdefault(row["query-id"], set()).add(row["corpus-id"])
            if judged.keys() != prepared.keys():
                raise ValueError(f"{split}: differences in query IDs")
            for qid, query in prepared.items():
                if judged[qid] != set(query["pos"]) or original[qid].strip() != query["text"].strip():
                    raise ValueError(f"{split}: labels or text changed for {qid}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["pg", "fiqa"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--after-lock", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    splits = ["train", "dev"]
    if args.after_lock:
        splits.append("test")
    if args.domain == "pg":
        splits.append("diag")
    paths = {s: args.directory / f"{s}.jsonl" for s in [*splits, "docs"]}
    if args.after_lock:
        paths["test"] = args.directory / "test.labeled.jsonl"
    records = {s: list(rows(paths[s])) for s in splits}
    docs = unique(rows(paths["docs"]))
    pages = {str(d["page"]) for d in docs.values()}
    summary = compare_splits(args.domain, records, pages)
    if args.archive and args.domain == "fiqa":
        verify_fiqa(args.archive, records)
        summary["verified_official"] = splits
    summary.update(pages=len(pages), documents=len(docs),
                   sha256={s: digest(p) for s, p in paths.items()})
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    if summary["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
