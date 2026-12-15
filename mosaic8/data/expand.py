"""Add non-template supervision on reserved train topics without changing train.jsonl."""
import argparse
import re
import unicodedata
from pathlib import Path

from mosaic8.data.prepare import write, rows
from mosaic8.data.pgset import HERE, manual, pairs


def norm(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC",text).casefold())


def prepare(folder):
    train = list(rows(folder/"train.jsonl"))
    manual_ids = {x["id"] for x in manual("train")}
    manual_rows = list(manual("extra"))
    dba_rows = []
    for item in rows(HERE/"dba_train.jsonl"):
        for q in pairs("train",item["family"],item["target"],item["other"],item["ru"],item["en"],"dba"):
            q["question_id"] = item["qid"]
            dba_rows.append(q)
    old_families = {q["family"] for q in train}
    if any(q["family"] not in old_families for q in manual_rows+dba_rows):
        raise ValueError("new family outside original train")
    dev = list(rows(folder/"dev.jsonl"))+list(rows(folder/"diag.jsonl"))
    forbidden = {p for q in dev for p in q["pos"]+q["neg"]}
    docs = {q["page"] for q in rows(folder/"docs.jsonl")}
    all_rows = train+manual_rows+dba_rows
    pages = {p for q in all_rows for p in q["pos"]+q["neg"]}
    if pages & forbidden or pages-docs:
        raise ValueError((pages & forbidden,pages-docs))
    test = list(rows(HERE/"dba_test.jsonl"))
    if set(q["question_id"] for q in dba_rows) & set(q["qid"] for q in test):
        raise ValueError("DBA question overlap")
    keys = [norm(q["text"]) for q in all_rows+dev]+[norm(q[k]) for q in test for k in ["ru","en"]]
    if len(set(keys))!=len(keys) or len(set(q["id"] for q in all_rows))!=len(all_rows):
        raise ValueError("duplicate id or normalized question")
    manual_ids.update(q["id"] for q in manual_rows)
    write(folder/"train2.jsonl",all_rows)
    write(folder/"train2.sources.jsonl",(dict(id=q["id"],family=q["family"],lang=q["lang"],
          source="dba" if "question_id" in q else "manual" if q["id"] in manual_ids else "template")
          for q in all_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/pg"))
    prepare(parser.parse_args().out)
