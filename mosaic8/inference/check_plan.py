"""Verify the complete D section of a preview/final lock using no test labels."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(lock, plan_path):
    manifest = json.loads(lock.read_bytes())
    plan = json.loads(plan_path.read_bytes())
    files = manifest["files"]
    expected = {plan_path.name: digest(plan_path)}
    variants = plan.pop("variants")
    if manifest["sections"]["d_selection"] != plan:
        raise ValueError("D metadata differ from the local plan")
    masks, maps = set(), set()
    for variant in variants:
        rows = [v for v in manifest["variants"] if v["id"] == variant["id"]]
        if rows != [variant]:
            raise ValueError(f"Missing or changed {variant['id']}")
        for item in variant["records"]:
            for key, seen in (("mask", masks), ("map", maps)):
                if key in item:
                    path = item[key]
                    if files[path] != item[key+"_sha256"]:
                        raise ValueError(f"Changed artifact {path}")
                    seen.add(path)
            for domain, meta in item["expected_dev"].items():
                for key, path in (("docs", f"data/{domain}/docs.jsonl"),
                                  ("queries", f"data/{domain}/dev.jsonl"),
                                  ("index", f"cache/{domain}/docs.npy")):
                    if files[path] != meta[key+"_sha256"]:
                        raise ValueError(f"Changed input {path}")
    for mask in masks:
        expected[mask] = digest(plan_path.parent/"results"/mask)
    for path, value in expected.items():
        if files[path] != value:
            raise ValueError(f"Local bytes differ for {path}")
    return dict(lock_sha256=digest(lock), plan_sha256=digest(plan_path), variants=len(variants),
                records=sum(len(v["records"]) for v in variants), masks=len(masks), maps=len(maps))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lock", type=Path)
    print(json.dumps(verify(p.parse_args().lock, Path(__file__).with_name("d_selection.json"))))
