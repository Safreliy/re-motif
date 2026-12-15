"""Verify a complete train.swap result directory, pairing the same algorithm across domains."""
import argparse
import json
from pathlib import Path

from .bank import read
from .domains import check
from .interaction import compare_maps
from .paired import digest, rows, unique, slices
from .real_a import dev


def load_experiment(path, labels, lock=None):
    metadata = read(path)
    if metadata["split"] == "test" and lock is None:
        raise ValueError("test analysis requires a checked lock")
    cards, hashes, returns = {}, {}, []
    for domain, sources in metadata["data"].items():
        if lock:
            for name, value in sources.items():
                key = name.replace(chr(92), "/")
                if key.endswith("test.labeled.jsonl"):
                    continue
                if lock["files"][key] != value:
                    raise ValueError(f"{name} changed since lock")
    for step, run in metadata["runs"].items():
        identity = (run.get("run"), run.get("stem"), run["map_domain"], run["seed"])
        if lock and run.get("path"):
            key = run["path"].replace(chr(92), "/")
            if lock["files"][key] != run["map_sha256"]:
                raise ValueError(f"map {key} changed since lock")
        values, checksum = {}, {}
        if set(run["results"]) != set(labels):
            raise ValueError(f"{step}: missing domain")
        for domain, info in run["results"].items():
            ranks = path.parent / info["ranks"]
            if digest(ranks) != info["ranks_sha256"]:
                raise ValueError(f"altered ranks {ranks}")
            values[domain] = check(labels[domain], ranks, info)
            checksum[domain] = [info["ranks_sha256"], info["embeddings_sha256"]]
        if run["return_step"] or identity in hashes:
            if hashes.get(identity) != checksum:
                raise ValueError(f"non-identical return at step {step}")
            returns.append(step)
            continue
        cards[identity], hashes[identity] = values, checksum
    if not returns:
        raise ValueError("no verified return")
    return cards, returns


def matched(cards, labels, method="both_contrast"):
    base, = [v for (_, _, domain, _), v in cards.items() if domain == "base"]
    scores = {target: {} for target in labels}
    report = {"domains": {}}
    for target in labels:
        for source in labels:
            scores[target][source] = [
                cards[(f"ce/{source}5r", method, source, s)][target]
                for s in (81, 82, 83)]
        other = "fiqa" if target == "pg" else "pg"
        own, foreign = scores[target][target], scores[target][other]
        report["domains"][target] = {
            "own_foreign": slices(target, labels[target], foreign, own),
            "own_base": slices(target, labels[target], [base[target]], own),
            "foreign_base": slices(target, labels[target], [base[target]], foreign),
        }
    report["interaction"] = compare_maps(labels, scores)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("pg", type=Path)
    parser.add_argument("fiqa_zip", type=Path)
    args = parser.parse_args()
    labels = {"pg": unique(rows(args.pg)), "fiqa": dev(args.fiqa_zip)}
    observations, restored = load_experiment(args.metadata, labels)
    print(json.dumps(dict(results=matched(observations, labels), returns=restored), indent=2))
