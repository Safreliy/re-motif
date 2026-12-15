"""Independent byte accounting and dev replay for unpacked bank0 and bank1 archives."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .paired import digest, replay, rows, unique
from .real_a import dev


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def account(mapping, tracked):
    # FP16, 64 intermediate units per paired block, one input bias per unit.
    width, hidden, layers, ffn, total = 64, 1024, 24, 4096, 1135509504
    per = 2 * width * (2 * hidden + 1)
    calls = layers * (ffn // width)
    nonbank = total - calls * per  # includes FFN output biases
    if mapping.get("mode") == "prune" or "unique" not in tracked:
        if tracked["packed"] != total - per * len(mapping["selected"]):
            raise ValueError("inconsistent prune state size")
        return {"deleted": len(mapping["selected"])}
    routes = np.array(mapping["routes"])
    if (routes.shape != (layers, ffn // width) or routes.min() < 0 or routes.max() >= calls
            or not np.issubdtype(routes.dtype, np.integer)):
        raise ValueError("bad FFN address")
    counts = Counter(routes.ravel().tolist())
    local = sum(len(set(r)) for r in routes)
    multiplicities = [0] + [sum(v == i for v in counts.values())
                            for i in range(1, max(counts.values()) + 1)]
    computed = dict(unique=len(counts), calls=calls, bank=per * len(counts),
                    nonbank=nonbank, private=per * multiplicities[1],
                    shared=per * (len(counts) - multiplicities[1]),
                    addresses=2 * calls, original_dense=total,
                    within_layer_repeats=calls - local, cross_layer_repeats=local - len(counts),
                    multiplicities=multiplicities,
                    packed=nonbank + len(counts) * per + calls * 2 + tracked.get("gains", 0))
    for field, value in computed.items():
        if tracked[field] != value:
            raise ValueError(f"{field}: calculated {value} vs recorded {tracked[field]}")
    changed = [[i, int(j)] for i, j in enumerate(routes.ravel()) if i != j]
    return dict(**computed, routed=len(changed),
                across=sum(a // 64 != b // 64 for a, b in changed), changed=changed)


def verify(directory, name, metrics, labels):
    out = {}
    for domain, questions in labels.items():
        path = directory / "ranks" / f"{name}.{domain}.jsonl"
        if digest(path) != metrics[domain]["rank_sha256"]:
            raise ValueError(f"{path}: rank SHA mismatch")
        values = replay(questions, unique(rows(path)))
        ndcg, recall = values.mean(axis=0)
        np.testing.assert_allclose([ndcg, recall], [metrics[domain]["ndcg10"],
                                                   metrics[domain]["recall50"]], atol=1e-7)
        out[domain] = [ndcg, recall]
    return out


def audit(first, second, labels):
    screen, routes, kd, saves = {}, {}, {}, []
    for name, row in read(first / "screen.json").items():
        screen[name] = {domain: [v["ndcg10"], v["recall50"]]
                        for domain, v in row["metrics"].items()}
        if name == "base":
            continue
        mapping = read(first / "maps" / f"{name}.json")
        state = account(mapping, row["storage"])
        if name in ("contiguous_intra_5", "contiguous_inter_5"):
            routes[name] = state
    for seed in (808, 809, 810):
        path = (first if seed == 808 else second) / f"kd{seed}"
        for name, row in read(path / "results.json").items():
            mapping = read(path / "maps" / f"{name}.json")
            account(mapping, row["storage"])
            kd.setdefault(name, {})[seed] = verify(path, name, row["metrics"], labels)
    for path in (first, second / "kd808" / "best"):
        save, reload = read(path / "save.json"), read(path / "reload_dev.json")
        if save["metrics"] != reload["metrics"] or not reload["identical"]:
            raise ValueError(f"{path}: reload inconsistency")
        verify(path, "saved", save["metrics"], labels)
        if (path / "ranks/reload_dev.pg.jsonl").exists():
            verify(path, "reload_dev", reload["metrics"], labels)
        saves.append(save)
    return dict(screen=screen, routes=routes, kd=kd, saves=saves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("pg", type=Path)
    parser.add_argument("fiqa", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.first, args.second, {"pg": unique(rows(args.pg)),
                                                   "fiqa": dev(args.fiqa)}), indent=2))
