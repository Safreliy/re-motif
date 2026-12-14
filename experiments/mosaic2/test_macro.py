"""Check the optional pilot without invoking the training code or GPU."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics

import numpy as np
import torch

from experiments.mosaic2.motif_macro import Macro, pairs_from_source
from experiments.mosaic2.tasks import data, program_ids, split_hash


def test_macro():
    # Two repeated symbols per row, with a terminal symbol that never starts a pair.
    symbols = torch.arange(16).repeat_interleave(15).reshape(4, 60)
    symbols[:, 14::15] = 15
    assert pairs_from_source(symbols).tolist() == [[15, 15]] + [[i, i] for i in range(15)]
    bank = torch.randn(1, 16, 4, requires_grad=True)
    model = Macro(bank, pairs_from_source(symbols), [33, 66])
    assert list(dict(model.named_parameters())) == ["logits"]
    ids = torch.arange(8).repeat(2, 4)
    expanded = model.expand_indices(ids).reshape(-1, 15)
    assert expanded.tolist() == [[15, 15, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 7]] * 8
    x = torch.randn(2, 7, 16)
    y = model(x)
    torch.testing.assert_close(y, model(x, selection="hard"))
    y.square().sum().backward()
    assert bank.grad is None and model.logits.grad.abs().sum() > 0


def reference(x, y, bank, ids):
    # Independent coordinate loops over the two input and output ports.
    z = x.astype(np.float64)
    for t in range(4):
        sums = np.zeros_like(z)
        for i in range(15):
            a, b, c, d = bank[ids[t * 15 + i]]
            sums[:, i] += a * z[:, i] + b * z[:, i + 1]
            sums[:, i + 1] += c * z[:, i] + d * z[:, i + 1]
        sums[:, 1:-1] /= np.sqrt(2.0)
        z = np.tanh(sums)
    return np.sum((z - y) ** 2) / np.sum(y.astype(np.float64) ** 2)


def dictionary(source, method, seed):
    freq = Counter()
    for ids in source["indices"]:
        for t in range(0, 60, 15):
            freq.update(zip(ids[t : t + 14], ids[t + 1 : t + 15]))
    assert sum(freq.values()) == 1792
    if method == "frequent":
        pairs = sorted(freq, key=lambda ab: (-freq[ab], ab))[:16]
    else:
        pairs = random.Random(81000 + seed).sample(
            [(a, b) for a in range(16) for b in range(16)], 16
        )
    return [list(pair) for pair in pairs], sum(freq[p] for p in pairs)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_logs():
    root = Path("docs/mosaic2")
    folder = root / "raw/macro"
    rows = list(map(json.loads, (folder / "macro.jsonl").read_text().splitlines()))
    assert len(rows) == read(folder / "complete.json")["rows"] == 96
    assert read(folder / "manifest.json")["protocol"].startswith("92a5b2e")
    families = ["local", "remote"]
    inputs = {f: data("val", 16, 0, 32, f) for f in families}
    hashes = {f: split_hash("val", 16, f) for f in families}
    seen, starts, summary = set(), {}, defaultdict(list)
    counts = {}
    errors = []
    for row in rows:
        s, f, m = row["bank_seed"], row["family"], row["method"]
        assert s in [0, 1] and m in ["transfer", "frequent", "random"]
        assert row["phase"] == "val" and row["split_hash"] == hashes[f]
        assert (row["shots"], row["queries"], row["updates"]) == (32, 512, 200)
        i = program_ids("val", f).index(row["program_id"])
        task = i + 8 * families.index(f)
        assert task == row["task"] and (s, m, task) not in seen
        seen.add((s, m, task))
        ck = read(root / row["checkpoint"])
        src = read(root / f"checkpoints/axialA/s{s:03}.json")
        assert src["phase"] == "source" and src["bank"] == ck["bank"]
        seed = int(hashlib.sha256(f"m2/{s}/{row['program_id']}/16/4".encode()).hexdigest()[:8], 16)
        assert ck["map_seeds"][task] == seed == row["map_seed"]
        ids = ck["indices"][task]
        if m != "transfer":
            assert row["map_bits"] == 128 and row["bank_bits"] == 2176
            pairs, count = dictionary(src, m, s)
            assert pairs == ck["pairs"] and len(ids) == 32
            counts[s, m] = count
            assert starts.setdefault(s, ck["initial_indices"]) == ck["initial_indices"]
            flat = []
            for j in range(0, 32, 8):
                for a in ids[j : j + 7]:
                    flat.extend(pairs[a])
                flat.append(ids[j + 7])
            assert flat == ck["expanded"][task]
            ids = flat
        assert len(ids) == 60 and all(0 <= v < 16 for v in ids)
        x, y, q, r = inputs[f]
        hard = reference(q[i], r[i], src["bank"][0], ids)
        train = reference(x[i], y[i], src["bank"][0], ids)
        errors.extend([abs(row["nmse"] - hard), abs(row["train_nmse"] - train)])
        summary[m, f, s].append(hard)
    assert max(errors) < 2e-6
    print("rows", len(seen), "max delta", max(errors), "pair counts", counts)
    for m in ("transfer", "frequent", "random"):
        for f in families:
            a, b = summary[m, f, 0], summary[m, f, 1]
            print(m, f, statistics.mean(a), statistics.mean(b), statistics.mean(a + b))


if __name__ == "__main__":
    test_macro()
    test_logs()
