"""Summarize independent interventions, without turning them into greedy selections."""
import argparse
import json
from collections import defaultdict
from statistics import mean, median


def summarize(stream):
    banks = defaultdict(dict)
    for line in stream:
        row = json.loads(line)
        assert row["independent"] and not row["accepted"]
        assert row["placement"] in ("all", "gradient", "random")
        assert row["guide_images"] == 800 and len(row["trials"]) == 12
        key = row["placement"], row["placement_seed"]
        assert key not in banks[row["bank"]]
        banks[row["bank"]][key] = row
    assert sorted(banks) == [0, 1, 2]
    seen = {row["fit_sha"] for variants in banks.values() for row in variants.values()}
    assert len(seen) == 1
    for bank, modes in sorted(banks.items()):
        all_trials = modes["all", 1905]["trials"]
        grad_trials = modes["gradient", 1905]["trials"]
        random_trials = [modes["random", seed]["trials"] for seed in (1905, 2905, 3905)]
        for a, g, *others in zip(all_trials, grad_trials, *random_trials):
            for trial in (g, *others):
                assert trial["defs"] == a["defs"] and trial["bits"] == a["bits"]
                assert trial["previous"] == a["previous"] and trial["from_port"] == a["from_port"]
                assert trial["replacements"] == (a["replacements"] + 3) // 4
                assert abs(trial["predicted_all"] - a["predicted_all"]) < 1e-12
                assert trial["predicted"] <= g["predicted"] + 1e-12
            for trial in (a, g, *others):
                val = a["previous"]["ce"] - trial["ce"] - modes["all", 1905]["price"] * trial["bits"]
                assert abs(val - trial["gain"]) < 1e-12
        def stats(trials):
            gains = [t["gain"] for t in trials]
            return dict(best=max(gains), positive=sum(x > 0 for x in gains),
                        mean=mean(gains), median=median(gains),
                        avg_slots=mean(t["replacements"] for t in trials))
        baseline, grad = stats(all_trials), stats(grad_trials)
        random = [stats(t) for t in random_trials]
        ref = median(s["best"] for s in random)
        yield dict(bank=bank, all=baseline, gradient=grad, random=random, median_random_best=ref,
                   smaller_helps=ref > 0, placement_helps=grad["best"] > max(0., ref))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=argparse.FileType("r"))
    print(json.dumps(list(summarize(p.parse_args().pilot)), allow_nan=False, indent=2))
