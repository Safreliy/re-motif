"""Recompute main comparisons from aggregate NLL, PPL and byte counts."""
import json
import math
from pathlib import Path


DATA = Path(__file__).resolve().parent


def load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def agree(observed, reported):
    if not math.isclose(observed, reported, rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError(f"Different values: {observed!r} and {reported!r}")


def q2():
    for name, model in load("q2").items():
        arms = model["arms"]
        for arm in arms.values():
            agree(math.exp(arm["nll"]), arm["ppl"])
        base = arms["anchor"]["nll"]
        teacher = arms["teacher"]["nll"]
        shared = arms["SDkl"]["nll"]
        recovery = (base - shared) / (base - teacher)
        agree(recovery, model["recovery"]["estimate"])
        private = arms["SDkl"]["ppl"] / arms["PGkl"]["ppl"] - 1
        qera = arms["SDkl"]["ppl"] / arms["qera"]["ppl"] - 1
        print(f"Q2 {name}: NLL recovery {recovery:.2%}; PPL vs private {private:+.2%}, vs QERA {qera:+.2%}")

    tying = load("q2")["smol"]["tying"]
    smol = load("q2")["smol"]["arms"]
    delta = smol["MDkl"]["nll"] - smol["fork"]["nll"]
    agree(delta, tying["estimate"])
    savings = 1 - tying["bytes"]["tied"] / tying["bytes"]["fork"]
    print(f"Q2 tying: correction byte savings {savings:.2%}, NLL penalty {delta:+.9f}")


def q2b():
    source = load("q2b")
    awq = source["awq"]
    shared = awq["arms"]["covleft-1"]
    private = awq["arms"]["adaptive-1"]
    ratio = math.exp(shared["nll"] - private["nll"])
    agree(ratio, awq["paired"]["ppl_ratio"])
    saved = private["repair_bytes"] - shared["repair_bytes"]
    agree(saved, private["total_bytes"] - shared["total_bytes"])
    repair_savings = saved / private["repair_bytes"]
    whole_savings = saved / private["total_bytes"]
    upper = awq["paired"]["interval"][1]
    passes = repair_savings >= awq["min_relative_repair_savings"] and upper <= awq["max_ratio"]
    if passes:
        raise ValueError("The closest AWQ comparison should miss the quality tolerance")
    print(f"Q2-B AWQ: {saved:,} bytes saved, repair {repair_savings:.2%}, model {whole_savings:.3%}")
    print(f"Q2-B AWQ: PPL change {ratio - 1:+.3%}, upper {upper - 1:+.3%}, savings criterion {passes}")

    joint = source["joint"]
    ppl = joint["select_ppl"]
    for key, pair in joint["paired"].items():
        left, right = key.split("/")
        agree(ppl[left] / ppl[right], pair["ratio"])
    interaction = (ppl["bank-joint"] / ppl["private-joint"]) / (ppl["bank-fixed"] / ppl["private-fixed"])
    agree(interaction, joint["interaction"]["ratio"])
    print(f"Q2-B F16: code-by-bank PPL interaction {interaction - 1:+.3%}; "
          f"bank vs adaptive {ppl['bank-joint'] / ppl['adaptive-joint'] - 1:+.3%}")

    for key, pair in source["post_hoc_spectral_allocation"].items():
        left, right = key.split("/")
        scores = source["allocation"]
        ratio = scores[left] / scores[right]
        agree(ratio, pair["ratio"])
        print(f"Q2-B F20 {key}: PPL change {ratio - 1:+.3%}, "
              f"repair MAC change {pair['macs'][0] - 1:+.2%}, "
              f"repair byte change {pair['repair_bytes'][0] - 1:+.2%}")

    for name in ("affine_rounding", "signed_rounding"):
        d = source[name]
        ratio = d["points"]["128"]["shared-128"] / d["points"]["128"]["private-128"]
        agree(ratio, d["paired_128"]["shared-128/private-128"]["ratio"])
        print(f"Q2-B {name}: PPL delta at 128 {ratio - 1:+.3%}")


def s2():
    source = load("s2")
    joint = source["joint"]
    arms = joint["arms"]

    for suffix in ("private", "static", "random", "gradient-fixed", "gradient-separate"):
        ratio = arms["gradient"]["kl_ppl"] / arms[suffix]["kl_ppl"]
        pair = joint["paired"][f"kl-gradient-vs-{suffix}"]
        agree(100 * (ratio - 1), pair["relative_ppl_pct"])
        interval = [v / 100 for v in pair["familywise_ci95"]]
        print(f"S2 H1+2 gradient vs {suffix}: {ratio - 1:+.4%} [{interval[0]:+.3%}, {interval[1]:+.3%}]")

    tiles = source["tiles"]
    ratios = {}
    for name, cell in sorted(tiles["cells"].items()):
        a, b = cell["shared"], cell["private"]
        for cost in ("whole_model_bytes", "mac_per_token"):
            agree(a[cost], b[cost])
        ratio = a["ppl"] / b["ppl"]
        ratios[name] = ratio
        agree(100 * (ratio - 1), tiles["paired"][name]["relative_ppl_pct"])
        print(f"S2 H4 {name}: {a['ppl']:.5f} vs {b['ppl']:.5f}, {ratio - 1:+.4%}")

    interaction = (ratios["fine-high"] / ratios["fine-low"]) / (ratios["coarse-high"] / ratios["coarse-low"])
    agree(100 * (interaction - 1), tiles["paired"]["coverage-by-size"]["relative_ppl_pct"])
    print(f"S2 H4: tile shape-by-coverage PPL interaction {interaction - 1:+.4%}")


if __name__ == "__main__":
    q2()
    q2b()
    s2()
