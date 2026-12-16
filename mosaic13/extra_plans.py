"""Construct dev-only experiments as deltas from the frozen matrix."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)


def make_plan(source, variants, steps=4096, seeds=SEEDS):
    jobs = {}
    for i, seed in enumerate(seeds):
        # Rotate order to split any persistent first-job cost.
        for name, base, kwargs in variants[i:] + variants[:i]:
            cfg = copy.deepcopy(source["jobs"][f"{base}_17"])
            cfg.update(seed=seed, steps=steps, eval_every=steps//8,
                       save=seed == 17 and name in {"nearby", "learned", "ad"})
            cfg["model"].update(kwargs)
            if name == "ad":
                cfg["evolution"] = {"adaptive": True}
            jobs[f"{name}_{seed}"] = cfg
    return dict(stop="2026-12-16T10:27:00+00:00", reserve_s=max(90, steps//40), jobs=jobs)


def mechanisms(source):
    variants = [(kind, "shared", {"kind": kind})
                for kind in ("nearby", "random_unique", "local", "shared_mean", "learned")]
    variants += [("k6", "shared", {"blocks": 6}), ("ad", "evo", {})]
    for stage, cfg in [("scale", {"stage_scale": "dense"}), ("skip", {"stage_skip": True})]:
        variants.extend((f"{kind}_{stage}", kind, cfg) for kind in ("hier", "flat"))
    return make_plan(source, variants)


def both(source):
    return make_plan(source, [(kind+"_both", kind, dict(stage_skip=True, stage_scale="dense"))
                              for kind in ("hier", "flat")])


def lowlr(source):
    plan = make_plan(source, [("lowlr_"+kind, kind, {}) for kind in
                              ("dense", "shared", "tied", "narrow", "independent")])
    for cfg in plan["jobs"].values():
        cfg["lr"] = .0015
    return plan


def longer(source):
    variants = [("long_"+kind, kind, {}) for kind in
                ("dense", "shared", "tied", "narrow", "independent")]
    return make_plan(source, variants, steps=8192)


def long_b(source):
    variants = [("long_"+kind, kind, {}) for kind in ("evo", "evo_random")]
    return make_plan(source, variants, steps=8192)


def scale(source):
    variants = [("large_"+kind, kind,
                 dict(d=384, layers=8, heads=6, hidden=576 if kind == "narrow" else 1152,
                      blocks=16, ports=4)) for kind in
                ("dense", "shared", "tied", "narrow", "independent")]
    plan = make_plan(source, variants)
    plan["reserve_s"] = 210
    return plan


def repeats(source):
    # Motif frozen from the eight-document dev probe of flat_17.
    selected = [[4, 1, 2, 7], [0, 5, 6, 7], [0, 5, 6, 7],
                [4, 5, 2, 3], [4, 1, 6, 3], [0, 1, 2, 3]]
    variants = [("auto", "hier", {"motif_routes": selected})]
    variants += [(k, k, {}) for k in
                 ("flat", "hier", "dense", "shared", "tied", "narrow", "independent",
                  "evo", "evo_random")]
    return make_plan(source, variants, seeds=(61, 73, 89))


def alt(source):
    # The only other allowed donor in the selected eight-document motif study.
    routes = [[4, 1, 2, 7], [0, 5, 2, 3], [0, 5, 2, 3],
              [4, 5, 6, 7], [4, 1, 6, 3], [0, 1, 6, 7]]
    return make_plan(source, [("alt", "hier", {"motif_routes": routes})],
                     seeds=(61, 73, 89))


def matched(source):
    # First matching operation stream per seed, selected without loss feedback.
    seeds = {17: 170010, 29: 290003, 43: 430005, 61: 610043, 73: 730004, 89: 890020}
    plan = make_plan(source, [("evo_matched", "evo_random", {})], seeds=tuple(seeds))
    for cfg in plan["jobs"].values():
        cfg["evolution"]["operation_seed"] = seeds[cfg["seed"]]
    return plan


def widths(source):
    variants = [(f"ports{p}", "shared", dict(ports=p, blocks=2*p)) for p in (2, 8, 16)]
    variants.extend([("shared12", "shared", dict(blocks=12)),
                     ("tied12", "tied", dict(blocks=12)),
                     ("narrow384", "narrow", dict(hidden=384))])
    return make_plan(source, variants)


def skip_confirmation(source):
    # Register before seeing seed 43. Only run if the ratio gate in #3640 passes.
    variants = [(k + "_skip", k, dict(stage_skip=True)) for k in ("hier", "flat")]
    return make_plan(source, variants, seeds=(61, 73, 89))


def balanced(source):
    return make_plan(source, [("balanced16", "shared",
                               dict(kind="random_unique", ports=16, blocks=32))])


def main(out=ROOT):
    source = json.loads((ROOT / "matrix.json").read_text())
    for factory in (mechanisms, longer, scale, repeats, widths, skip_confirmation, balanced, both, lowlr, alt, matched, long_b):
        plan = factory(source)
        (out / (factory.__name__+".json")).write_bytes(json.dumps(plan, indent=2).encode("utf-8"))


if __name__ == "__main__":
    main()
