"""Emit XIII-compatible run configs and model presets for branch A."""
import json
from pathlib import Path

BASE = dict(kind="hier", blocks=8, hidden=768, stage_skip=True, stage_scale="dense")
MODELS = {
    "hier_both": BASE,
    "flat_both": dict(BASE, kind="flat"),
    "two_stage": dict(BASE, kind="two_stage"),
    "narrow": dict(kind="dense", hidden=256),
    "wide": dict(kind="dense", hidden=768),
    "tied": dict(kind="tied", hidden=768, blocks=8),
    "a_no_skip": dict(BASE, stage_skip=False),
    "a_native_scale": dict(BASE, stage_scale="native"),
    "a_neither": dict(BASE, stage_scale="native", stage_skip=False),
    "a_half": dict(BASE, stage_gain=0.5),
    "a_gain": dict(BASE, learn_gain=True),
    "a_no_norm": dict(BASE, stage_norm="none"),
    "a_layer_norm": dict(BASE, stage_norm="layer"),
}
# Reorder second stages only. Exact same stage multisets and port frequencies.
FIRST = [[0,1], [4,5], [0,1], [4,5], [0,5], [4,1]]
SECOND = [[2,3], [6,7], [2,3], [6,7], [2,7], [6,3]]
for name, order in [("repeat", [0,1,2,3,4,5]), ("unique", [0,1,4,5,2,3])]:
    MODELS["a_" + name] = dict(BASE, motif_routes=[a + SECOND[i] for a,i in zip(FIRST, order)])


# Optional crossed control. Average the two diagonals to cancel main effects
# of either stage order. Proposed after the original 223 pilot.
SWAP = [0,1,4,5,2,3]
MODELS["a_unique_swap"] = dict(BASE, motif_routes=[FIRST[i] + b for i,b in zip(SWAP, SECOND)])
MODELS["a_repeat_swap"] = dict(BASE, motif_routes=[FIRST[i] + SECOND[i] for i in SWAP])


def config(name, seed=223, steps=512, lr=0.003):
    return dict(model=MODELS[name], seed=seed, steps=steps, batch=32, lr=lr,
                log_every=128, dev_docs=0, save=False, eval_every=512)


if __name__ == "__main__":
    root = Path(__file__).parent / "configs"
    root.mkdir(exist_ok=True)
    for name in MODELS:
        cfg = config(name, 17, 4096) if name in ("hier_both","flat_both") else config(name)
        (root / ("base_" + name + ".json")).write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf8")
