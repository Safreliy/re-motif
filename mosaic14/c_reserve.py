"""Dev-only matched reserve pair on the measured runtime, including pre-replay adaptive.py."""
import argparse
import json
from pathlib import Path


def configs(seed, lr=.0015):
    for variant in ("balanced", "replay"):
        options = dict(mode="balanced" if variant == "balanced" else "fixed",
                       interval=128, warmup=64, freeze=2048, margin=.05)
        if variant == "replay":
            options["replay223"] = True
        yield f"extra_c_{variant}_{seed}", dict(
            model=dict(kind="adaptive", stage_skip=True, stage_scale="dense", options=options),
            steps=4096, batch=32, log_every=128, eval_every=1024, dev_docs=0,
            seed=seed, lr=lr, save=False)


def prepared_builder(original):
    def build(cfg):
        ffn = original(cfg)
        replay = cfg.options.get("replay223", False)
        if replay:
            if ffn.mode != "fixed":
                raise ValueError("replay requires fixed")
            # Measured adaptive_rms predates replay223. This is idempotent on current code.
            ffn.first[:,0].copy_(ffn.first.new_tensor([0,4,0,4,1,5]))
        elif ffn.mode != "balanced":
            raise ValueError("expected balanced or replay")
        graph = ffn.graph()
        expected = [0,4,0,4,1,5] if replay else [0,4,1,5,0,4]
        if ([r[0] for r in graph["routes"]] != expected
                or graph["live_calls"] != [2,1,3,3,2,1,3,3]):
            raise ValueError("reserve map mismatch")
        return ffn
    return build


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    if config not in dict(configs(config["seed"],config["lr"])).values():
        raise ValueError("unexpected reserve configuration")
    import adaptive
    import train
    adaptive.build = prepared_builder(adaptive.build)
    train.run(config, args.data, args.out)
