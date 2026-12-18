"""Initial queue after narrow started, including fallback pilots."""
import json

queue = []


def train(name, variant, seed=170701, steps=1024, save=False, probe=False, lr=".00075"):
    args = ["mosaic17/train.py", "--variant", variant, "--seed", str(seed),
            "--steps", str(steps), "--lr", lr, "--out", "runs/" + name]
    if save:
        args.append("--save")
    if probe:
        args.append("--probe")
    queue.append(dict(id=name, args=args, gib=.48 if save else .06))


for name in "n1a m1 m2 n2a n3a m3".split():
    train(name, "narrow" if name.startswith("n") else "bank:matrix_gate",
          170700 + int(name[1]), 8192, True)

queue.append(dict(id="bsmoke", args=(
    "mosaic17/ops/module.py bench --out runs/bsmoke.jsonl --blocks 1 "
    "--iters 1 --batches 1 --modes train --pairs 0").split(), gib=.15))

queue.insert(2, queue.pop())  # Smoke immediately after the first pair.
queue.insert(6, dict(id="evalsmoke", args=[
    "mosaic17/ops/pipe_eval.py", "smoke", "runs", r"D:\MosaicXV\extended", "--stdin", "n1a"
], gib=.08))
queue.insert(8, dict(id="evalsmoke2", args=[
    "mosaic17/ops/staged_eval.py", "smoke", "runs", r"D:\MosaicXV\extended", "--stdin", "n1a"
], gib=.08))
queue.append(dict(id="bench1", args=(
    "mosaic17/ops/module.py bench --out runs/bench.jsonl --seconds 1800"
    ).split(), gib=.15))

for variant in ("narrow bank:matrix_gate modulation:b_layer tying:c_u "
                "bank:matrix modulation:b_tilelayer modulation:b_tilecall tying:c_g bank:narrow_gate "
                "modulation:b_group tying:c_d bank:whole bank:whole_gate "
                "bank:independent128 tying:c_gu modulation:b_const bank:independent128_gate "
                "tying:c_gd modulation:b_pre tying:c_ud modulation:b_post "
                "tying:c_clone tying:c_gud tying:c_private").split():
    train("p_" + variant.split(":")[-1], variant, probe=variant.startswith("modulation:"))

for lr in (".0005", ".001"):
    for prefix, variant in (("n", "narrow"), ("m", "bank:matrix_gate")):
        train("lr_" + prefix + lr[1:], variant, lr=lr)

train("matrix_long", "bank:matrix", steps=8192)
train("narrow_gate_long", "bank:narrow_gate", steps=8192)
for prefix, variant in (("n", "narrow"), ("m", "bank:matrix_gate")):
    train(prefix + "_420", variant, steps=8192)
    queue[-1]["args"].extend(["--seconds", "420", "--eval-every", "0"])

# LR winners from the complete 1024 grid. Reuse the identical n1a.
train("m_tuned", "bank:matrix_gate", steps=8192, lr=".0005")
for mode in ("gud_group", "gud_layer", "clone_group", "clone_layer"):
    train("joint_c_" + mode, "tying:c_" + mode, probe=True)
for variant in ("bank:matrix", "modulation:b_group", "tying:c_gud", "tying:c_gud_group"):
    train("joint2_" + variant.split(":")[-1], variant, seed=170702,
          probe=variant.endswith("group"))

train("b_tilecall_long", "modulation:b_tilecall", steps=8192, probe=True)
for i in (2, 3):
    for name in ("matrix", "narrow_gate"):
        train(name + "_long" + str(i), "bank:" + name, seed=170700+i, steps=8192)
train("m_tuned2", "bank:matrix_gate", seed=170702, steps=8192, lr=".0005")
train("m_420_tuned", "bank:matrix_gate", steps=8192, lr=".0005")
queue[-1]["args"].extend(["--seconds", "420", "--eval-every", "0"])

queue.append(dict(id="repeat16", args=(
    "mosaic17/ops/module.py bench --out runs/repeat16.jsonl --batches 16 --modes train "
    "--pairs 0 --precisions bf16 --blocks 21 --seconds 170").split(), gib=.1))

assert len({task["id"] for task in queue}) == len(queue)

if __name__ == "__main__":
    print(json.dumps(queue, indent=2))
