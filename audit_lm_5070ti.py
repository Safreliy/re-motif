"""Recalculate the RTX 5070 Ti report from raw run logs with Python stdlib."""

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent
VARIANTS = ("dense", "motif_small", "motif_untied")
ARCHIVE_VARIANTS = ("dense", "motif", "motif_small")
SEEDS = (42, 43, 44, 45, 46)
STEPS_PER_PASS = 12_288
TARGETS_PER_STEP = 8_192
VAL_TARGETS = 1_144_247
TEST_TARGETS = 1_287_655
PARAMETERS = {
    "dense": 6_693_376, "motif": 6_699_520,
    "motif_small": 6_498_304, "motif_untied": 7_504_384,
}
RUN_ORDER = {
    42: ("dense", "motif_small", "motif_untied"),
    43: ("motif_small", "motif_untied", "dense"),
    44: ("motif_untied", "dense", "motif_small"),
    45: ("dense", "motif_untied", "motif_small"),
    46: ("motif_small", "dense", "motif_untied"),
}
# Two-sided 95% Student quantiles for df=1..4 (up to five paired seeds).
T_CRITICAL = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
CONTRASTS = (("motif_small", "dense"), ("motif_small", "motif_untied"),
             ("motif_untied", "dense"))
DATA = {
    "train": (100_663_297, "15d17cf86059f28c31d6fcd044a68450be642a24c0d82f2839c3ede93e8c2e45"),
    "val": (1_144_248, "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f"),
    "test": (1_287_656, "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"),
}
CALIBRATION_SHA256 = {
    "dense": "3de2c13d9b887da7c62b7444d126a69ff3a349321bb9aa7834b87da28bb722fc",
    "motif_small": "f4af9f7c561f853150bb490c933cc7e8df227482912c223f9e28775fff096ea1",
    "motif_untied": "6f89e48c937908ad97bb3a23325c407922c153b67ee2e53b5657e6d0f7f0dab8",
}
SEED44_BEFORE_RESUME_SHA256 = {
    "dense": "d6eb14bba9c4a31929fed38d0ad58b27bb1d440b6abd2e92555ca53a84065c68",
    "motif_untied": "776f881a961eb0d91eae6619fdc8391e759681f91d5d217b55657fbea4456871",
}
MODEL_LABELS = {"dense": "Dense", "motif_small": "Shared-8", "motif_untied": "Раздельные веса"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_close(actual, expected, label, *, absolute=1e-10, relative=1e-12):
    require(math.isclose(actual, expected, abs_tol=absolute, rel_tol=relative),
            f"{label}: {actual!r} != {expected!r}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def bpb(metric, targets):
    require(metric["tokens"] == targets, f"expected {targets} evaluation targets")
    score = metric["nats"] / math.log(2)
    require(math.isfinite(score) and score > 0, f"invalid BPB: {score}")
    check_close(metric["bpb"], score, "recorded BPB")
    return score


def model_means(rows):
    counts = {row["parameters"] for row in rows}
    require(len(counts) == 1, f"inconsistent parameter count: {counts}")
    result = {"n": len(rows), "parameters": counts.pop()}
    for metric in ("test_bpb", "val_bpb", "seconds", "targets", "bytes_per_second", "peak_vram"):
        result[metric] = statistics.fmean(row[metric] for row in rows)
    result["test_sd"] = statistics.stdev(row["test_bpb"] for row in rows) if len(rows) > 1 else None
    result["peak_vram_max"] = max(row["peak_vram"] for row in rows)
    return result


def paired_deltas(by_seed, pairs=CONTRASTS):
    results = {}
    for a, b in pairs:
        deltas = {
            seed: rows[a]["test_bpb"] - rows[b]["test_bpb"]
            for seed, rows in by_seed.items() if a in rows and b in rows
        }
        n = len(deltas)
        mean = statistics.fmean(deltas.values()) if n else None
        sd = statistics.stdev(deltas.values()) if n > 1 else None
        margin = T_CRITICAL[n - 1] * sd / math.sqrt(n) if sd is not None else None
        results[f"{a}-{b}"] = {
            "n": n, "deltas": deltas, "mean": mean, "sd": sd,
            "ci95": [mean - margin, mean + margin] if margin is not None else None,
        }
    return results


def lr_at(step, steps, warmup):
    if step <= warmup:
        return 0.001 * step / warmup
    fraction = (step - warmup) / (steps - warmup)
    return 0.0001 + 0.00045 * (1 + math.cos(math.pi * fraction))


def timing_violations(rows, budget):
    tolerance = budget * 0.02
    violations = [
        f"{variant}: {row['seconds']:.6f} s beyond tolerance {tolerance:.2f} s"
        for variant, row in rows.items() if abs(row["seconds"] - budget) > tolerance
    ]
    seconds = [row["seconds"] for row in rows.values()]
    spread = max(seconds) - min(seconds)
    if spread > tolerance:
        violations.append(f"spread: {spread:.6f} s beyond tolerance {tolerance:.2f} s")
    return violations


def shared_layout(config):
    stats = config["architecture"]
    model = config["model"]
    slots = model != "dense"
    banks = {"dense": 0, "motif_small": 8, "motif_untied": 128}[model]
    expected = dict(variant=model, vocab_size=256, context_length=256, heads=4, depth=8,
                    width=256, tied_embeddings=True, ffn_width=1024 if slots else 1088,
                    phases=3 if slots else 0, slots_per_layer=16 if slots else 0,
                    slot_width=64 if slots else 0, occurrences=128 if slots else 0,
                    basis_types=banks, basis_parameters=banks * (2 * 64**2 + 3 * 64),
                    parameters=PARAMETERS[model])
    for key, value in expected.items():
        require(stats[key] == value, f"{model}: incorrect architecture field {key}")
    if not slots:
        require(not stats["layout"], "dense unexpectedly has slot layout")
        return None
    layout = stats["layout"]
    counts = Counter(bank for layer in layout for bank in layer)
    require(len(layout) == 8 and all(len(layer) == 16 for layer in layout)
            and counts == dict.fromkeys(range(banks), 128 // banks), f"{model}: incorrect bank use")
    return stats["initial_type_layout"] if model == "motif_untied" else layout


def audit_run(path, regime):
    events = read_jsonl(path)
    config = events[0]
    model, seed = config["model"], config["seed"]
    require(config["event"] == "config" and model in VARIANTS and seed in SEEDS,
            f"{path}: invalid config identity")
    clocks = [datetime.fromisoformat(row["utc"]) for row in events]
    require(clocks == sorted(clocks), f"{path}: UTC timestamps go backwards")
    for row in events:
        require((row["model"], row["seed"], row["regime"], row["run_id"]) ==
                (model, seed, regime, config["run_id"]), f"{path}: run identity changed")
    settings = dict(context=256, batch=32, targets_per_step=TARGETS_PER_STEP,
                    parameters=PARAMETERS[model], precision="bf16 autocast", framework="eager",
                    optimizer="fused AdamW", betas=[0.9, 0.95], weight_decay=0.1,
                    grad_clip=1.0, peak_lr=0.001, terminal_lr=0.0001)
    for key, value in settings.items():
        require(config[key] == value, f"{path}: unexpected {key}: {config[key]}")
    layout = shared_layout(config)
    require("RTX 5070 Ti" in config["device"], f"{path}: unexpected GPU")
    splits = ("train",) if regime == "calibration" else ("train", "val")
    for split in splits:
        stream = config["corpus"][split]
        require((stream["bytes"], stream["sha256"]) == DATA[split], f"{path}: {split} digest/size")
    steps, warm = config["steps_planned"], config["warmup_steps"]
    require(0 < warm < steps <= STEPS_PER_PASS and warm == round(0.075 * steps),
            f"{path}: invalid schedule horizon")
    require(config["budget_targets"] == steps * TARGETS_PER_STEP, f"{path}: planned targets")
    require(regime != "bytes" or steps == STEPS_PER_PASS, f"{path}: byte budget")
    require(regime != "calibration" or (seed, steps) == (42, 600), f"{path}: calibration plan")

    blocks, trajectory, startup, final, test = [], [], None, None, None
    previous = 0
    elapsed = 0.0
    for row in events[1:]:
        kind = row["event"]
        if kind == "startup":
            require(startup is None and not blocks and row["warmup_steps"] == 120
                    and row["warmup_seconds"] > 0 and row["compile_seconds"] == 0,
                    f"{path}: invalid disposable startup")
            startup = row
            continue
        require(startup is not None, f"{path}: missing startup")
        require(kind == "test" if final else kind in {"train", "val", "final"},
                f"{path}: unexpected event {kind}")
        step = row["step"]
        require(0 < step <= steps and row["targets"] == step * TARGETS_PER_STEP,
                f"{path}: invalid step or target count")
        if kind == "train":
            period = 200 if regime == "calibration" else 100
            require(step == min(previous + period, steps) and row["block_steps"] == step - previous
                    and row["block_seconds"] > 0, f"{path}: inconsistent training block")
            elapsed += row["block_seconds"]
            previous = step
            blocks.append(row["block_seconds"] / row["block_steps"])
            check_close(row["bpb"], row["train_nats"] / math.log(2), f"{path}: train BPB")
            check_close(row["bytes_per_second"], row["targets"] / elapsed, f"{path}: throughput")
        require(step == previous, f"{path}: event detached from its training step")
        check_close(row["train_seconds"], elapsed, f"{path}: accumulated time")
        if kind != "test":
            check_close(row["lr"], lr_at(step, steps, warm), f"{path}: LR at {step}")
        if kind == "val":
            require(regime != "calibration" and row["eval_seconds"] > 0, f"{path}: validation")
            score = bpb(dict(tokens=row["val_targets"], nats=row["nats"], bpb=row["bpb"]), VAL_TARGETS)
            trajectory.append({"step": step, "seconds": elapsed, "targets": row["targets"],
                               "bpb": score, "eval_seconds": row["eval_seconds"]})
        elif kind == "final":
            require(step == steps and row["schedule_complete"] and row["warmup_steps"] == warm,
                    f"{path}: incomplete schedule")
            require(row["parameters"] == PARAMETERS[model]
                    and 0 < row["peak_vram_bytes"] <= row["peak_reserved_bytes"],
                    f"{path}: invalid final model stats")
            check_close(row["bytes_per_second"], row["targets"] / elapsed, f"{path}: final throughput")
            check_close(row["warmup_seconds"], startup["warmup_seconds"], f"{path}: startup timing")
            check_close(row["compile_seconds"], startup["compile_seconds"], f"{path}: compilation timing")
            check_close(row["eval_seconds"], sum(point["eval_seconds"] for point in trajectory),
                        f"{path}: validation timing sum")
            if regime == "calibration":
                require(len(blocks) == 3 and row["val_bpb"] is None, f"{path}: calibration val")
            else:
                expected = sorted(set(range(500, steps + 1, 500)) | {steps})
                require([point["step"] for point in trajectory] == expected, f"{path}: validation steps")
                check_close(row["val_bpb"], trajectory[-1]["bpb"], f"{path}: final validation BPB")
            final = row
        elif kind == "test":
            require(test is None and regime != "calibration" and row["eval_seconds"] > 0
                    and row["verified_test_sha256"] == DATA["test"][1], f"{path}: invalid test")
            test = row
    result = {"path": str(path), "model": model, "seed": seed, "started": config["utc"],
              "order_sha256": config["order_sha256"], "source_hashes": config["sources"],
              "initial_type_layout": layout,
              "budget": config["budget_seconds"], "tolerance": config["tolerance_seconds"],
              "steps_planned": steps, "finished": final["utc"] if final else None,
              "validation_history": trajectory, "test_at": test["utc"] if test else None}
    if final:
        result.update(seconds=elapsed, steps=steps, targets=final["targets"],
                      parameters=PARAMETERS[model], peak_vram=final["peak_vram_bytes"],
                      bytes_per_second=final["targets"] / elapsed, val_bpb=final["val_bpb"],
                      compile_seconds=final["compile_seconds"], startup_seconds=final["warmup_seconds"],
                      eval_seconds=final["eval_seconds"], terminal_lr=final["lr"], warmup_steps=warm)
        if regime == "calibration":
            result.update(seconds_per_step=statistics.median(blocks), calibrated_blocks=blocks)
    if test:
        result["test_bpb"] = bpb(dict(tokens=test["test_targets"], nats=test["test_nats"],
                                      bpb=test["test_bpb"]), TEST_TARGETS)
        result["test_eval_seconds"] = test["eval_seconds"]
    return result


def audit_calibration(root):
    rows = {row["model"]: row for path in sorted(root.glob("*.jsonl"))
            if (row := audit_run(path, "calibration"))["finished"]}
    if set(rows) != set(VARIANTS):
        return {"runs": rows, "budget": None}
    for model, row in rows.items():
        actual = hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
        require(actual == CALIBRATION_SHA256[model], f"{row['path']}: calibration log digest changed")
    budget = round(STEPS_PER_PASS * rows["dense"]["seconds_per_step"])
    planned = {variant: min(STEPS_PER_PASS, round(budget / row["seconds_per_step"]))
               for variant, row in rows.items()}
    return {"runs": rows, "budget": budget, "tolerance": 0.02 * budget, "planned_steps": planned}


def audit_corpus_preflight(path):
    if not path.is_file():
        return None
    observed = {row["Name"]: (row["Bytes"], row["SHA256"].lower()) for row in read_json(path)}
    require(observed == {f"{split}.bin": data for split, data in DATA.items()},
            f"{path}: effective corpus differs from the preregistered corpus")
    return observed


def audit_diagnostics(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == "a1a1ea3d44912782ae126582c9af79f1430afb98860b3258c7f7e987ebe1f22c",
            f"{path}: recovered diagnostics digest changed")
    rows = read_jsonl(path)
    require(len(rows) == 22, "recovered diagnostics row count")
    clocks = [datetime.fromisoformat(row["sample_utc"]) for row in rows]
    require(clocks == sorted(clocks), "recovered diagnostics UTC timestamps")
    fields = ("temperature.gpu", "utilization.gpu", "clocks.current.sm", "power.draw")
    ranges = {}
    for field in fields:
        values = [float(row["gpu"][field].split()[0]) for row in rows]
        ranges[field] = [min(values), max(values)]
    flagged = sum(row["gpu"]["clocks_event_reasons.active"] != "0x0000000000000000" for row in rows)
    return {"sha256": digest, "samples": len(rows), "ranges": ranges, "samples_with_clock_flags": flagged}


def audit_seed44_recovery(root):
    round_dir = root / "attempts/time/s44/a00"
    files = {model: round_dir / f"{model}-s44.jsonl" for model in VARIANTS}
    if not all(path.is_file() for path in files.values()):
        return None
    verified = {}
    for model, expected in SEED44_BEFORE_RESUME_SHA256.items():
        lines = files[model].read_bytes().splitlines(keepends=True)
        if json.loads(lines[-1])["event"] == "test":
            lines.pop()
        require(json.loads(lines[-1])["event"] == "final", f"{model}: pre-recovery log not final")
        digest = hashlib.sha256(b"".join(lines)).hexdigest()
        require(digest == expected, f"{model}: changed seed 44 bytes before test")
        verified[model] = digest
    check_recovery_settings([files[model] for model in RUN_ORDER[44]], 44)
    return verified


def check_recovery_settings(files, seed):
    configs = [read_jsonl(file)[0] for file in files]
    keys = ("device", "torch", "cuda", "python", "framework", "precision", "optimizer", "sources",
            "budget_seconds", "tolerance_seconds")
    for key in keys:
        require(all(row[key] == configs[0][key] for row in configs), f"seed {seed} recovery changed {key}")


def audit_seed46_recovery(root):
    manifest = root / "s46-before-resume.sha256"
    if not manifest.is_file():
        return None
    verified = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, filename = line.split(maxsplit=1)
        relative = Path(filename).relative_to("experiments/gpu_5070ti")
        path = root / relative
        original = path.read_bytes()
        if path.suffix in {".jsonl", ".log"}:
            lines = original.splitlines(keepends=True)
            if json.loads(lines[-1])["event"] == "test":
                lines.pop()
            require(json.loads(lines[-1])["event"] == "final", f"{path}: before-resume log not final")
            original = b"".join(lines)
        digest = hashlib.sha256(original).hexdigest()
        require(digest == expected, f"{path}: modified pre-recovery prefix")
        verified[relative.as_posix()] = digest
    require(len(verified) == 11, "seed 46 recovery manifest incomplete")
    attempt = root / "attempts/time/s46/a01"
    check_recovery_settings([attempt / f"{model}-s46.jsonl" for model in RUN_ORDER[46]], 46)
    return verified


def replay_seed(root, regime, seed, calibration):
    order = RUN_ORDER[seed]
    attempts_path = root / "attempts" / regime / f"s{seed}"
    rounds = sorted(path for path in attempts_path.glob("a*") if path.is_dir())
    copies = sorted((root / regime).glob(f"*-s{seed}.jsonl"))
    require(len(rounds) <= (3 if regime == "time" else 1), f"{regime}/{seed}: too many rounds")
    if not rounds:
        require(not copies, f"{regime}/{seed}: accepted logs lack attempts")
        return {}, [], {"state": "unstarted", "rounds": []}
    budget = calibration["budget"] if regime == "time" else None
    require(regime != "time" or budget is not None, f"{regime}/{seed}: no calibration")
    planned = calibration["planned_steps"].copy() if budget else dict.fromkeys(order, STEPS_PER_PASS)
    tolerance = 0.02 * budget if budget else None
    latest, selected, attempts, decisions = {}, {}, [], []
    redo = order
    for index, path in enumerate(rounds):
        require(not selected and path.name == f"a{index:02}", f"{path}: unexpected round")
        rows = sorted((audit_run(file, regime) for file in path.glob("*.jsonl")),
                      key=lambda row: row["started"])
        require(tuple(row["model"] for row in rows) == redo[:len(rows)], f"{path}: run order")
        for row in rows:
            model = row["model"]
            require(row["seed"] == seed and row["steps_planned"] == planned[model],
                    f"{row['path']}: expected seed {seed} and {planned[model]} steps")
            require(row["budget"] == budget and row["tolerance"] == tolerance,
                    f"{row['path']}: deviating budget or tolerance")
            if attempts and attempts[-1]["finished"]:
                require(row["started"] >= attempts[-1]["finished"], f"{path}: overlapping train logs")
            attempts.append(row)
            latest[model] = row
        gate_path = path / "gate.json"
        if not gate_path.is_file():
            require(index == len(rounds) - 1, f"{path}: missing decision for closed round")
            break
        require(tuple(row["model"] for row in rows) == redo and all(row["finished"] for row in latest.values()),
                f"{path}: gate before training finished")
        violations = timing_violations(latest, budget) if budget else []
        seconds = {model: row["seconds"] for model, row in latest.items()}
        spread = max(seconds.values()) - min(seconds.values())
        gate = read_json(gate_path)
        paths = {model: Path(row["path"]).relative_to(root).as_posix() for model, row in latest.items()}
        require(gate["seed"] == seed and gate["regime"] == regime
                and gate["training_order"] == list(redo) and gate["run_paths"] == paths
                and gate["accepted"] == (not violations) and gate["budget_seconds"] == budget
                and gate["tolerance_seconds"] == tolerance and gate["train_seconds"] == seconds,
                f"{gate_path}: different decision from independent calculation")
        check_close(gate["spread_seconds"], spread, f"{gate_path}: timing spread")
        decisions.append({"round": path.name, "accepted": not violations, "spread": spread,
                          "violations": violations, "training_order": redo, "seconds": seconds})
        if not violations:
            selected = latest.copy()
            continue
        distance = {model: abs(seconds[model] - budget) for model in order}
        redo = tuple(model for model in order if distance[model] > tolerance)
        if not redo:
            redo = (max(order, key=distance.__getitem__),)
        for model in redo:
            planned[model] = min(STEPS_PER_PASS, max(2, round(latest[model]["steps"] * budget / seconds[model])))

    require(len({row["order_sha256"] for row in attempts}) <= 1, f"{regime}/{seed}: different data order")
    tested = [row for row in attempts if row["test_at"]]
    require(all(row is selected.get(row["model"]) for row in tested), f"{regime}/{seed}: test outside gate")
    if tested:
        require(min(row["test_at"] for row in tested) >= max(row["finished"] for row in selected.values()),
                f"{regime}/{seed}: test before final training")
    for file in copies:
        matches = [Path(row["path"]) for row in tested if Path(row["path"]).name == file.name]
        require(len(matches) == 1 and matches[0].read_bytes() == file.read_bytes(),
                f"{file}: accepted copy differs from attempt")
    if len(copies) == len(VARIANTS):
        require(len(tested) == len(VARIANTS), f"{regime}/{seed}: incomplete accepted result")
        filename = f"gate-s{seed}.json"
        require((root / regime / filename).read_bytes() == (rounds[-1] / "gate.json").read_bytes(),
                f"{regime}/{seed}: accepted gate copy differs from attempt")
        state = "accepted"
    else:
        state = "incomplete"
    return selected if state == "accepted" else {}, attempts, {
        "state": state, "tests": len(tested), "rounds": decisions,
    }


def audit_regime(root, regime, calibration):
    seeds, attempts, decision = {}, [], {}
    for seed in SEEDS:
        selected, history, decision[seed] = replay_seed(root, regime, seed, calibration)
        attempts.extend(history)
        if selected:
            seeds[seed] = selected
    layouts = [row["initial_type_layout"] for row in attempts if row["initial_type_layout"] is not None]
    require(not layouts or all(layout == layouts[0] for layout in layouts),
            f"{regime}: shared-8 and untied use different starting type layouts")
    means = {}
    for model in VARIANTS:
        rows = [group[model] for group in seeds.values() if model in group]
        if rows:
            means[model] = model_means(rows)
    return {"seeds": seeds, "means": means, "attempts": attempts, "decision": decision,
            "contrasts": paired_deltas(seeds)}


def interpolate_archive(trajectory, seconds):
    left = None
    for point in trajectory:
        if point["seconds"] == seconds:
            return point["bpb"]
        if point["seconds"] > seconds:
            require(left is not None, "archive interpolation would extrapolate left")
            span = point["seconds"] - left["seconds"]
            weight = (seconds - left["seconds"]) / span
            return (1 - weight) * left["bpb"] + weight * point["bpb"]
        left = point
    raise ValueError("archive interpolation would extrapolate right")


def audit_archive(root):
    seeds = {}
    mask = gzip.decompress((root / "wt103_test.bin.gz").read_bytes())
    require(len(mask) == TEST_TARGETS + 1 and set(mask) == {0, 1}, "archive test mask format")
    mask_targets = sum(mask[1:])
    require(mask_targets == 7_496, "archive test mask target count")
    mask_digest = hashlib.sha256(mask).hexdigest()
    for seed in SEEDS[:3]:
        base = root / f"seed{seed}"
        rows = seeds[seed] = {}
        for variant in ARCHIVE_VARIANTS:
            history = read_jsonl(base / f"{variant}.jsonl")
            result = read_json(base / f"{variant}.json")
            final = result["final"]
            require(history[-1] == final, f"{seed}/{variant}: archive footer mismatch")
            require(final["step"] == STEPS_PER_PASS, "archive final step mismatch")
            require(final["tokens"] == STEPS_PER_PASS * TARGETS_PER_STEP, "archive target mismatch")
            require(result["model"]["parameters"] == PARAMETERS[variant], "archive parameter mismatch")
            check_close(final["lr"], 0.0001, "archive final LR")
            rows[variant] = {
                "parameters": result["model"]["parameters"], "steps": final["step"],
                "targets": final["tokens"], "seconds": final["seconds"],
                "peak_vram": result["peak_allocated_bytes"],
                "bytes_per_second": final["tokens"] / final["seconds"],
                "test_bpb": bpb(result["test"], TEST_TARGETS),
                "val_bpb": bpb(final["val"], VAL_TARGETS),
                "val_history": [
                    {"seconds": row["seconds"], "targets": row["tokens"],
                     "bpb": bpb(row["val"], VAL_TARGETS)}
                    for row in history if "val" in row
                ],
            }
        for row in rows.values():
            row["interpolated_val_bpb"] = interpolate_archive(
                row.pop("val_history"), rows["dense"]["seconds"]
            )
        if seed in (43, 44):
            overlap = read_json(base / "overlap.json")
            require(overlap["mask_sha256"] == mask_digest, "archive test mask hash")
            for variant, metrics in overlap["models"].items():
                kept = metrics["kept_targets"]
                excluded = metrics["excluded_targets"]
                require(kept + excluded == TEST_TARGETS and excluded == mask_targets,
                        "archive masked evaluation target count")
                combined = (kept * metrics["kept_bpb"] + excluded * metrics["excluded_bpb"]) / TEST_TARGETS
                check_close(combined, metrics["full_bpb"], "archive recombined full BPB")
                check_close(combined, rows[variant]["test_bpb"], "archive original test BPB", absolute=1e-8)
                rows[variant]["masked_test_bpb"] = metrics["kept_bpb"]
    summary = {}
    for variant in ARCHIVE_VARIANTS:
        rows = [models[variant] for models in seeds.values()]
        summary[variant] = model_means(rows)
        summary[variant]["interpolated_val_bpb"] = statistics.fmean(
            row["interpolated_val_bpb"] for row in rows
        )
    summary["shared8_time_ratio"] = summary["motif_small"]["seconds"] / summary["dense"]["seconds"]
    return {"seeds": seeds, "means": summary, "test_mask_sha256": mask_digest,
            "test_mask_targets": mask_targets,
            "contrasts": paired_deltas(seeds, (("motif_small", "dense"), ("motif", "dense")))}


class ReportTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = {}
        self.highlights = {}
        self.table = None
        self.row = None
        self.cell = None
        self.caption = ""
        self.table_id = None
        self.ids = set()
        self.fragments = set()
        self.local_links = set()
        self.charts = {}
        self.chart = None
        self.chart_title = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if identifier := attrs.get("id"):
            require(identifier not in self.ids, f"report duplicate id {identifier}")
            self.ids.add(identifier)
        if tag == "html":
            require(attrs.get("lang") == "ru", "report must declare Russian language")
        if tag == "a" and (href := attrs.get("href")):
            if href.startswith("#"):
                self.fragments.add(href[1:])
            else:
                target = urlsplit(href)
                if not target.scheme and not target.netloc and target.path:
                    self.local_links.add(unquote(target.path))
        if tag == "svg" and attrs.get("role") == "img":
            self.chart = []
            self.charts.setdefault(attrs["aria-label"], []).append(self.chart)
        if tag == "title" and self.chart is not None:
            self.chart_title = []
        for attr in ("src", "srcset", "poster", "data", "href" if tag == "link" else None):
            if attr in attrs and attrs[attr]:
                require(attrs[attr].startswith("data:"), f"report resource needs an external file: {tag}/{attr}")
        if tag == "table":
            require(self.table is None, "unexpected nested report table")
            self.table, self.table_id, self.caption = [], attrs.get("id"), ""
            self.marked = set()
        if self.table is not None:
            if tag == "tr":
                self.row = []
            if tag in {"caption", "td", "th"}:
                self.cell = []
            if tag == "td" and "best" in attrs.get("class", "").split():
                self.marked.add((len(self.table), len(self.row)))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        if self.chart_title is not None:
            self.chart_title.append(data)

    def handle_endtag(self, tag):
        if tag == "title" and self.chart_title is not None:
            self.chart.append("".join(self.chart_title).strip())
            self.chart_title = None
        if tag == "svg":
            self.chart = None
        if tag in {"caption", "td", "th"} and self.cell is not None:
            content = "".join(self.cell).strip()
            if tag == "caption":
                self.caption = content
            else:
                self.row.append(content)
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        if tag == "table":
            key = self.table_id or self.caption
            self.tables[key] = self.table
            self.highlights[key] = self.marked
            self.table = None


def check_display(text, expected):
    if expected is None:
        require(text in ("", "—", "–", "-"), f"report cell {text!r} should be empty")
        return
    if isinstance(expected, str):
        require(text == expected, f"report cell {text!r} != {expected!r}")
        return
    displayed = Decimal("".join(text.split()).replace(",", ".").replace("−", "-"))
    if displayed == 0 and displayed.as_tuple().exponent == 0:
        require(expected == 0, f"report cell {text!r} is not the true zero {expected!r}")
    tolerance = 0.50000001 * 10.0 ** displayed.as_tuple().exponent
    check_close(float(displayed), expected, f"report cell {text!r}", absolute=tolerance, relative=0)


def check_table(actual, expected):
    require(len(actual) == len(expected), "report table row count")
    for cells, row in zip(actual, expected, strict=True):
        require(len(cells) == len(row), f"report column count: {cells}")
        for text, value in zip(cells, row, strict=True):
            check_display(text, value)


def check_regime_report(tables, regime, audit):
    result = audit[regime]
    all_tested = {f"{MODEL_LABELS[model]} · {seed}": row
                  for seed, rows in result["seeds"].items() for model, row in rows.items()}
    if not all_tested:
        return []
    completed = {f"{MODEL_LABELS[row['model']]} · {row['seed']}": row
                 for row in result["attempts"] if row["finished"]}
    completed.update(all_tested)
    checked = []
    key = f"{regime}-endpoints"
    displayed = set()
    for cells in tables[key][1:]:
        label = cells[0]
        require(label not in displayed, f"{key}: duplicated run {label}")
        row = completed[label]
        delta = row["seconds"] - row["budget"] if row["budget"] is not None else None
        check_table([cells[:-1]], [[label, row.get("test_bpb"), row["val_bpb"], row["seconds"],
                                    delta, row["targets"], row["bytes_per_second"], row["peak_vram"] / 2**30,
                                    row["steps"], row["parameters"]]])
        if label in all_tested:
            check_display(cells[-1], "Принят")
        displayed.add(label)
    require(set(all_tested) <= displayed, f"{key}: accepted runs omitted")
    checked.append(key)

    key = f"{regime}-timing"
    displayed = set()
    for cells in tables[key][1:]:
        label = cells[0]
        row = completed[label]
        check_table([cells], [[label, row["compile_seconds"], row["startup_seconds"],
                               row["eval_seconds"], row.get("test_eval_seconds")]])
        displayed.add(label)
    require(set(all_tested) <= displayed, f"{key}: accepted runs omitted")
    checked.append(key)

    key = f"{regime}-summary"
    summary = {MODEL_LABELS[model]: row for model, row in result["means"].items()}
    require({cells[0] for cells in tables[key][1:]} == set(summary), f"{key}: report models")
    for cells in tables[key][1:]:
        row = summary[cells[0]]
        check_table([cells], [[cells[0], row["n"], row["test_bpb"], row["seconds"],
                               row["bytes_per_second"], row["peak_vram_max"] / 2**30]])
    checked.append(key)

    key = f"{regime}-pairs"
    contrasts = {f"{MODEL_LABELS[a]} − {MODEL_LABELS[b]}": result["contrasts"][f"{a}-{b}"]
                 for a, b in CONTRASTS}
    require({cells[0] for cells in tables[key][1:]} == set(contrasts), f"{key}: report contrasts")
    for cells in tables[key][1:]:
        row = contrasts[cells[0]]
        check_table([cells[:-1]], [[cells[0], *(row["deltas"].get(seed) for seed in SEEDS),
                                    row["n"], row["mean"], row["sd"]]])
        if row["ci95"] is None:
            check_display(cells[-1], None)
        else:
            limits = re.findall(r"[+−-]?\d+[,.]\d+", cells[-1])
            check_table([limits], [row["ci95"]])
    checked.append(key)
    return checked


def check_attempts_report(tables, result):
    rounds = {(seed, int(row["round"][1:])): row
              for seed, seed_state in result["decision"].items() for row in seed_state["rounds"]}
    if not rounds:
        return []
    key = "time-attempts"
    require(len(tables[key][1:]) == len(rounds), f"{key}: missing timing decisions")
    seen = set()
    for cells in tables[key][1:]:
        seed_text, round_text = (part.strip() for part in cells[0].split("·"))
        round_no = int(round_text[1:]) if round_text.startswith("a") else int(round_text) - 1
        token = int(seed_text), round_no
        require(token not in seen, f"{key}: duplicated timing decision {token}")
        seen.add(token)
        row = rounds[token]
        ordering = " → ".join(MODEL_LABELS[model] for model in row["training_order"])
        status = "Принята" if row["accepted"] else "Отказ"
        check_table([cells[1:7]], [[ordering, *(row["seconds"][model] for model in VARIANTS),
                                   row["spread"], status]])
        if row["accepted"]:
            check_display(cells[7], "В допуске")
        else:
            require(bool(cells[7]), f"{key}: missing reason for refusal {token}")
    return [key]


def check_plots(charts, result, group=0):
    if not result["seeds"]:
        return {}
    axes = {
        "Валидация по времени. Время обучения, с. Validation BPB.": ("seconds", 1),
        "Валидация по объёму. Целевые байты, млн. Validation BPB.": ("targets", 1_000_000),
        "Скорость и итоговый Test BPB. Скорость обучения, тыс. байт/с. Test BPB.": ("bytes_per_second", 1_000),
    }
    counts = {}
    for label, (x_field, divisor) in axes.items():
        points = {}
        for tooltip in charts[label][group]:
            run, x, y = tooltip.split(" · ")
            points.setdefault(run, []).append([x, y.removesuffix(" BPB")])
        expected = {}
        for seed, rows in result["seeds"].items():
            for model, row in rows.items():
                key = f"{MODEL_LABELS[model]}, seed {seed}"
                if x_field == "bytes_per_second":
                    expected[key] = [[row[x_field] / divisor, row["test_bpb"]]]
                else:
                    expected[key] = [[point[x_field] / divisor, point["bpb"]]
                                     for point in row["validation_history"]]
        require(points.keys() == expected.keys(), f"{label}: report chart series")
        # Coordinates and tooltip values may round differently. Check the logged
        # points through the tooltips at their declared display precision.
        for key, rows in expected.items():
            check_table(points[key], rows)
        counts[label] = sum(map(len, points.values()))
    return counts


def check_inference_latency(tables, key, benchmark, execution):
    timings = {}
    for row in benchmark["rows"]:
        if row.get("execution", "eager") != execution:
            continue
        samples = row["ms_per_call_samples"]
        require(len(samples) == benchmark["samples"] and min(samples) > 0, f"{key}: invalid latency samples")
        median = statistics.median(samples)
        check_close(row["ms_per_call_median"], median, f"{key}: inference timing median")
        tokens = row["batch"] * (row["context"] if row["case"] == "prefill" else 1)
        check_close(row["model_input_tokens_per_second"], tokens * 1000 / median, f"{key}: inference throughput")
        timings[row["case"], row["batch"], row["context"], row["model"]] = median
    models = ("shared8", "packed_slots", "packed_grouped", "dense")
    expected_rows = []
    for index in (("prefill", 1, 256), ("prefill", 2, 256), ("decode", 1, 256), ("decode", 2, 256)):
        expected_rows.append([*index, *(timings[(*index, model)] for model in models)])
    check_table(tables[key][1:], expected_rows)


def check_inference_equivalence(tables, equivalence, suffix):
    maximums = []
    metrics = ("logits", "cached_logits", "hidden_input_gradient")
    for dtype in ("fp64", "fp32", "bf16"):
        rows = [row for row in equivalence["exact"] if row["precision"] == dtype]
        errors = [max(row[key]["max_abs"] for row in rows if key in row) for key in metrics]
        maximums.append([dtype.upper(), *errors])
    equivalence_key = f"inference-equivalence{suffix}"
    check_table(tables[equivalence_key][1:], maximums)

    approximations = {row["strategy"]: row for row in equivalence["approximations"]}
    approximation_rows = []
    for name, label in (("drop_last", "Удаление последней фазы"),
                        ("linear_last", "Линеаризация последней фазы"),
                        ("int8_weight", "Квантование фазовых весов в int8")):
        row = approximations[name]
        approximation_rows.append([label, row["logits"]["relative_l2"], 100 * row["argmax_agreement"]])
    approximations_key = f"inference-approximations{suffix}"
    check_table(tables[approximations_key][1:], approximation_rows)
    return [equivalence_key, approximations_key]


def check_inference_report(tables, root):
    checked = []
    for name, device, variants in (
            ("cpu", "cpu", (("inference-cpu", "eager"),)),
            ("cuda", "cuda", (("inference-cuda", "eager"),)),
            ("cuda_graphs", "cuda", (("inference-cuda_graphs", "eager"),
                                     ("inference-cuda_graphs-graph", "cuda_graph")))):
        path = root / f"{name}.json"
        if path.is_file():
            benchmark = read_json(path)
            require(benchmark["device"] == device, f"{path}: inference device")
            for key, execution in variants:
                check_inference_latency(tables, key, benchmark, execution)
                checked.append(key)
    for device, suffix in (("cpu", ""), ("cuda", "-cuda")):
        path = root / f"equivalence_{device}.json"
        if path.is_file():
            report = read_json(path)
            require(report["device"] == device, f"{path}: inference-equivalence device")
            checked.extend(check_inference_equivalence(tables, report, suffix))
    return checked


def audit_inference_validation(root):
    result = {}
    for precision in ("bf16", "bf16-autocast"):
        name = f"validation_cuda_{precision}.json"
        path = root / name
        if not path.is_file():
            continue
        current = read_json(path)
        data = current["data"]
        require(current["device"] == "cuda" and current["precision"] == precision
                and data["split"] == "validation" and data["stream_sha256"] == DATA["val"][1]
                and data["targets"] == 32_768 and data["start_byte_offset"] == 0
                and data["context"] == 256, f"{path}: mismatched validation input")
        metrics = current["models"]
        baseline = metrics["shared8"]["bpb"]
        for model, row in metrics.items():
            check_close(row["delta_bpb_vs_shared8"], row["bpb"] - baseline, f"{path}: {model} BPB delta")
            matches = row["argmax_agreement"] * data["targets"]
            require(0 <= matches <= data["targets"] and matches == round(matches), f"{path}: argmax count")
        before_path = root / "initial_int8" / name
        if before_path.is_file():
            before = read_json(before_path)
            require(before["data"] == data and before["checkpoint_sha256"] == current["checkpoint_sha256"],
                    f"{path}: correction changed validation input or checkpoint")
            require({key: row for key, row in metrics.items() if key != "int8_weight"}
                    == {key: row for key, row in before["models"].items() if key != "int8_weight"},
                    f"{path}: correction changed another inference variant")
        result[precision] = {"data": data, "checkpoint_sha256": current["checkpoint_sha256"], "models": metrics}
    if len(result) == 2:
        a, b = result.values()
        require(a["data"] == b["data"] and a["checkpoint_sha256"] == b["checkpoint_sha256"],
                "CUDA validation variants used different inputs or checkpoints")
    return result


def check_inference_validation_tables(tables, results):
    labels = {
        "shared8": "Shared-8", "packed_slots": "Упаковка слотов", "packed_grouped": "Группировка по типу",
        "int8_weight": "Имитация INT8", "drop_last": "Удаление фазы", "linear_last": "Линеаризация фазы",
    }
    checked = []
    for precision, validation in results.items():
        key = f"inference-validation_cuda_{precision}"
        if key in tables:
            expected = [[labels[model], row["bpb"], row["delta_bpb_vs_shared8"], row["relative_l2_logit_delta"],
                         row["argmax_agreement"] * 100] for model, row in validation["models"].items()]
            check_table(tables[key][1:], expected)
            checked.append(key)
    return checked


def check_training_microbench(tables, path):
    if path is None or not path.is_file():
        return []
    config, *rows = read_jsonl(path)
    options = config["parameters"]
    require("RTX 5070 Ti" in config["device"] and options["seed"] == 42
            and config["precision"] == "BF16 autocast", "unexpected hoisted benchmark settings")
    expected_rows = []
    for model, label in (("dense", "Dense"), ("motif_small", "Shared-8"),
                         ("hoisted_shared8", "Shared-8 с выборкой в начале")):
        runs = [row for row in rows if row["variant"] == model]
        require([row["round"] for row in runs] == list(range(1, options["rounds"] + 1)),
                f"{model}: missing benchmark repeats")
        rates, times = [], []
        for row in runs:
            require(row["steps"] == options["steps"] and row["warmup_steps"] == options["warmup"],
                    f"{model}: invalid benchmark step counts")
            step_seconds = row["seconds"] / row["steps"]
            rates.append(options["batch"] * options["context"] / step_seconds)
            times.append(1000 * step_seconds)
            check_close(rates[-1], row["bytes_per_second"], f"{model}: benchmark throughput")
        memory = max(row["peak_allocated_bytes"] for row in runs) / 2**30
        expected_rows.append([label, len(runs), statistics.median(times), statistics.median(rates), memory])
    key = "Обучающий шаг. Измерения на синтетических входах"
    check_table(tables[key][1:], expected_rows)
    return [key]


def check_quality_highlights(parser, audit):
    checked = {}
    for regime in ("time", "bytes"):
        result = audit[regime]
        if not result["seeds"]:
            continue
        key = f"{regime}-endpoints"
        labels = {row[0]: index for index, row in enumerate(parser.tables[key][1:], 1)}
        for seed, rows in result["seeds"].items():
            best = min(row["test_bpb"] for row in rows.values())
            winner_cells = {(labels[f"{MODEL_LABELS[model]} · {seed}"], 1)
                            for model, row in rows.items() if row["test_bpb"] == best}
            tested_cells = {(labels[f"{MODEL_LABELS[model]} · {seed}"], 1) for model in rows}
            selected = parser.highlights[key] & tested_cells
            require(selected and selected <= winner_cells, f"{key}: wrong Test BPB highlight for seed {seed}")
        checked[key] = len(result["seeds"])
        key = f"{regime}-summary"
        values = {MODEL_LABELS[model]: row for model, row in result["means"].items()}
        for column, metric, extremum in ((2, "test_bpb", min), (4, "bytes_per_second", max)):
            best = extremum(row[metric] for row in values.values())
            winner_cells = {(index, column) for index, cells in enumerate(parser.tables[key][1:], 1)
                            if values[cells[0]][metric] == best}
            selected = {(row, col) for row, col in parser.highlights[key] if col == column}
            require(selected and selected <= winner_cells, f"{key}: wrong highlight for {metric}")
        checked[key] = 2
    return checked


def check_report(path, audit, inference=ROOT / "experiments/inference/results", hoisted=None, link_root=None):
    html = path.read_text(encoding="utf-8")
    require("@import" not in html, "report references a CSS import")
    parser = ReportTables()
    parser.feed(html)
    parser.close()
    require(not parser.fragments - parser.ids, f"report broken anchors: {parser.fragments - parser.ids}")
    if link_root:
        missing = sorted(link for link in parser.local_links if not (link_root / link).exists())
        require(not missing, f"report broken local file links: {missing}")
    tables = parser.tables
    checked = []
    if audit["calibration"]["budget"] is not None:
        rows = [audit["calibration"]["runs"][model] for model in VARIANTS]
        key = "calibration-endpoints"
        check_table(tables[key][1:], [
            [f"{MODEL_LABELS[row['model']]} · {row['seed']}", len(row["calibrated_blocks"]),
             row["steps"], row["targets"], row["seconds"], row["seconds_per_step"] * 1000,
             row["bytes_per_second"]] for row in rows
        ])
        checked.append(key)
    key = "Ожидаемые SHA-256 очищенных двоичных потоков из архивного манифеста"
    check_table(tables[key][1:], [[split, *data] for split, data in DATA.items()])
    checked.append(key)
    key = "Аналитические характеристики FFN при контексте 256"
    factor = 8 * 2 * 256
    phase_mac = 8 * 16 * 2 * 64 ** 2
    check_table(tables[key][1:], [
        [MODEL_LABELS["dense"], PARAMETERS["dense"], 0, 0, factor * 1088, 8 * 1088],
        [MODEL_LABELS["motif_small"], PARAMETERS["motif_small"], 8, 16,
         factor * 1024 + phase_mac, 8 * 16 * 64 * 3],
        [MODEL_LABELS["motif_untied"], PARAMETERS["motif_untied"], 128, 1,
         factor * 1024 + phase_mac, 8 * 16 * 64 * 3],
    ])
    checked.append(key)
    key = "archive-endpoints"
    archive = audit["archive"]["means"]
    for cells, (model, label) in zip(tables[key][1:], zip(ARCHIVE_VARIANTS, ("Dense", "32 типа", "8 типов")),
                                     strict=True):
        score, sd = cells[1].split(" ± ")
        check_table([[cells[0], score, sd, cells[2]]],
                    [[label, archive[model]["test_bpb"], archive[model]["test_sd"], archive[model]["seconds"]]])
    checked.append(key)
    for regime in ("time", "bytes"):
        checked.extend(check_regime_report(tables, regime, audit))
    checked.extend(check_attempts_report(tables, audit["time"]))
    checked.extend(check_inference_report(tables, inference))
    checked.extend(check_training_microbench(tables, hoisted))
    checked.extend(check_inference_validation_tables(tables, audit.get("inference_validation", {})))
    plots = {"time": check_plots(parser.charts, audit["time"])}
    if audit["bytes"]["seeds"]:
        require(plots["time"] and all(len(parser.charts[label]) > 1 for label in plots["time"]),
                "report missing separate equal-byte chart panels")
        plots["bytes"] = check_plots(parser.charts, audit["bytes"], group=1)
    return {"checked_tables": checked, "other_tables": sorted(set(tables) - set(checked)),
            "checked_plot_points": plots, "checked_quality_highlights": check_quality_highlights(parser, audit),
            "checked_local_file_links": len(parser.local_links) if link_root else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "results/lm_large")
    parser.add_argument("--runs", type=Path, default=ROOT / "experiments/gpu_5070ti")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--link-root", type=Path, help="verify report file links under the assembled repository")
    parser.add_argument("--inference", type=Path, default=ROOT / "experiments/inference/results")
    parser.add_argument("--hoisted", type=Path)
    parser.add_argument("--sources", type=Path, help="verify logged source digests against these files")
    args = parser.parse_args()
    calibration = audit_calibration(args.runs / "calibration")
    result = {"archive": audit_archive(args.archive), "calibration": calibration,
              "corpus_preflight": audit_corpus_preflight(args.runs / "corpus-preflight.json"),
              "diagnostics": audit_diagnostics(args.runs / "diagnostics-time.jsonl"),
              "seed44_before_recovery": audit_seed44_recovery(args.runs),
              "seed46_before_recovery": audit_seed46_recovery(args.runs),
              "inference_validation": audit_inference_validation(args.inference)}
    for regime in ("time", "bytes"):
        result[regime] = audit_regime(args.runs, regime, calibration)
    if args.sources:
        runs = list(calibration["runs"].values()) + result["time"]["attempts"] + result["bytes"]["attempts"]
        digests = {name: hashlib.sha256((args.sources / name).read_bytes()).hexdigest()
                   for name in sorted({name for row in runs for name in row["source_hashes"]})}
        for row in runs:
            require(row["source_hashes"] == digests, f"{row['path']}: logged source digest mismatch")
        result["source_hashes"] = digests
    if args.report:
        hoisted = args.hoisted or args.runs / "hoisted_shared8_cuda.jsonl"
        result["report"] = check_report(args.report, result, args.inference, hoisted, args.link_root)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
