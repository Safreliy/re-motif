"""Seal equal-byte XXVI comparisons from completed, independent-cal training logs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

STARTS = (25, 26, 27)
EXTENSION_STARTS = (28, 29)
CONTROLS = ("dense", "mid", "moe", "spec", "tree")
PRIMARY = "abc"
CENTRAL = (PRIMARY, *CONTROLS, "ab", "ab_aligned", "wide")
STEPS = 16000
BATCH = 32
LENGTH = 256
CAL_DOCS = 64
VARIANTS = {
    "dense": ("dense", False, False),
    "mid": ("mid", False, False),
    "moe": ("moe", False, False),
    "spec": ("spec", False, True),
    "tree": ("tree", False, False),
    "wide": ("wide", False, False),
    "ab": ("full", False, True),
    "ab_aligned": ("full", "independent_aligned", True),
    "abc": ("full", "shared_aligned", True),
    "abc_unaligned": ("full", "shared", True),
    "abc_residual": ("full", "shared_aligned", True),
    "abc32": ("full", "shared_aligned", True),
    "dense32": ("dense", False, False),
    "abc48": ("full", "shared_aligned", True),
    "dense48": ("dense", False, False),
}
TRANSFER_SCALES = {"abc32": 32, "dense32": 32, "abc48": 48, "dense48": 48}
DIRECT_METRICS = ("train_seconds", "ideal")
DIRECT_PLAN_SHA256 = {
    "dense": "6fb7cd33773ca8154b0cfedd7ce610cab6844e7c29c23d553b949f3116b8e89b",
    "mid": "a633034760b1c16c22192de864634eeedc67dcdb50044f0da24595cb8c08135d",
    "moe": "5927b65fcd8a524976bf3b11545f715fe00388d4df836d228180e9c1693a3a9e",
    "spec": "76ba47e848d9dfa06b2c54f2b3ff2013d83059c9ac2dfab356404ff26b6873b7",
    "tree": "2794d8eddd5e3a36023785a6ffdd016eb4f0e394c423a3d7e16f17c0edb3febd",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def load_json(path):
    return json.loads(path.read_bytes())


def read_curve(rows):
    """Discard evaluation and specialization events rolled back after resume."""
    checkpoints, edits, restarts = {}, [], []
    for row in rows:
        if "restart" in row:
            restart = int(row["restart"])
            checkpoints = {i: event for i, event in checkpoints.items() if i <= restart}
            edits = [edit for edit in edits if edit["step"] <= restart]
            restarts.append(restart)
        elif "tokens" in row:
            step = int(row["step"])
            if step in checkpoints:
                raise ValueError(f"Unmarked duplicate checkpoint at step {step}")
            if row["tokens"] != step * BATCH * LENGTH:
                raise ValueError(f"Unexpected byte count at step {step}")
            checkpoints[step] = row
        elif "edit" in row:
            edits.append(row["edit"])
    return checkpoints, edits, restarts


def verify_direct_schedule(checkpoints, steps):
    expected = {5, steps, *range(1000, steps, 1000)}
    if checkpoints.keys() != expected:
        raise ValueError("Direct training journal does not cover the registered schedule")
    warmup = min(100, max(2, steps // 10))
    for step, row in checkpoints.items():
        progress = max(0, step - warmup) / max(1, steps - warmup)
        rate = .0006 * min(step / warmup, 1) * (.55 + .45 * math.cos(math.pi * progress))
        if not math.isclose(row["lr"], rate, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Incorrect direct learning rate at {step}/{steps}")


def freeze_run(spec, base, data, training_code=None, *, steps=STEPS):
    path = base / spec["log"]
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    meta, end = rows[0], rows[-1]
    candidate, seed = spec["candidate"], spec["seed"]
    settings = meta["args"]
    config = meta["config"]
    actual_variant = (config["kind"], config.get("transfer", False), config.get("halves", False))
    expected_kind, expected_transfer, require_halves = VARIANTS[candidate]
    if actual_variant[:2] != (expected_kind, expected_transfer):
        raise ValueError(f"Incorrect variant for {spec['job_id']}: {actual_variant}")
    # --halves can be present as a group flag on controls without a specialization module.
    if expected_kind in ("spec", "full") and actual_variant[2] != require_halves:
        raise ValueError(f"Incorrect specialization switch for {spec['job_id']}")
    expected_scale = TRANSFER_SCALES.get(candidate, 38)
    if not config.get("reuse") or config.get("scale", 38) != expected_scale:
        raise ValueError(f"Incorrect budget or reuse setting for {spec['job_id']}")
    if (config["d"], config["layers"], config["length"]) != (512, 10, LENGTH):
        raise ValueError(f"Incorrect network geometry for {spec['job_id']}")
    link = "residual" if candidate == "abc_residual" else "sum"
    if (config["depth"], config["link"]) != (2, link):
        raise ValueError(f"Unregistered Tree form for {spec['job_id']}")
    if (int(settings["seed"]), int(settings["steps"]), int(settings["batch"])) != (seed, steps, BATCH):
        raise ValueError(f"Incorrect seed or nominal horizon for {spec['job_id']}")
    if float(settings["lr"]) != .0006 or int(settings["docs"]) != CAL_DOCS or int(settings["interval"]) != 1000:
        raise ValueError(f"Incorrect optimizer or evaluation horizon for {spec['job_id']}")
    if meta["train_sha"] != data["legacy"]["train"]["sha256"] or meta["cal_sha"] != data["splits"]["cal"]["sha256"]:
        raise ValueError(f"Wrong data stream for {spec['job_id']}")
    if not valid_sha(end.get("sha256")) or not end["unique"] or not end["disk"]:
        raise ValueError(f"No finished checkpoint digest for {spec['job_id']}")
    if meta["params"] != end["unique"]:
        raise ValueError(f"Parameter count disagrees for {spec['job_id']}")
    if not meta["code"] or not all(valid_sha(value) for value in meta["code"].values()):
        raise ValueError(f"Code SHA missing or malformed for {spec['job_id']}")
    if training_code is not None:
        required_code = {"train.py", "model.py"}
        if expected_kind in ("mid", "tree", "spec", "full"):
            required_code.add("mosaic26.e.reuse")
        if expected_kind in ("spec", "full"):
            required_code.update(("mosaic26.a.halves", "mosaic26.a.policy"))
        if expected_transfer:
            required_code.add("mosaic26.c.bank")
        producer_code = training_code["code"]
        for row in rows:
            if "config" not in row:
                continue
            if row["config"] != config or not required_code <= row["code"].keys() or any(
                producer_code.get(name) != sha256 for name, sha256 in row["code"].items()
            ):
                raise ValueError(f"Training code or configuration changed for {spec['job_id']}")
    checkpoint, edits, restarts = read_curve(rows)
    if steps != STEPS:
        verify_direct_schedule(checkpoint, steps)
    final = checkpoint[steps]
    document_scores = final["docs"]
    if len(document_scores) != CAL_DOCS or any(not math.isfinite(x) or x < 0 for x in document_scores):
        raise ValueError(f"Invalid cal panel for {spec['job_id']}")
    nll = fmean(document_scores)
    if not math.isclose(nll, final["cal"], abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"Aggregate cal score disagrees for {spec['job_id']}")
    recipe = {key: config[key] for key in ("depth", "link", "transfer", "reuse")}
    recipe["halves"] = config.get("halves", False)
    canonical_edits = json.dumps(edits, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {
        "job_id": spec["job_id"], "candidate": candidate, "seed": seed, "target_steps": steps,
        "log_path": spec["log"], "log_sha256": digest(path), "weight_sha256": end["sha256"],
        "weight_bytes": end["disk"], "config": config, "code_sha256": meta["code"],
        "trainer_args": settings, "trainer_torch_version": meta["torch_version"],
        "precision": "bf16" if settings["device"] == "cuda" else "fp32",
        "recipe_shape_config": recipe,
        "active_recipe_edits": len(edits),
        "active_recipe_edits_sha256": hashlib.sha256(canonical_edits).hexdigest(),
        "start_recovery_steps": restarts, "cal_nll": nll,
        "trained_bytes": final["tokens"], "train_seconds": final["seconds"],
        "run_seconds_last_attempt": end["total"], "parameters": end["unique"],
        "peak_cuda_bytes": end["peak"],
    }


def freeze_direct(spec, base, data, training_code, main_runs, winner):
    seed = STARTS[0]
    controls = {"dense", winner}
    by_job = {run["job_id"]: run for run in main_runs}
    anchors = {(run["candidate"], run["seed"]): run for run in main_runs}
    new_runs, seen_horizons = [], set()
    weight_shas = {run["weight_sha256"] for run in main_runs}
    for entry in spec["runs"]:
        label, steps, job = entry["candidate"], entry["steps"], entry["job_id"]
        horizon = (label, entry["seed"], steps)
        if (label not in controls | {PRIMARY} or entry["seed"] != seed
                or type(steps) is not int or not 5 < steps < STEPS
                or horizon in seen_horizons or job in by_job or job in VARIANTS):
            raise ValueError(f"Invalid or duplicate short direct job: {job}")
        row = freeze_run(entry, base, data, training_code, steps=steps)
        if row["weight_sha256"] in weight_shas or row["config"] != anchors[label, seed]["config"]:
            raise ValueError(f"Direct run repeats frozen weights or changes model configuration: {job}")
        row.update(variant=label, candidate=job)
        by_job[job] = row
        new_runs.append(row)
        seen_horizons.add(horizon)
        weight_shas.add(row["weight_sha256"])

    pairs, seen_pairs, new_jobs_used, checked_anchors = [], set(), set(), set()
    for entry in spec["pairs"]:
        control, metric = entry["control"], entry["metric"]
        key = (control, metric)
        if control not in controls or metric not in DIRECT_METRICS or entry["seed"] != seed or key in seen_pairs:
            raise ValueError(f"Unexpected or duplicate direct pair: {key}")
        seen_pairs.add(key)
        source = base / entry["plan"]
        source_sha = digest(source)
        if source_sha != DIRECT_PLAN_SHA256[control]:
            raise ValueError(f"Direct plan SHA differs from the registered B plan: {source}")
        planned = load_json(source)
        matches = [pair for pair in planned["plans"] if pair["metric"] == metric]
        if len(matches) != 1 or len(matches[0]["runs"]) != 2 or len(planned["observed"]) != 2:
            raise ValueError(f"Direct plan must contain a single registered pair: {source}")
        plan = matches[0]
        rows = [by_job[entry["abc_job_id"]], by_job[entry["control_job_id"]]]
        actual = []
        for label, row, reference, instruction in zip((PRIMARY, control), rows, planned["observed"], plan["runs"], strict=True):
            anchor = anchors[label, seed]
            if anchor["job_id"] not in checked_anchors:
                log = base / anchor["log_path"]
                raw = log.read_bytes()
                if hashlib.sha256(raw).hexdigest() != anchor["log_sha256"]:
                    raise ValueError(f"Direct anchor log SHA changed: {anchor['job_id']}")
                checkpoints, _, _ = read_curve(json.loads(line) for line in raw.splitlines() if line.strip())
                verify_direct_schedule(checkpoints, STEPS)
                checked_anchors.add(anchor["job_id"])
            if (reference["weights"] != anchor["weight_sha256"] or reference["config"] != anchor["config"]
                    or int(reference["seed"]) != seed or reference["steps"] != STEPS
                    or reference["tokens"] != anchor["trained_bytes"]
                    or reference["train"] != data["legacy"]["train"]["sha256"]
                    or reference["cal"] != data["splits"]["cal"]["sha256"]
                    or reference["log"] != instruction["log"]
                    or not math.isclose(reference["train_seconds"], anchor["train_seconds"], rel_tol=1e-9)):
                raise ValueError(f"Direct B plan disagrees with 16k anchor: {anchor['job_id']}")
            if (row.get("variant", row["candidate"]) != label or row["seed"] != seed
                    or row["target_steps"] != instruction["steps"]
                    or instruction["reuse"] != (row["job_id"] == anchor["job_id"])):
                raise ValueError(f"Direct pair uses the wrong checkpoint: {row['job_id']}")
            if not math.isfinite(reference[metric]) or reference[metric] <= 0:
                raise ValueError(f"Direct plan has an invalid anchor budget: {source}")
            predicted = reference[metric] * row["target_steps"] / STEPS
            if not math.isclose(predicted, instruction["predicted"], rel_tol=1e-9):
                raise ValueError(f"Direct plan prediction disagrees with its horizon: {source}")
            if not instruction["reuse"]:
                new_jobs_used.add(row["job_id"])
            actual.append(row["train_seconds"] if metric == "train_seconds" else predicted)
        if sum(item["reuse"] for item in plan["runs"]) != 1:
            raise ValueError(f"Direct pair requires exactly one 16k anchor: {source}")
        if not math.isclose(plan["budget"], min(row[metric] for row in planned["observed"]), rel_tol=1e-9):
            raise ValueError(f"Direct plan budget differs from its anchor: {source}")
        if any(abs(row["target_steps"] - STEPS * plan["budget"] / ref[metric]) > 0.500001
               for row, ref in zip(rows, planned["observed"], strict=True)):
            raise ValueError(f"Direct plan horizon does not match the registered budget: {source}")
        pairs.append({"control": control, "metric": metric, "seed": seed,
                      "job_ids": [row["job_id"] for row in rows], "pair": [row["candidate"] for row in rows],
                      "steps": [row["target_steps"] for row in rows], "planned_budget": plan["budget"],
                      "predicted_budget_by_arm": [item["predicted"] for item in plan["runs"]],
                      "budget_by_arm": actual, "plan_sha256": source_sha})
    if seen_pairs != {(control, metric) for control in controls for metric in DIRECT_METRICS}:
        raise ValueError("Direct series must cover Dense and the selected control under both budgets")
    if new_jobs_used != {run["job_id"] for run in new_runs}:
        raise ValueError("Unused short direct jobs in registry")
    return new_runs, pairs


def freeze(plan, base, data, data_path):
    if data["protocol"] != "mosaic26-c-wt103-r1" or data["splits"]["cal"]["documents"] != CAL_DOCS:
        raise ValueError("Wrong main-series data receipt")
    test_execution = plan.get("test_execution", "producer")
    if test_execution not in ("producer", "cpu_fp32"):
        raise ValueError("Unknown test execution mode")
    sources = {"evaluator", "statistics", "training_protocol", "attempt_ledger", "evaluation_environment"}
    if not sources <= plan["artifacts"].keys():
        raise ValueError(f"Missing SHA artifacts: {sorted(sources - plan['artifacts'].keys())}")
    artifacts = {name: {"path": path, "sha256": digest(base / path)}
                 for name, path in plan["artifacts"].items()}
    training_code = load_json(base / plan["artifacts"]["training_code"]) if "training_code" in plan["artifacts"] else None
    runs = [freeze_run(spec, base, data, training_code) for spec in plan["runs"]]
    jobs = {run["job_id"] for run in runs}
    found = {(run["candidate"], run["seed"]): run for run in runs}
    if len(jobs) != len(runs) or len(found) != len(runs):
        raise ValueError("Duplicate run ID or candidate/seed")
    if any(seed not in STARTS for _, seed in found):
        raise ValueError("Additional seeds belong in the separate extension registry")
    eligible = (PRIMARY, *CONTROLS)
    scores = {
        candidate: fmean(found[candidate, seed]["cal_nll"] for seed in STARTS)
        for candidate in eligible
    }
    winner = min(CONTROLS, key=lambda candidate: (scores[candidate], candidate))
    tested = {PRIMARY, winner}
    if test_execution == "cpu_fp32":
        tested.update(CENTRAL)
    secondary = plan["secondary"]
    primary_pair = [PRIMARY, winner]
    seen = {frozenset(primary_pair)}
    for pair in secondary:
        if len(pair) != 2 or len(set(pair)) != 2 or frozenset(pair) in seen:
            raise ValueError(f"Duplicate or invalid secondary contrast: {pair}")
        scales = {TRANSFER_SCALES.get(candidate, 38) for candidate in pair}
        if len(scales) != 1:
            raise ValueError("A model-scale contrast needs ABC and Dense at the same scale")
        if "abc_residual" in pair and set(pair) != {"abc_residual", PRIMARY}:
            raise ValueError("The residual alternative is registered only against ABC")
        seen.add(frozenset(pair))
        tested.update(pair)
    interaction = bool(plan.get("tree_specialization_interaction"))
    if interaction:
        tested.update(("ab", "tree", "spec", "mid"))
    for candidate in tested:
        for seed in STARTS:
            if (candidate, seed) not in found:
                raise ValueError(f"No completed run for contrast: {candidate} {seed}")
    extra = None
    test_candidate_seeds = {candidate: list(STARTS) for candidate in sorted(tested)}
    if "extension" in plan:
        extension = [
            freeze_run(spec, base, data, training_code) for spec in plan["extension"]["runs"]
        ]
        extra_pairs = {(run["candidate"], run["seed"]) for run in extension}
        extra_jobs = {run["job_id"] for run in extension}
        expected_extra = {(candidate, seed) for candidate in primary_pair for seed in EXTENSION_STARTS}
        if extra_pairs != expected_extra or len(extension) != 4 or len(extra_jobs) != 4 or jobs & extra_jobs:
            raise ValueError("Extension requires four distinct runs of the selected pair at seeds 28 and 29")
        for candidate in primary_pair:
            test_candidate_seeds[candidate] += list(EXTENSION_STARTS)
        extra = {"pair": primary_pair, "seeds": list(EXTENSION_STARTS), "job_ids": sorted(extra_jobs)}
        runs.extend(extension)
    direct = []
    if "direct" in plan:
        additional, direct = freeze_direct(plan["direct"], base, data, training_code, runs, winner)
        runs.extend(additional)
        for pair in direct:
            for candidate in pair["pair"]:
                test_candidate_seeds.setdefault(candidate, [pair["seed"]])
    return {
        "protocol": "mosaic26-equal-byte-freeze-r1",
        "seeds": list(STARTS),
        "target_steps": STEPS,
        "target_bytes": STEPS * BATCH * LENGTH,
        "data": {"receipt_sha256": digest(data_path), "train": data["legacy"]["train"],
                 "cal": data["splits"]["cal"], "test": data["splits"]["test"]},
        "artifacts": artifacts, "primary": primary_pair, "secondary": secondary,
        "tree_specialization_interaction": interaction,
        "cal_nll_selection": scores, "cal_candidates": list(CONTROLS),
        "test_candidates": sorted(test_candidate_seeds),
        "test_candidate_seeds": test_candidate_seeds,
        "extension": extra,
        "direct": direct,
        "test_execution": test_execution,
        "test_metric": {"name": "byte_nll", "length": LENGTH, "documents": CAL_DOCS,
                        "article_bootstrap": 10000, "article_bootstrap_seed": 26026,
                        "multiplicity": "Holm within the secondary family",
                        "seed_interval": "paired Student t"},
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Plan JSON with runs, artifacts and secondary")
    parser.add_argument("data_receipt", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = args.plan.parent
    plan, data = load_json(args.plan), load_json(args.data_receipt)
    record = freeze(plan, base, data, args.data_receipt)
    record["plan_sha256"] = digest(args.plan)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(record, sort_keys=True, allow_nan=False, indent=2), file=f)
    print(digest(args.out))


if __name__ == "__main__":
    main()
